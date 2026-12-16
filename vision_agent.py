import base64
import io
import json
import os
import re
import time
import requests
from dotenv import load_dotenv
from PIL import Image

load_dotenv()


def _extract_json(raw_text: str) -> dict:
    fence = "`" * 3
    match = re.search(rf"{fence}(?:json)?\s*(\{{.*?\}})\s*{fence}", raw_text, re.DOTALL)
    text = match.group(1) if match else raw_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def _image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _normalize_box(box, order="xyxy", img_size=336, ollama_scale=None):
    """
    將不同視覺模型輸出的框統一轉成 0.0~1.0 的 (x1, y1, x2, y2)：
    - Gemini 固定為 0~1000 (yxyx)
    - 本機 qwen2.5vl 在 Ollama 預設輸出 0~896 網格 (xyxy)，改用 ollama_scale=896 校正偏移！
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals = [float(v) for v in box]
    if order == "yxyx":
        y1, x1, y2, x2 = vals
        scale = 1000.0 if max(vals) > 1.0 else 1.0
    else:
        x1, y1, x2, y2 = vals
        mx = max(vals)
        if mx <= 1.0:
            scale = 1.0
        elif mx <= img_size + 20:
            scale = float(img_size)
        elif ollama_scale is not None and mx <= ollama_scale + 15:
            scale = float(ollama_scale)
        else:
            scale = 1000.0

    x1, x2 = sorted([max(0.0, min(1.0, x1 / scale)), max(0.0, min(1.0, x2 / scale))])
    y1, y2 = sorted([max(0.0, min(1.0, y1 / scale)), max(0.0, min(1.0, y2 / scale))])
    return (x1, y1, x2, y2)


def _call_vision_json(image: Image.Image, prompt: str, task_desc: str):
    """共用雙層視覺呼叫（雲端 Gemini 優先，斷網或 USE_LOCAL_ONLY=true 自動切本機 Ollama）"""
    use_local_only = os.getenv("USE_LOCAL_ONLY", "false").strip().lower() == "true"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    ollama_model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b").strip()

    if not use_local_only and api_key:
        from google import genai
        from google.genai import types

        primary_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        candidates = []
        for m in [primary_model, "gemini-2.5-flash"]:
            if m and m not in candidates:
                candidates.append(m)

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30000))
        for model_name in candidates:
            for attempt in range(1, 3):
                try:
                    t0 = time.time()
                    resp = client.models.generate_content(model=model_name, contents=[prompt, image])
                    data = _extract_json(resp.text)
                    print(f"   🤖 雲端 [{model_name}] ({time.time() - t0:.1f}s) 完成：{task_desc}")
                    return data, "gemini"
                except Exception as e:
                    print(f"   ⚠️ 雲端 [{model_name}] 失敗 (Attempt {attempt}/2): {str(e)[:65]}...")
                    if attempt < 2:
                        time.sleep(2)
        print("   📡 雲端不可用，自動切換本機離線視覺模型！")

    # 本機離線 Ollama (/api/chat)
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": ollama_model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [_image_to_base64(image)],
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 2048},
    }
    t0 = time.time()
    print(f"   🔄 呼叫本機離線視覺模型 [Ollama: {ollama_model}] {task_desc}...")
    resp = requests.post(url, json=payload, timeout=180)
    if not resp.ok:
        print(f"   ❌ Ollama 報錯 ({resp.status_code}): {resp.text}")
        resp.raise_for_status()

    data = _extract_json(resp.json()["message"]["content"])
    print(f"   🤖 本地 [{ollama_model}] ({time.time() - t0:.1f}s) 完成：{task_desc}")
    return data, "ollama"


def check_visual_preconditions(wrist_image: Image.Image, target_obj: str, dest_obj: str) -> dict:
    """
    【VeriPlan 純視覺執行前約束檢查 (無任何物體座標)】
    在手臂開始搬運前，先拍一張全景俯視圖檢查：
    目標放置區 (dest_obj) 上方是否被其他物體擋住？如果被擋住，是誰擋住、該往哪個空位方向移開？
    """
    prompt = (
        "You are VeriPlan's visual precondition validator inspecting a top-down robot camera photo.\n"
        f'The robot plans to pick up "{target_obj}" and place it onto "{dest_obj}".\n'
        f'Check carefully: Is there currently another object sitting directly ON TOP OF "{dest_obj}" (blocking it)?\n'
        "If YES, identify the blocking object clearly (e.g., 'red cube', 'blue cylinder', 'yellow rubber duck'), "
        f'and choose one direction relative to "{dest_obj}" that has open empty wooden table space:\n'
        '- "backward" (towards bottom of image)\n'
        '- "forward" (towards top of image)\n'
        '- "left" (towards left of image)\n'
        '- "right" (towards right of image)\n\n'
        "Output STRICT JSON ONLY (no markdown, no extra text):\n"
        "{\n"
        '  "destination_occupied": true,\n'
        '  "blocker_object": "red cube",\n'
        '  "empty_space_direction": "backward",\n'
        '  "reason": "A red cube is currently sitting directly on top of the flat green square pad."\n'
        "}"
    )
    data, _ = _call_vision_json(wrist_image, prompt, f"執行前視覺約束檢查 ('{dest_obj}')")
    return {
        "destination_occupied": bool(data.get("destination_occupied", False)),
        "blocker_object": data.get("blocker_object"),
        "empty_space_direction": str(data.get("empty_space_direction", "backward")).strip().lower(),
        "reason": str(data.get("reason", "")),
    }


def locate_object_in_image(wrist_image: Image.Image, target_name: str):
    """純看圖片定位目標物體（零物體座標，支援任意自然語言描述的物體）"""
    use_local_only = os.getenv("USE_LOCAL_ONLY", "false").strip().lower() == "true"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    w, h = wrist_image.size

    if not use_local_only and api_key:
        prompt = (
            f'Locate "{target_name}" in this top-down robot wrist camera photo.\n'
            'Return STRICT JSON ONLY:\n'
            '{"found": true, "box_2d": [ymin, xmin, ymax, xmax]}\n'
            'Use 0-1000 normalized coordinates (0=top/left, 1000=bottom/right).\n'
            'If not visible, return {"found": false, "box_2d": null}.'
        )
    else:
        prompt = (
            f'Look at this {w}x{h} top-down camera image and find "{target_name}".\n'
            'Output STRICT JSON ONLY (no markdown, no explanation):\n'
            '{"found": true, "bbox_2d": [x1, y1, x2, y2]}\n'
            'If not visible, output {"found": false, "bbox_2d": null}.'
        )

    data, backend = _call_vision_json(wrist_image, prompt, f"定位 '{target_name}'")
    if not data.get("found", False):
        return None

    raw_box = data.get("box_2d") if backend == "gemini" else (data.get("bbox_2d") or data.get("box_2d"))
    if not raw_box:
        return None

    if backend == "gemini":
        box = _normalize_box(raw_box, order="yxyx")
    else:
        # 依實測 qwen2.5vl:7b 內部網格預設 896 進行校正（可在 .env 用 OLLAMA_BBOX_SCALE 微調）
        ollama_scale = float(os.getenv("OLLAMA_BBOX_SCALE", "896"))
        box = _normalize_box(raw_box, order="xyxy", img_size=w, ollama_scale=ollama_scale)

    print(f"      ↳ raw_box={raw_box} -> norm_box={[round(v, 3) for v in box]}")
    return box