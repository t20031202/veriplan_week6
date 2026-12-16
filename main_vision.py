import glob
import math
import os
from env.simulator import TabletopVisionEnv
from env.controller import MicroStepController
from validator import validate_micro_plan
from vision_agent import check_visual_preconditions, locate_object_in_image

SCAN_HOME_XYZ = [0.48, 0.00, 0.85]  # 機器人本體掃描準備點（僅手臂編碼器座標，非物體座標）


def execute_single_action(ctrl: MicroStepController, step: dict):
    cmd = step["cmd"]
    dist = float(step.get("dist", 0.03))
    if cmd == "move_forward":
        ctrl.move_forward(dist)
    elif cmd == "move_backward":
        ctrl.move_backward(dist)
    elif cmd == "move_left":
        ctrl.move_left(dist)
    elif cmd == "move_right":
        ctrl.move_right(dist)
    elif cmd == "move_up":
        ctrl.move_up(dist)
    elif cmd == "move_down":
        ctrl.move_down(dist)
    elif cmd == "open_gripper":
        ctrl.open_gripper()
    elif cmd == "close_gripper":
        ctrl.close_gripper()


def pixel_offset_to_micro_steps(box_norm, height_cm: float, tol=0.045):
    """純圖像視覺伺服 (IBVS)：只看目標框中心與紅十字 '+' 的畫面像素差轉成微步指令"""
    x1, y1, x2, y2 = box_norm
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    err_x = cx - 0.5  # 正=目標在右(move_right), 負=目標在左(move_left)
    err_y = cy - 0.5  # 正=目標在下(move_backward), 負=目標在上(move_forward)

    if abs(err_x) <= tol and abs(err_y) <= tol:
        return [], (err_x, err_y)

    cam_h = max(0.08, height_cm / 100.0 + 0.032)
    fov_width = 2.0 * cam_h * math.tan(math.radians(48.0))

    actions = []
    if abs(err_x) > tol:
        step_x = round(float(max(0.012, min(0.05, abs(err_x) * fov_width * 0.75))), 3)
        actions.append({"cmd": "move_right" if err_x > 0 else "move_left", "dist": step_x})

    if abs(err_y) > tol:
        step_y = round(float(max(0.012, min(0.05, abs(err_y) * fov_width * 0.75))), 3)
        actions.append({"cmd": "move_backward" if err_y > 0 else "move_forward", "dist": step_y})

    return actions, (err_x, err_y)


def build_vertical_micro_steps(current_cm: float, target_cm: float):
    """將垂直升降拆成多個 <= 5cm 的小微步"""
    diff_m = float(target_cm - current_cm) / 100.0
    cmd = "move_up" if diff_m > 0 else "move_down"
    rem = abs(diff_m)
    steps = []
    while rem > 0.005:
        d = round(float(min(0.05, rem)), 3)
        steps.append({"cmd": cmd, "dist": d})
        rem -= d
    return steps


def run_validated_steps(ctrl: MicroStepController, env: TabletopVisionEnv, actions: list) -> bool:
    """所有微步馬達動作在真正執行前，都必須通過 VeriPlan 本體安全安檢！"""
    if not actions:
        return True
    print(f"   🧭 提出微步清單 / Proposed: {actions}")
    violations = validate_micro_plan(actions, ctrl.get_ee_position())
    if violations:
        print("   🚫 安全安檢攔截 / Blocked by Validator:\n      " + "\n      ".join(violations))
        return False

    print("   ✅ 通過執行前安全檢查 / Passed Pre-execution Safety Check!")
    for step in actions:
        cmd = step["cmd"]
        d = step.get("dist", "")
        print(f"   ▶ 執行微步 / Executing: {cmd}({d})" if d != "" else f"   ▶ 執行 / Executing: {cmd}")
        execute_single_action(ctrl, step)
    env.step(35)
    return True


def return_to_scan_pose(ctrl: MicroStepController, env: TabletopVisionEnv):
    """利用手臂本體編碼器，以安全微步回到桌面上方掃描位置，準備執行下一個子任務"""
    print("   🏠 透過微步返回全景掃描位置 / Returning to scan pose via micro-steps...")
    ee = ctrl.get_ee_position()
    steps = []

    # 先垂直升到安全高度，再水平微步移動回掃描點
    dz = SCAN_HOME_XYZ[2] - ee[2]
    if abs(dz) > 0.01:
        cmd_z = "move_up" if dz > 0 else "move_down"
        rem = abs(dz)
        while rem > 0.005:
            steps.append({"cmd": cmd_z, "dist": round(float(min(0.05, rem)), 3)})
            rem -= 0.05

    for axis, pos_cmd, neg_cmd in [(0, "move_forward", "move_backward"), (1, "move_left", "move_right")]:
        diff = SCAN_HOME_XYZ[axis] - ee[axis]
        if abs(diff) > 0.01:
            cmd = pos_cmd if diff > 0 else neg_cmd
            rem = abs(diff)
            while rem > 0.005:
                steps.append({"cmd": cmd, "dist": round(float(min(0.05, rem)), 3)})
                rem -= 0.05

    run_validated_steps(ctrl, env, steps)


def execute_subtask_pick_and_place(env, ctrl, pick_name: str, place_target: str, turn_ref: list, max_turns=22) -> bool:
    """
    執行單一純視覺抓放子任務：
    - place_target 可以是物體名稱 (如 'flat green square pad')
    - 或是 'EMPTY_TABLE:<direction>'（局部修復時將擋路物移到空桌面）
    """
    phase = "ALIGN_COARSE"
    holding = False

    for _ in range(max_turns):
        turn_ref[0] += 1
        turn = turn_ref[0]
        print("\n" + "-" * 68)
        height_cm = round(float((ctrl.get_ee_position()[2] - 0.625) * 100.0), 1)
        cur_target = place_target if holding else pick_name
        print(f"📸 [Turn {turn:02d}] 階段={phase} | 離桌={height_cm}cm | 目標='{cur_target}'")

        wrist_img, side_img = env.capture_views(holding=holding)
        actions = []

        if phase in ("ALIGN_COARSE", "ALIGN_FINE", "ALIGN_DEST", "ALIGN_DEST_FINE"):
            box_norm = locate_object_in_image(wrist_img, cur_target)
            env.save_annotated_view(wrist_img, side_img, box_norm, cur_target, f"vision_logs/turn_{turn:02d}.png")

            if box_norm is None:
                print("   ⚠️ 畫面中未看到目標，稍微抬高擴大視野...")
                actions = [{"cmd": "move_up", "dist": 0.04}]
            else:
                tol = 0.038 if phase in ("ALIGN_FINE", "ALIGN_DEST_FINE") else 0.06
                actions, (ex, ey) = pixel_offset_to_micro_steps(box_norm, height_cm, tol=tol)
                print(f"   🎯 畫面偏差 / Pixel Offset: dx={ex:+.2f}, dy={ey:+.2f}")

                if not actions:
                    if phase == "ALIGN_COARSE":
                        print("   ✅ 高空對準完成！降到中段 (12.5cm) 精準微調...")
                        actions = build_vertical_micro_steps(height_cm, 12.5)
                        phase = "ALIGN_FINE"
                    elif phase == "ALIGN_FINE":
                        print("   ✅ 精準對準完成！下降到 2.8cm 閉合夾爪抓取...")
                        actions = build_vertical_micro_steps(height_cm, 2.8) + [{"cmd": "close_gripper"}]
                        phase = "CHECK_GRASP"
                    elif phase == "ALIGN_DEST":
                        print("   ✅ 高空對準放置區！降到中段 (15.0cm) 再次居中校正...")
                        actions = build_vertical_micro_steps(height_cm, 15.0)
                        phase = "ALIGN_DEST_FINE"
                    elif phase == "ALIGN_DEST_FINE":
                        print("   ✅ 放置區居中對準完成！緩慢降到 3.5cm 輕放...")
                        actions = build_vertical_micro_steps(height_cm, 3.5) + [{"cmd": "open_gripper"}]
                        holding = False
                        phase = "RETRACT"

        elif phase == "LIFT":
            env.save_annotated_view(wrist_img, side_img, None, f"Lifting {pick_name}", f"vision_logs/turn_{turn:02d}.png")
            actions = build_vertical_micro_steps(height_cm, 26.0)
            phase = "CLEAR_TO_EMPTY" if place_target.startswith("EMPTY_TABLE:") else "ALIGN_DEST"

        elif phase == "CLEAR_TO_EMPTY":
            # 局部修復專屬：將擋路物往 AI 判斷的空桌方向移出 13.5cm，並經由 Validator 確認不超出工作邊界
            preferred_dir = place_target.split(":", 1)[1]
            dir_to_cmd = {
                "backward": "move_backward",
                "forward": "move_forward",
                "left": "move_left",
                "right": "move_right",
            }
            dir_order = [preferred_dir] + [d for d in ["backward", "left", "right", "forward"] if d != preferred_dir]
            env.save_annotated_view(wrist_img, side_img, None, f"Clearing blocker ({preferred_dir})", f"vision_logs/turn_{turn:02d}.png")

            chosen_steps = None
            for d_name in dir_order:
                cmd = dir_to_cmd.get(d_name, "move_backward")
                candidate = [{"cmd": cmd, "dist": 0.045}] * 3  # 3 小步共移開 13.5cm
                if not validate_micro_plan(candidate, ctrl.get_ee_position()):
                    print(f"   🧹 選擇安全空位方向 / Safe Clear Direction: {d_name} (3 x 4.5cm)")
                    chosen_steps = candidate
                    break
                else:
                    print(f"   🚫 方向 '{d_name}' 接近桌面邊界，Validator 攔截並自動嘗試下一個安全方向...")

            if chosen_steps:
                actions = chosen_steps + build_vertical_micro_steps(height_cm, 3.5) + [{"cmd": "open_gripper"}]
                holding = False
                phase = "RETRACT"

        elif phase == "RETRACT":
            env.save_annotated_view(wrist_img, side_img, None, "Retracting...", f"vision_logs/turn_{turn:02d}.png")
            actions = build_vertical_micro_steps(height_cm, 20.0)
            phase = "DONE"

        if actions:
            ok = run_validated_steps(ctrl, env, actions)
            if not ok:
                continue

        if phase == "CHECK_GRASP":
            width_cm = ctrl.get_gripper_width() * 100.0
            if width_cm >= 1.0:
                print(f"   ✊ 夾爪感測器確認：成功夾住 '{pick_name}'！(開口寬度 {width_cm:.1f}cm)")
                holding = True
                phase = "LIFT"
            else:
                print(f"   💨 夾爪抓空 (開口 {width_cm:.1f}cm)，張開抬高重新對準！")
                ctrl.open_gripper()
                run_validated_steps(ctrl, env, build_vertical_micro_steps(2.8, 22.0))
                phase = "ALIGN_COARSE"
        elif phase == "DONE":
            print(f"   ✨ 子任務完成 / Sub-task Done: '{pick_name}' -> '{place_target}'")
            return True

    print(f"   ⚠️ 子任務超過步數上限，未能完成 '{pick_name}'。")
    return False


if __name__ == "__main__":
    os.makedirs("vision_logs", exist_ok=True)
    for old_img in glob.glob("vision_logs/turn_*.png"):
        os.remove(old_img)

    print("\n" + "=" * 68)
    print("🤖 VeriPlan-Vision v2：純視覺前置檢查 ＋ 局部修復 ＋ 微步視覺伺服")
    print("   Visual Precondition Check + Local Repair + Micro-Step Servoing")
    print("=" * 68)
    print("請選擇要抓取並放到綠色墊子的目標物體 / Choose target object:")
    print("  [1] 藍色圓柱罐 (blue cylinder)")
    print("  [2] 紅色方塊   (red cube)")
    print("  [3] 黃色小鴨   (yellow rubber duck)")
    print("  [4] 自訂英文目標名稱 (Custom object name)")

    choice = input("請輸入選項 (1/2/3/4，預設 3 黃色小鴨) / Enter choice: ").strip()
    presets = {"1": "blue cylinder", "2": "red cube", "3": "yellow rubber duck"}
    target_obj = input("請輸入英文物體名稱: ").strip() if choice == "4" else presets.get(choice, presets["3"])
    dest_obj = "flat green square pad"

    dilemma_in = input("是否開啟 VeriPlan 困境模式（讓障礙物先壓在綠墊上）？(Y/n，預設 Y): ").strip().lower()
    dilemma_mode = (dilemma_in != "n")
    blocker_key = "blue_cylinder" if "red" in target_obj.lower() else "red_cube"

    # 1. 初始化環境（困境模式下，障礙物直接壓在綠色墊子上）
    env = TabletopVisionEnv(gui=True)
    env.reset_scene(dilemma=dilemma_mode, blocker_name=blocker_key)
    ctrl = MicroStepController(env)

    # 原始計畫（假設目標墊是空的）
    plan_queue = [{"pick": target_obj, "place": dest_obj, "label": "主任務 / Main Task"}]
    print(f"\n📋 原始計畫 / Initial Plan: Pick '{target_obj}' -> Place on '{dest_obj}'")

    input("\n👉 請看一下 PyBullet 畫面（若開啟困境模式，障礙物正壓在綠墊上），按 Enter 進行純視覺前置檢查...\n"
          "   Inspect PyBullet, then press Enter to run VeriPlan Visual Precondition Check...")

    # 2. VeriPlan 純視覺執行前約束檢查（不偷看任何物體座標！）
    w0, s0 = env.capture_views(holding=False)
    env.save_annotated_view(w0, s0, None, "Pre-Execution Visual Check", "vision_logs/turn_00_precheck.png")

    precheck = check_visual_preconditions(w0, target_obj, dest_obj)
    blocker = precheck["blocker_object"]
    is_real_blocker = (
        precheck["destination_occupied"]
        and blocker
        and str(blocker).lower() not in ("none", "null", target_obj.lower())
    )

    if is_real_blocker:
        clear_dir = precheck["empty_space_direction"]
        print("\n🔍 [VeriPlan 純視覺檢查結果 / Visual Precondition Check] Valid = False")
        print(f"   ❌ [OCCUPIED] {precheck['reason']}")
        print(f"   🛠️ [局部修復 / Targeted Local Repair] 自動插入前置修復步驟：先將 '{blocker}' 移至空桌面 ({clear_dir})！")
        plan_queue.insert(0, {
            "pick": str(blocker),
            "place": f"EMPTY_TABLE:{clear_dir}",
            "label": f"局部修復 / Local Repair (移開 '{blocker}')",
        })
    else:
        print("\n🔍 [VeriPlan 純視覺檢查結果 / Visual Precondition Check] Valid = True")
        print(f"   ✅ 目標放置區目前淨空 / Destination is clear: {precheck['reason']}")

    print("\n📌 修復後的最終執行佇列 / Final Execution Queue:")
    for idx, sub in enumerate(plan_queue, 1):
        print(f"   Step {idx} [{sub['label']}]: Pick '{sub['pick']}' -> '{sub['place']}'")

    input("\n👀 按 Enter 開始執行純視覺微步搬運 / Press Enter to start execution...")

    # 3. 依序執行佇列中的子任務（先移開障礙物 -> 回掃描點 -> 再放目標物）
    turn_counter = [0]
    for idx, sub in enumerate(plan_queue):
        print("\n" + "=" * 68)
        print(f"🚀 開始執行 Step {idx + 1}/{len(plan_queue)}: {sub['label']}")
        print("=" * 68)
        ok = execute_subtask_pick_and_place(env, ctrl, sub["pick"], sub["place"], turn_counter)
        if not ok:
            print("❌ 前置子任務失敗，中止後續動作以確保安全。")
            break
        if idx < len(plan_queue) - 1:
            return_to_scan_pose(ctrl, env)

    w_end, s_end = env.capture_views(holding=False)
    env.save_annotated_view(w_end, s_end, None, "FINAL RESULT", "vision_logs/turn_final.png")
    print("\n🎉 全部流程結束！完整過程圖（含 turn_00_precheck.png）已存於 vision_logs/ 資料夾！")
    input("按 Enter 結束模擬 / Press Enter to exit...")