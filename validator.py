import numpy as np

# 只允許 AI 輸出這 8 個真實機器人微步指令，禁止執行任何任意程式碼
ALLOWED_COMMANDS = {
    "move_forward", "move_backward",
    "move_left", "move_right",
    "move_up", "move_down",
    "open_gripper", "close_gripper",
}

# 每個方向指令對應的單位向量 (dx, dy, dz)
DIRECTION_VECTORS = {
    "move_forward":  np.array([ 1.0,  0.0,  0.0]),
    "move_backward": np.array([-1.0,  0.0,  0.0]),
    "move_left":     np.array([ 0.0,  1.0,  0.0]),
    "move_right":    np.array([ 0.0, -1.0,  0.0]),
    "move_up":       np.array([ 0.0,  0.0,  1.0]),
    "move_down":     np.array([ 0.0,  0.0, -1.0]),
}

# 真實機器人安全工作邊界（保護桌面與手臂關節，完全不需知道物體座標）
WORKSPACE_LIMITS = {
    "x_min": 0.32, "x_max": 0.68,
    "y_min": -0.26, "y_max": 0.26,
    "z_min": 0.640, "z_max": 0.96,  # z_min=0.640 防止夾爪撞穿桌面 (桌面高度 0.625)
}
MAX_STEP_DIST = 0.06  # 單一微步最大只允許動 6 公分，避免暴衝


def validate_micro_plan(actions: list, current_ee_pos: np.ndarray) -> list:
    """
    【VeriPlan 執行前安全驗證】
    只根據「機器人自己手腕現在的位置 (current_ee_pos)」來預演 AI 提出的微步清單，
    在馬達真的轉動前攔截撞桌、越界、步幅過大或亂寫指令的危險動作。
    """
    violations = []
    if not isinstance(actions, list):
        return ["Invalid format: 'actions' must be a JSON list."]

    sim_pos = np.array(current_ee_pos, dtype=float).copy()

    for idx, step in enumerate(actions):
        if not isinstance(step, dict) or "cmd" not in step:
            violations.append(f"Step {idx+1}: Each action must be a dict with key 'cmd'.")
            continue

        cmd = step["cmd"]
        if cmd not in ALLOWED_COMMANDS:
            violations.append(
                f"Step {idx+1} [INVALID_CMD]: '{cmd}' is not allowed. Use only {sorted(ALLOWED_COMMANDS)}."
            )
            continue

        # 如果是 6 個方向移動指令，檢查步幅並預演移動後的夾爪位置
        if cmd in DIRECTION_VECTORS:
            dist = float(step.get("dist", 0.03))
            if dist <= 0 or dist > MAX_STEP_DIST:
                violations.append(
                    f"Step {idx+1} [STEP_TOO_LARGE]: '{cmd}' dist={dist:.3f}m exceeds safety limit (0 < dist <= {MAX_STEP_DIST}m). Break it into smaller steps!"
                )
                continue

            next_pos = sim_pos + DIRECTION_VECTORS[cmd] * dist

            # 1. 檢查是否會撞穿桌面
            if next_pos[2] < WORKSPACE_LIMITS["z_min"]:
                violations.append(
                    f"Step {idx+1} [TABLE_COLLISION]: '{cmd}({dist:.3f})' would push gripper to z={next_pos[2]:.3f}m "
                    f"(below safe table limit {WORKSPACE_LIMITS['z_min']}m). Reduce move_down distance or close_gripper now!"
                )
            # 2. 檢查是否超出機械手臂安全作業範圍
            elif not (WORKSPACE_LIMITS["x_min"] <= next_pos[0] <= WORKSPACE_LIMITS["x_max"] and
                      WORKSPACE_LIMITS["y_min"] <= next_pos[1] <= WORKSPACE_LIMITS["y_max"] and
                      next_pos[2] <= WORKSPACE_LIMITS["z_max"]):
                violations.append(
                    f"Step {idx+1} [OUT_OF_WORKSPACE]: '{cmd}({dist:.3f})' moves gripper outside safe table bounds "
                    f"(predicted xyz=[{next_pos[0]:.3f}, {next_pos[1]:.3f}, {next_pos[2]:.3f}])."
                )
            else:
                sim_pos = next_pos

        # 3. 防止夾爪在太高的半空中空抓（桌面高度 0.625m，必須降到離桌 <= 8.5cm 才允許閉合）
        elif cmd == "close_gripper":
            if sim_pos[2] > 0.71:
                violations.append(
                    f"Step {idx+1} [PREMATURE_GRASP]: Gripper is still too high ({(sim_pos[2]-0.625)*100:.1f}cm above table). "
                    f"Use move_down until height is around 3~5cm above table before calling close_gripper!"
                )

    return violations