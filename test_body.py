from env.simulator import TabletopVisionEnv
from env.controller import MicroStepController

if __name__ == "__main__":
    print("1. 啟動多種物體環境與虛擬相機...")
    env = TabletopVisionEnv(gui=True)
    env.reset_scene()
    ctrl = MicroStepController(env)

    # 先拍一張初始照片，讓你看看未來 AI 看到的畫面長什麼樣子
    env.capture_camera_image("view_step0_start.png")
    print("📸 已儲存初始雙視角照片：view_step0_start.png（可在左側點開查看！）")
    input("👉 請看看 PyBullet 裡的紅方塊、藍圓柱、黃小鴨和綠墊子，按 Enter 測試「動一點動一點」夾起藍色圓柱罐...")

    # 用微步指令「一步一步」靠近藍色圓柱罐，並純靠摩擦力夾起來！
    print("▶ 開始執行微步指令...")
    ctrl.move_forward(0.04)
    ctrl.move_left(0.02)
    ctrl.move_down(0.05)
    ctrl.move_down(0.05)
    ctrl.move_down(0.05)
    ctrl.move_down(0.045)

    print("🤏 閉合真實夾爪（純靠摩擦力抓取）...")
    ctrl.close_gripper()

    print("⬆️ 一步步舉高確認沒滑掉...")
    ctrl.move_up(0.05)
    ctrl.move_up(0.05)
    ctrl.move_up(0.05)

    env.capture_camera_image("view_step1_lifted.png")
    print("📸 已儲存夾起後的雙視角照片：view_step1_lifted.png")
    input("✅ 測試完成！請確認藍色圓柱罐有沒有穩穩被夾起來，按 Enter 結束...")