import math
import numpy as np
import pybullet as p


class MicroStepController:
    """
    真實機器人風格的「微步相對移動控制器」：
    - 不再提供需要全域座標的 move_to([x, y, z])
    - 不再使用作弊磁鐵 grab(block_id)
    - 只提供以目前位置為基準「動一點、動一點」的 8 個真實基礎指令
    """
    def __init__(self, env):
        self.env = env
        self.robot_id = env.robot_id
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]
        self.finger_joints = [9, 10]
        self.ee_index = 11  # Panda 夾爪兩指正中央的抓取點
        self.ee_orn = p.getQuaternionFromEuler([math.pi, 0, 0])  # 夾爪垂直朝下

        # 先把手臂擺在自然準備姿勢，避免 IK 計算時手肘亂翻
        init_joints = [0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785]
        for j, angle in zip(self.arm_joints, init_joints):
            p.resetJointState(self.robot_id, j, angle)

        # 初始夾爪全開 (0.04m * 2 = 8cm)，並移動到桌面上方的起始準備點
        self.gripper_target = 0.04
        for fj in self.finger_joints:
            p.resetJointState(self.robot_id, fj, self.gripper_target)

        self.target_pos = np.array([0.48, 0.00, 0.85], dtype=float)
        self._apply_pose(self.target_pos, steps=60)

    def get_ee_position(self):
        """
        讀取機器人「自己手臂」的當前位置（本體感知 Proprioception）。
        真實機器人 (如 OpenARM) 都有馬達編碼器知道自己手在哪裡，但不知道桌上物體在哪裡。
        """
        pos, _ = p.getLinkState(self.robot_id, self.ee_index)[:2]
        return np.array(pos, dtype=float)

    def get_gripper_width(self) -> float:
        """讀取真實夾爪兩指的開口寬度（公尺），用來判斷有沒有真的夾到物體"""
        j9 = p.getJointState(self.robot_id, self.finger_joints[0])[0]
        j10 = p.getJointState(self.robot_id, self.finger_joints[1])[0]
        return float(j9 + j10)

    def _apply_pose(self, new_target_pos, steps=45):
        """【內部底層馬達控制】把起點到終點平滑切分，並全程維持夾爪夾緊力道"""
        start_pos = self.target_pos.copy()
        end_pos = np.array(new_target_pos, dtype=float)

        for i in range(1, steps + 1):
            alpha = i / steps
            waypoint = (1.0 - alpha) * start_pos + alpha * end_pos

            joint_poses = p.calculateInverseKinematics(
                self.robot_id,
                self.ee_index,
                waypoint.tolist(),
                self.ee_orn,
                maxNumIterations=100,
                residualThreshold=1e-4,
            )

            # 控制 7 顆手臂關節馬達
            for j in self.arm_joints:
                p.setJointMotorControl2(
                    self.robot_id, j, p.POSITION_CONTROL,
                    targetPosition=joint_poses[j], force=200
                )

            # 同時持續給兩根夾爪手指施加閉合／張開力道，確保搬運途中物體不會鬆開
            for fj in self.finger_joints:
                p.setJointMotorControl2(
                    self.robot_id, fj, p.POSITION_CONTROL,
                    targetPosition=self.gripper_target, force=70
                )

            self.env.step(1)

        self.target_pos = end_pos

    # ================= 以下為開放給 AI 使用的 8 個真實微步指令 =================

    def move_forward(self, dist=0.03):
        """往前移動一小步 (+X，俯視圖上方)"""
        self._apply_pose(self.target_pos + np.array([dist, 0.0, 0.0]))

    def move_backward(self, dist=0.03):
        """往後移動一小步 (-X，俯視圖下方)"""
        self._apply_pose(self.target_pos + np.array([-dist, 0.0, 0.0]))

    def move_left(self, dist=0.03):
        """往左移動一小步 (+Y，俯視圖左方)"""
        self._apply_pose(self.target_pos + np.array([0.0, dist, 0.0]))

    def move_right(self, dist=0.03):
        """往右移動一小步 (-Y，俯視圖右方)"""
        self._apply_pose(self.target_pos + np.array([0.0, -dist, 0.0]))

    def move_up(self, dist=0.03):
        """往上抬高一小步 (+Z，側視圖上方)"""
        self._apply_pose(self.target_pos + np.array([0.0, 0.0, dist]))

    def move_down(self, dist=0.03):
        """往下降低一小步 (-Z，側視圖下方)"""
        self._apply_pose(self.target_pos + np.array([0.0, 0.0, -dist]))

    def open_gripper(self):
        """張開真實雙指夾爪"""
        self.gripper_target = 0.04
        self._apply_pose(self.target_pos, steps=40)

    def close_gripper(self):
        """靠真實馬達夾緊力道閉合夾爪（不傳入任何 block_id，純靠物理摩擦力夾起物體！）"""
        self.gripper_target = 0.0
        self._apply_pose(self.target_pos, steps=60)