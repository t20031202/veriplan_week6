import time
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw


class TabletopVisionEnv:
    def __init__(self, gui=True):
        self.gui = gui
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        self.plane_id = None
        self.table_id = None
        self.robot_id = None
        self.objects = {}

    def _create_cylinder(self, pos, radius=0.022, height=0.06, color=(0.1, 0.4, 0.9, 1.0), mass=0.08):
        col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
        vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color)
        obj_id = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col_id,
                                   baseVisualShapeIndex=vis_id, basePosition=pos)
        p.changeDynamics(obj_id, -1, lateralFriction=2.5, spinningFriction=0.2, rollingFriction=0.05)
        return obj_id

    def _create_target_pad(self, pos, half_extents=(0.06, 0.06, 0.002), color=(0.2, 0.8, 0.3, 1.0)):
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
        return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_id,
                                 baseVisualShapeIndex=vis_id, basePosition=pos)

    def reset_scene(self, dilemma=True, blocker_name="red_cube"):
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)

        self.plane_id = p.loadURDF("plane.urdf")
        self.table_id = p.loadURDF("table/table.urdf", basePosition=[0.5, 0.0, 0.0])

        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=[0.1, 0.0, 0.625],
            useFixedBase=True,
        )
        for finger_link in [9, 10]:
            p.changeDynamics(
                self.robot_id, finger_link,
                lateralFriction=2.5, spinningFriction=0.2, rollingFriction=0.05
            )

        self.objects.clear()

        # 綠色目標區域墊（固定在桌面上）
        pad_xy = [0.58, -0.14]
        self.objects["green_pad"] = self._create_target_pad(pos=[pad_xy[0], pad_xy[1], 0.626])

        # 若開啟 dilemma=True，刻意把一顆障礙物壓在目標墊正中央，觸發 VeriPlan 視覺檢查與局部修復
        red_pos = [pad_xy[0], pad_xy[1], 0.653] if (dilemma and blocker_name == "red_cube") else [0.46, -0.14, 0.650]
        blue_pos = [pad_xy[0], pad_xy[1], 0.658] if (dilemma and blocker_name == "blue_cylinder") else [0.52, 0.02, 0.655]

        # 1. 紅色方塊
        red_cube = p.loadURDF("cube_small.urdf", basePosition=red_pos)
        p.changeVisualShape(red_cube, -1, rgbaColor=[0.9, 0.15, 0.15, 1.0])
        p.changeDynamics(red_cube, -1, mass=0.08, lateralFriction=2.5, spinningFriction=0.2)
        self.objects["red_cube"] = red_cube

        # 2. 藍色圓柱罐
        self.objects["blue_cylinder"] = self._create_cylinder(
            pos=blue_pos, radius=0.022, height=0.06, color=(0.15, 0.4, 0.95, 1.0)
        )

        # 3. 黃色小鴨
        try:
            duck_id = p.loadURDF(
                "duck_vhacd.urdf",
                basePosition=[0.47, 0.14, 0.660],
                baseOrientation=p.getQuaternionFromEuler([1.57, 0, 0]),
                globalScaling=0.65,
            )
            p.changeDynamics(duck_id, -1, mass=0.06, lateralFriction=2.5, spinningFriction=0.2)
            self.objects["yellow_duck"] = duck_id
        except Exception:
            col_id = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.02, height=0.03)
            vis_id = p.createVisualShape(p.GEOM_CAPSULE, radius=0.02, length=0.03, rgbaColor=(0.95, 0.85, 0.1, 1.0))
            self.objects["yellow_duck"] = p.createMultiBody(0.06, col_id, vis_id, basePosition=[0.47, 0.14, 0.660])

        for _ in range(50):
            p.stepSimulation()

    def _render_single_camera(self, eye_pos, target_pos, up_vec, width=400, height=400, fov=52, near_val=0.05):
        view_matrix = p.computeViewMatrix(eye_pos, target_pos, up_vec)
        proj_matrix = p.computeProjectionMatrixFOV(fov=fov, aspect=width / height, nearVal=near_val, farVal=3.0)
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.gui else p.ER_TINY_RENDERER
        _, _, rgb, _, _ = p.getCameraImage(width, height, view_matrix, proj_matrix, renderer=renderer)
        rgb_np = np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)
        return Image.fromarray(rgb_np)

    def capture_views(self, holding=False):
        """
        使用 336x336 (28 的整數倍)，對齊 qwen2.5vl 視覺模型原生網格，消除綠框偏移！
        """
        ee_pos = p.getLinkState(self.robot_id, 11)[0]
        wrist_img = self._render_single_camera(
            eye_pos=[ee_pos[0], ee_pos[1], ee_pos[2] + 0.032],
            target_pos=[ee_pos[0], ee_pos[1], ee_pos[2] - 0.30],
            up_vec=[1, 0, 0],
            width=336,
            height=336,
            fov=96,
            near_val=0.075 if holding else 0.015,
        )
        side_img = self._render_single_camera(
            eye_pos=[0.50, -0.58, 0.78],
            target_pos=[0.50, 0.0, 0.70],
            up_vec=[0, 0, 1],
            width=336,
            height=336,
            fov=52,
        )
        return wrist_img, side_img

    def save_annotated_view(self, wrist_img, side_img, box_norm=None, target_label="", save_path="current_view.png"):
        """把紅十字準心 '+' 與 AI 辨識到的綠色目標框畫出來並存成雙視角紀錄圖"""
        vis_wrist = wrist_img.copy()
        w, h = vis_wrist.size
        w_draw = ImageDraw.Draw(vis_wrist)
        cx, cy = w // 2, h // 2

        w_draw.line([(cx - 14, cy), (cx + 14, cy)], fill=(255, 40, 40), width=3)
        w_draw.line([(cx, cy - 14), (cx, cy + 14)], fill=(255, 40, 40), width=3)
        w_draw.ellipse([(cx - 20, cy - 20), (cx + 20, cy + 20)], outline=(255, 40, 40), width=2)

        if box_norm is not None:
            x1 = int(box_norm[0] * w)
            y1 = int(box_norm[1] * h)
            x2 = int(box_norm[2] * w)
            y2 = int(box_norm[3] * h)
            tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
            w_draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 100), width=3)
            w_draw.line([(cx, cy), (tx, ty)], fill=(255, 255, 0), width=2)
            w_draw.ellipse([(tx - 4, ty - 4), (tx + 4, ty + 4)], fill=(0, 255, 100))

        combined = Image.new("RGB", (w * 2, h + 40), color=(25, 25, 25))
        combined.paste(vis_wrist, (0, 40))
        combined.paste(side_img, (w, 40))

        draw = ImageDraw.Draw(combined)
        draw.text((8, 6),  f"WRIST CAMERA | AI Target: {target_label}", fill=(255, 255, 100))
        draw.text((8, 22), "Red '+' = Gripper | Green Box = Vision AI", fill=(120, 255, 160))
        draw.text((w + 8, 6),  "SIDE VIEW (Height & Table)", fill=(120, 255, 160))

        if save_path:
            combined.save(save_path)
        return combined

    def step(self, steps=1):
        for _ in range(steps):
            p.stepSimulation()
            if self.gui:
                time.sleep(1.0 / 240.0)