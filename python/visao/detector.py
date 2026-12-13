from collections.abc import Callable

from libs.mp_palmdet import MPPalmDet
from libs.mp_handpose import MPHandPose

import cv2
import base64
import os

class PipeHands:
    def __init__(self, camera, enviar_frames: Callable[[str], None]):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.palm_model_path = os.path.join(self.base_dir, 'modelos', 'palm_detection_mediapipe_2023feb.ncnn.param')
        self.hand_model_path = os.path.join(self.base_dir, 'modelos', 'handpose_estimation_mediapipe_2023feb.ncnn.param')

        self.palm_detector = MPPalmDet(
            modelPath=self.palm_model_path,
            nmsThreshold=0.3,
            scoreThreshold=0.6,
            topK=500
        )
        self.handpose_detector = MPHandPose(
            modelPath=self.hand_model_path,
            confThreshold=0.5
        )

        self.cam = camera
        self.funcao_enviar_frames = enviar_frames

        self.pacote = {}

    def detectar_maos(self):
        while True:
            frame = self.cam.capture()
            if frame is None:
                continue

            h, w, _ = frame.shape

            palms = self.palm_detector.infer(frame)

            pontos_mao = []
            if palms is not None and len(palms) > 0:
                for palm in palms:
                    handpose = self.handpose_detector.infer(frame, palm)
                    if handpose is None:
                        continue

                    landmarks = handpose[4:67].reshape(21, 3)
                    for x, y, z in landmarks:
                        pontos_mao.append({
                            "x": float(x / w),
                            "y": float(y / h),
                            "z": float(z)
                        })

                        cx, cy = int(x), int(y)
                        cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            if img_base64:
                self.funcao_enviar_frames(img_base64)