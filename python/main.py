from arduino.app_utils import App
from arduino.app_bricks.web_ui import WebUI
from visao.camera import camera_deteccao
from libs.mp_palmdet import MPPalmDet
from libs.mp_handpose import MPHandPose

import cv2
import base64
import threading
import os

ui = WebUI()

class PipeHands:
    def __init__(self):
        self.base_dir = os.path.dirname(__file__)
        self.palm_model_path = os.path.join(self.base_dir, 'modelos', 'palm_detection_mediapipe_2023feb.onnx')
        self.hand_model_path = os.path.join(self.base_dir, 'modelos', 'handpose_estimation_mediapipe_2023feb.onnx')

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

        self.cam = camera_deteccao

        self.pacote = {}

    def detectar_maos(self):
        while not self.cam.pausada:
            frame = self.cam.capture()
            if frame is None:
                continue

            h, w, _ = frame.shape

            palms = self.palm_detector.infer(frame)

            pontos_mao = []
            if palms is not None and len(palms) > 0:
                for palm in palms:  # limita a 2 mãos, igual ao num_hands=2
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

            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
            img_base64 = base64.b64encode(buffer).decode('utf-8')
                
            ui.send_message("frame", {"imagem_base64": f"data:image/jpeg;base64,{img_base64}"})

app = PipeHands()
app.cam.start()

threading.Thread(target=app.detectar_maos, daemon=True).start()

App.run()