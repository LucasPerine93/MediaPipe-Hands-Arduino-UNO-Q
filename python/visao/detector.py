from collections.abc import Callable

from libs.mp_palmdet import MPPalmDet
from libs.mp_handpose import MPHandPose

import cv2
import base64
import os

CONEXOES_MAO = [
    # Polegar
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Indicador
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Médio
    (9, 10), (10, 11), (11, 12),
    # Anelar
    (13, 14), (14, 15), (15, 16),
    # Mínimo
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palma (ligando a base dos dedos)
    (5, 9), (9, 13), (13, 17),
]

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

            # Detecta quantas mãos tem do frame
            palms = self.palm_detector.infer(frame)

            if palms is not None and len(palms) > 0:
                for palm in palms:

                    # Detecta as articulações da mão detectada
                    handpose = self.handpose_detector.infer(frame, palm)
                    if handpose is None:
                        continue

                    # Desenha as linhas conectando os pontos em verde
                    landmarks = handpose[4:67].reshape(21, 3)
                    for i, j in CONEXOES_MAO:
                        x1, y1, _ = landmarks[i]
                        x2, y2, _ = landmarks[j]
                        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                    # Desenha as articulações em azul
                    for x, y, z in landmarks:
                        cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1)

            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            if img_base64:
                self.funcao_enviar_frames(img_base64)