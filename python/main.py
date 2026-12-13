import threading

from arduino.app_utils import App

from visao.camera import CameraPausavel, camera
from web.servidor import enviar_frames
from visao.detector import PipeHands


camera_deteccao = CameraPausavel(camera)

deteccao = PipeHands(camera_deteccao, enviar_frames)
camera_deteccao.start()
threading.Thread(target=deteccao.detectar_maos, daemon=True).start()

App.run()