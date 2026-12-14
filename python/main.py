import threading

from arduino.app_utils import App

from visao.camera import CameraPausavel, camera
from web import servidor
from visao.detector import PipeHands
from sistema.telemetria import coletar_telemetria, mapear_sensores_cpu

mapear_sensores_cpu()
servidor.pegar_telemetria_placa(coletar_telemetria)

camera_deteccao = CameraPausavel(camera)

servidor.chamar_alternar_estado_camera(camera_deteccao.alternar_pausa)

deteccao = PipeHands(camera_deteccao, servidor.enviar_frames)
camera_deteccao.start()
threading.Thread(target=deteccao.detectar_maos, daemon=True).start()

App.run()