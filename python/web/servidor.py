from arduino.app_bricks.web_ui import WebUI

ui = WebUI()

def enviar_frames(imagem_base64):
    ui.send_message("frame", {"frame": imagem_base64})