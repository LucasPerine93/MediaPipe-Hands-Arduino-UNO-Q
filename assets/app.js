const ip_da_placa = window.location.hostname;
const ui = new WebUI();

const videoIframe = document.getElementById('video');

ui.on_message("frame", (dados) => {
  const frame = dados.imagem_base64;
  videoIframe.src = frame;
});