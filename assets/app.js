const ip_da_placa = window.location.hostname;
const ui = new WebUI();

const videoIframe = document.getElementById('video');

ui.on_message("frame", (dados) => {
  const frame = dados.frame;
  videoIframe.src = `data:image/jpeg;base64,${frame}`;
});