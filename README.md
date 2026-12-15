# MediaPipe Hands na Arduino UNO Q (NCNN + WebUI)

Rastreamento de mãos em tempo real (**21 landmarks 3D por mão**, até 2 mãos simultâneas) rodando 100% localmente na **Arduino UNO Q**, com visualização ao vivo pelo **Arduino App Lab WebUI**.

Em vez da biblioteca oficial `mediapipe` (incompatível com a CPU ARMv8.0-A da placa), este projeto executa os mesmos modelos neurais (**BlazePalm** + **Hand Landmarker**) convertidos para **NCNN**, aproveitando os 4 núcleos Arm Cortex-A53 com baixa latência e alta estabilidade.

---

## Arquitetura do Projeto

```text
├── app.yaml
├── assets/                     # Interface WebUI (HTML/CSS/JS, SVG e Socket.IO)
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── icones.svg
│   └── libs/
│       ├── arduino.js
│       └── socket.io.min.js
└── python/
    ├── main.py                 # Ponto de entrada: instancia módulos, conecta callbacks e App.run()
    ├── requirements.txt        # Dependências Python (ncnn, psutil, websockets)
    ├── libs/
    │   ├── mp_palmdet.py       # Detector de palmas (NCNN + NMS em NumPy puro)
    │   └── mp_handpose.py      # Estimador de 21 landmarks da mão (NCNN)
    ├── modelos/
    │   ├── palm_detection_mediapipe_2023feb.ncnn.param
    │   ├── palm_detection_mediapipe_2023feb.ncnn.bin
    │   ├── handpose_estimation_mediapipe_2023feb.ncnn.param
    │   └── handpose_estimation_mediapipe_2023feb.ncnn.bin
    ├── sistema/
    │   └── telemetria.py       # Coleta de CPU, RAM e temperatura da UNO Q
    ├── visao/
    │   ├── camera.py           # Wrapper CameraPausavel com trava thread-safe
    │   └── detector.py         # Classe PipeHands e loop de detecção desacoplado
    └── web/
        └── servidor.py         # Rotas HTTP e eventos Socket.IO do WebUI
```

### Fluxo de Execução (2 Estágios)

1. **Captura:** `CameraPausavel` (`arduino.app_peripherals.camera.Camera`) captura frames BGR de forma *thread-safe*, com `first_connection_max_retries = 1` para evitar travamentos longos na reconexão.
2. **Estágio 1 — Detecção de Palma (`MPPalmDet`):** roda o modelo BlazePalm (`192×192`) em NCNN e filtra caixas duplicadas usando *Non-Maximum Suppression* implementado em NumPy puro (`_nms_numpy`).
3. **Estágio 2 — Landmarks (`MPHandPose`):** para até 2 palmas detectadas, recorta, alinha e executa o estimador de 21 pontos (`224×224`) em NCNN, normalizando as coordenadas `(x, y, z)`.
4. **Visualização:** desenha os pontos no frame com o OpenCV headless nativo do container, comprime o JPEG em qualidade `65` e envia ao navegador via canal Socket.IO do WebUI (porta `7000`).

---

## Trajetória Técnica e Decisões de Engenharia

Cada mudança na arquitetura abaixo foi motivada por um gargalo real de hardware, ambiente ou desempenho encontrado na Arduino UNO Q.

### 1. Por que não usar o pacote oficial `mediapipe`?

Mesmo com o lançamento de wheels oficiais do MediaPipe para Python 3.13 em Linux ARM64 (`manylinux_2_28_aarch64`), dois bloqueios impediram o uso na UNO Q:

- **Conflito de OpenCV (`libGL.so.1`):** o pacote `mediapipe` puxa `opencv-contrib-python` (versão com GUI) como dependência obrigatória, sobrescrevendo o OpenCV headless do container do App Lab e quebrando o `import cv2` por falta de bibliotecas gráficas do sistema.
- **Incompatibilidade de CPU (`sigill-fail-fast`):** a wheel oficial do MediaPipe para ARM64 é compilada com instruções atômicas LSE (*Large System Extensions*), introduzidas na arquitetura ARMv8.1-A. O processador da Arduino UNO Q (Qualcomm Dragonwing QRB2210) usa núcleos Arm Cortex-A53 (ARMv8.0-A), que não possuem LSE — fazendo o binário abortar imediatamente na inicialização.

> **Decisão:** abandonar a wheel oficial do MediaPipe e rodar os mesmos pesos neurais (BlazePalm + Hand Landmarks do OpenCV Zoo) em um runtime compatível com ARMv8.0-A.

### 2. Por que não usar `cv2.dnn`? (Transição para `onnxruntime` + NMS em NumPy)

- Os wrappers originais do OpenCV Zoo (`mp_palmdet.py` e `mp_handpose.py`) usam `cv2.dnn` para carregar arquivos `.onnx` e aplicar NMS (`cv2.dnn.NMSBoxes`).
- O container do Arduino App Lab traz um build enxuto e travado no `uv` (`opencv-python-headless==4.13.0+1ddb20b`) compilado sem o módulo `cv2.dnn`.

> **Decisão:** manter o `cv2` nativo do container apenas para captura, geometria (`resize`/`warpAffine`), desenho (`circle`) e codificação JPEG (`imencode`); substituir a inferência por `onnxruntime` (que roda nativamente em ARMv8.0-A sem LSE) e reescrever o NMS em NumPy puro (`_nms_numpy`).

**Por que os modelos quantizados `_int8bq.onnx` foram descartados:** usam quantização em bloco (`block_size=64`) incompatível com o runtime padrão, sofrem degradação conhecida de precisão no *handpose* e não oferecem aceleração de hardware no Cortex-A53 (que não possui instruções `dotprod` INT8 do ARMv8.2-A).

### 3. Por que migrar de `onnxruntime` para NCNN?

Com o pipeline validado em `onnxruntime`, migramos a inferência para o **NCNN** (Tencent) visando maior desempenho e menor consumo de memória:

- O NCNN é escrito em C++ sem dependências externas, possui kernels NEON altamente otimizados para CPUs ARM embarcadas e distribui wheels oficiais para Python 3.13 + Linux ARM64.
- Configurar `self.model.opt.num_threads = 4` aproveita os 4 núcleos Cortex-A53 da UNO Q.

#### Ajuste cirúrgico no `.ncnn.param` do BlazePalm

Os modelos `.onnx` foram convertidos com o binário portátil `pnnx` para `.ncnn.param` e `.ncnn.bin`. Enquanto o `handpose` converteu sem problemas, o `palm_detection` manteve 3 camadas `Pad` não mapeadas (`Pad_16`, `Pad_34` e `Pad_52`), causando `layer Pad not exists or registered`.

Essas 3 camadas correspondem ao *channel padding* dos blocos residuais do BlazePalm (que dobram os canais de `32→64`, `64→128` e `128→256` preenchendo zeros ao final). A correção foi substituir as 3 linhas no `.ncnn.param` pela camada nativa `Padding` do NCNN (sem alterar o `.ncnn.bin`):

```text
Padding  Pad_16  1 1 24 25 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=32
Padding  Pad_34  1 1 50 51 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=64
Padding  Pad_52  1 1 77 78 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=128
```

### 4. Decisões de Estabilidade, Concorrência e Streaming

- **Streaming via WebUI (porta `7000`) em vez da porta `4912`:** nos exemplos oficiais do App Lab, a porta `4912` (`/embed`) pertence ao container do Edge Impulse. Para modelos Python customizados, usar o canal Socket.IO já integrado ao `WebUI()` (`ui.send_message` / `ui.on_message`) elimina servidores externos e portas bloqueadas no container.
- **Compressão JPEG em qualidade `65`:** `cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])` reduz significativamente o tamanho do payload Base64 enviado pela rede sem perda visual relevante.
- **1 thread dedicada (`daemon=True`) + `App.run()`:** rodar `detectar_maos` em uma única thread separada impede que o loop de visão bloqueie o servidor web do `App.run()` e garante encerramento limpo ao parar o aplicativo.
- **Remoção da fila com 2ª thread de envio:** testes com `queue.Queue` e uma segunda thread dedicada para codificação/envio pioraram a fluidez devido à disputa pelo GIL do Python no Cortex-A53. Manter captura, inferência, compressão e envio no mesmo loop entregou melhor responsividade.
- **Execução em CPU vs GPU Adreno 702:** o Linux da UNO Q usa drivers Mesa open-source (sem o driver proprietário OpenCL da Qualcomm exigido por backends QNN) e o container do App Lab isola o acesso direto a `/dev/dri`. Para redes compactas (`192×192` e `224×224`), rodar NCNN em 4 threads de CPU entrega a melhor combinação de estabilidade e velocidade.

---

## Como Executar na Arduino UNO Q

1. Crie ou abra o projeto no **Arduino App Lab**.
2. Garanta que `python/requirements.txt` contenha:

   ```text
   websockets
   ncnn
   psutil
   ```

3. Verifique se os 4 arquivos `.ncnn.param` e `.ncnn.bin` (já com o ajuste de `Padding` no `palm_detection`) estão em `python/modelos/`.
4. Clique em **Run** no Arduino App Lab e acesse a interface WebUI em `http://<ip-da-placa>:7000`.
