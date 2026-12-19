# MediaPipe Hands on Arduino UNO Q (NCNN + WebUI)

Real-time hand tracking (**21 3D landmarks per hand**, up to 2 simultaneous hands) running 100% locally on the **Arduino UNO Q**, with live visualization via the **Arduino App Lab WebUI**.

Instead of the official `mediapipe` library (incompatible with the board's ARMv8.0-A CPU), this project runs the same neural models (**BlazePalm** + **Hand Landmarker**) converted to **NCNN**, leveraging all 4 Arm Cortex-A53 cores with low latency and high stability.

---

## Project Architecture

```text
├── app.yaml
├── assets/                     # WebUI interface (HTML/CSS/JS, SVG, and Socket.IO)
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── icones.svg
│   └── libs/
│       ├── arduino.js
│       └── socket.io.min.js
└── python/
    ├── main.py                 # Entry point: instantiates modules, connects callbacks, and calls App.run()
    ├── requirements.txt        # Python dependencies (ncnn, psutil, websockets)
    ├── libs/
    │   ├── mp_palmdet.py       # Palm detector (NCNN + pure-NumPy NMS)
    │   └── mp_handpose.py      # 21-point hand landmark estimator (NCNN)
    ├── modelos/
    │   ├── palm_detection_mediapipe_2023feb.ncnn.param
    │   ├── palm_detection_mediapipe_2023feb.ncnn.bin
    │   ├── handpose_estimation_mediapipe_2023feb.ncnn.param
    │   └── handpose_estimation_mediapipe_2023feb.ncnn.bin
    ├── sistema/
    │   └── telemetria.py       # UNO Q CPU, RAM, and temperature telemetry collection
    ├── visao/
    │   ├── camera.py           # CameraPausavel wrapper with thread-safe lock
    │   └── detector.py         # PipeHands class and decoupled detection loop
    └── web/
        └── servidor.py         # WebUI HTTP routes and Socket.IO events
```

### Execution Flow (2 Stages)

1. **Capture:** `CameraPausavel` (`arduino.app_peripherals.camera.Camera`) captures BGR frames in a *thread-safe* manner, with `first_connection_max_retries = 1` to avoid long freezes during reconnection.
2. **Stage 1 — Palm Detection (`MPPalmDet`):** runs the BlazePalm model (`192×192`) in NCNN and filters duplicate boxes using *Non-Maximum Suppression* implemented in pure NumPy (`_nms_numpy`).
3. **Stage 2 — Landmarks (`MPHandPose`):** for up to 2 detected palms, crops, aligns, and runs the 21-point estimator (`224×224`) in NCNN, normalizing the `(x, y, z)` coordinates.
4. **Visualization:** draws the landmarks onto the frame using the container's native headless OpenCV, compresses the JPEG at quality `65`, and streams it to the browser over the WebUI Socket.IO channel (port `7000`).

---

## Technical Journey and Engineering Decisions

Every architectural change below was driven by a real hardware, environment, or performance bottleneck encountered on the Arduino UNO Q.

### 1. Why not use the official `mediapipe` package?

Even with the release of official MediaPipe wheels for Python 3.13 on Linux ARM64 (`manylinux_2_28_aarch64`), two blockers prevented their use on the UNO Q:

- **OpenCV conflict (`libGL.so.1`):** the `mediapipe` package pulls in `opencv-contrib-python` (GUI version) as a mandatory dependency, overwriting the App Lab container's headless OpenCV and breaking `import cv2` due to missing system graphics libraries.
- **CPU incompatibility (`sigill-fail-fast`):** the official ARM64 MediaPipe wheel is compiled with LSE (*Large System Extensions*) atomic instructions, introduced in the ARMv8.1-A architecture. The Arduino UNO Q processor (Qualcomm Dragonwing QRB2210) uses Arm Cortex-A53 cores (ARMv8.0-A), which lack LSE — causing the binary to abort immediately on startup.

> **Decision:** drop the official MediaPipe wheel and run the same neural weights (BlazePalm + Hand Landmarks from OpenCV Zoo) on a runtime compatible with ARMv8.0-A.

### 2. Why not use `cv2.dnn`? (Transition to `onnxruntime` + NumPy NMS)

- The original OpenCV Zoo wrappers (`mp_palmdet.py` and `mp_handpose.py`) use `cv2.dnn` to load `.onnx` files and apply NMS (`cv2.dnn.NMSBoxes`).
- The Arduino App Lab container ships a lean build pinned in `uv` (`opencv-python-headless==4.13.0+1ddb20b`) compiled without the `cv2.dnn` module.

> **Decision:** keep the container's native `cv2` strictly for capture, geometry (`resize`/`warpAffine`), drawing (`circle`), and JPEG encoding (`imencode`); replace inference with `onnxruntime` (which runs natively on ARMv8.0-A without LSE) and rewrite NMS in pure NumPy (`_nms_numpy`).

**Why the quantized `_int8bq.onnx` models were discarded:** they use block quantization (`block_size=64`) incompatible with the default runtime, suffer from known accuracy degradation in *handpose*, and offer no hardware acceleration on the Cortex-A53 (which lacks ARMv8.2-A INT8 `dotprod` instructions).

### 3. Why migrate from `onnxruntime` to NCNN?

With the pipeline validated on `onnxruntime`, we migrated inference to **NCNN** (Tencent) for higher performance and lower memory usage:

- NCNN is written in C++ with no external dependencies, features highly optimized NEON kernels for embedded ARM CPUs, and distributes official wheels for Python 3.13 + Linux ARM64.
- Setting `self.model.opt.num_threads = 4` takes advantage of all 4 Cortex-A53 cores on the UNO Q.

#### Surgical adjustment in BlazePalm's `.ncnn.param`

The `.onnx` models were converted using the portable `pnnx` binary into `.ncnn.param` and `.ncnn.bin`. While `handpose` converted cleanly, `palm_detection` retained 3 unmapped `Pad` layers (`Pad_16`, `Pad_34`, and `Pad_52`), causing `layer Pad not exists or registered`.

These 3 layers correspond to the *channel padding* in BlazePalm's residual blocks (which double the channels from `32→64`, `64→128`, and `128→256` by zero-padding the end). The fix was replacing those 3 lines in `.ncnn.param` with NCNN's native `Padding` layer (without modifying `.ncnn.bin`):

```text
Padding  Pad_16  1 1 24 25 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=32
Padding  Pad_34  1 1 50 51 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=64
Padding  Pad_52  1 1 77 78 0=0 1=0 2=0 3=0 4=0 5=0.0 7=0 8=128
```

### 4. Stability, Concurrency, and Streaming Decisions

- **Streaming via WebUI (port `7000`) instead of port `4912`:** in official App Lab examples, port `4912` (`/embed`) belongs to the Edge Impulse container. For custom Python models, using the Socket.IO channel already built into `WebUI()` (`ui.send_message` / `ui.on_message`) eliminates external servers and blocked container ports.
- **JPEG compression at quality `65`:** `cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])` significantly reduces the Base64 payload size sent over the network with negligible visual loss.
- **1 dedicated thread (`daemon=True`) + `App.run()`:** running `detectar_maos` in a single separate thread prevents the vision loop from blocking the `App.run()` web server and ensures a clean shutdown when stopping the app.
- **Removal of the queue with a 2nd sending thread:** tests with `queue.Queue` and a second dedicated encoding/sending thread degraded smoothness due to Python GIL contention on the Cortex-A53. Keeping capture, inference, compression, and sending in the same loop delivered better responsiveness.
- **CPU execution vs. Adreno 702 GPU:** the UNO Q's Linux uses open-source Mesa drivers (without Qualcomm's proprietary OpenCL driver required by QNN backends), and the App Lab container isolates direct access to `/dev/dri`. For compact networks (`192×192` and `224×224`), running NCNN on 4 CPU threads provides the best balance of stability and speed.

---

## How to Run on Arduino UNO Q

1. Create or open the project in **Arduino App Lab**.
2. Make sure `python/requirements.txt` contains:

   ```text
   websockets
   ncnn
   psutil
   ```

3. Verify that the 4 `.ncnn.param` and `.ncnn.bin` files (with the `Padding` fix already applied to `palm_detection`) are located in `python/modelos/`.
4. Click **Run** in Arduino App Lab and open the WebUI at `http://<board-ip>:7000`.
