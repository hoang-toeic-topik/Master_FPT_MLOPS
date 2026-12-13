# AgriVision AI — Assignment 1 demo video (REAL model)

File: `agrivision_demo_real.mp4` (H.264, 1600x900, 25 fps, 64.8 s, no audio). Recorded 2026-12-13 with the new dashboard.
Key frames: `real_keyframes/*.png`. The old mock video `agrivision_demo_mock.mp4` is kept.

**What is real:** detections come from the fine-tuned YOLO26n (`agrivision-yolo26n`, 4 classes: blight, rice blast, rice bug,
rice-leaf roller), served by the gRPC model server with ONNX Runtime TensorRT FP16 on the RTX 3050 laptop GPU.

**What is simulated:** the inputs. CAM01–03 are looped YouTube videos sent over RTSP. CAM04–05 are simulated phones that play
held-out test images, never used for training. The dashboard shows the SIMULATED label throughout.

## Timeline
| Time | Content |
|---|---|
| 0:00 | Title card |
| 0:04 | Five live cameras: video at 25 fps, model at 5 fps per camera |
| 0:22 | System metrics |
| 0:31 | CAM03 reconnect: its receiver restarts, the other four keep running |
| 0:45 | Detection history from SQLite |
| 0:52 | Filter: CAM05, class "rice bug" |
| 0:58 | Measured results (`reports/pipeline/live_view_ws_20261213.json`) |

## Limits visible in the video
- On field video the model sometimes boxes people or wide scenes by mistake.
- CAM04–05 play still images, so box counts per frame are much higher than the number of real objects.
- Latency on screen is higher than in the measured run because the screen recorder shares the CPU.

## Record it again
```bash
./start_all.sh
uv run --no-project --with websocket-client slides/record_demo.py a1
```
The script opens a separate Chrome window with an empty profile and captures only that window (X11 and NVENC, or `ENCODER=libx264`).
The caption bar is added by the script; everything above it is the real UI.
