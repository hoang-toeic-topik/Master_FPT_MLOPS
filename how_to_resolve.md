# AgriVision AI — Đề bài yêu cầu gì và nhóm đã giải quyết thế nào

Tài liệu dành cho chủ repo và các bạn trong nhóm chuẩn bị thuyết trình. Mọi con số đều lấy từ file trong repo (có ghi đường dẫn).
Nguồn: `claude_prompt_for_assignment_1_2.md`, `progress.md`, `Assignment_*/README.md`, `Assignment_*/reports/`.

## 1. Tóm tắt đề bài

- **Assignment 1 (A1.1–A1.8):** hệ thống phát hiện sâu bệnh lúa theo thời gian thực. Fine-tune YOLO26 trên Colab (đóng băng các lớp đầu),
  nhận nhiều luồng video RTSP, đi qua Queue 1, micro-batch, suy luận qua gRPC tới model server riêng, rồi Queue 2 và UI.
  Có so sánh CPU với GPU, FP16 và batching, kiểm thử hiệu năng lặp lại được.
- **Assignment 2 (A2.1–A2.10):** agent ReAct biến detection thô thành thông tin hữu ích cho việc giám sát đồng ruộng: vai trò agent rõ ràng,
  tool thật có kiểm tra tham số, sequence diagram, giám sát và đánh giá live (đề gốc ghi Langfuse), cùng phần hạn chế.
- Nguyên tắc chung: không trình bày bằng chứng mock/synthetic/replay như kết quả mô hình thật.

## 2. Assignment 1

### Kiến trúc ngắn

```
RTSP (MediaMTX + FFmpeg, 1–5 luồng) -> frame receiver/resize -> Queue 1
  -> prediction service (micro-batch động) --gRPC--> model server (ONNX Runtime: CPU / CUDA / TensorRT FP16)
  -> Queue 2 -> DisplayHub (phát mọi frame 25 fps, vẽ kết quả gần nhất) --WebSocket--> Web UI
  FastAPI event store: lưu detection, phục vụ UI và làm nguồn dữ liệu cho tool của A2
```
Video và AI chạy tách nhau: model xử lý 5 fps mỗi camera, video vẫn 25 fps. Đo 60 giây ngày 2026-12-13: video 24.8–25 fps mỗi camera,
model 25.25 fps tổng, e2e p50/p95 128/182 ms (`Assignment_1/reports/pipeline/live_view_ws_20261213.json`).
Sơ đồ dễ đọc: `so_do_flow.md`. Chi tiết: `Assignment_1/docs/ARCHITECTURE.md`, `Assignment_1/docs/REQUIREMENTS.md`.

### Bảng rubric

| ID | Yêu cầu | Cách làm | Bằng chứng | Kết quả thật | Trạng thái |
|---|---|---|---|---|---|
| A1.1 | Mô tả bài toán | Phát hiện sâu bệnh lúa realtime; phạm vi, người dùng, ràng buộc | `Assignment_1/README.md`, slides | Định tính | PARTIAL (theo progress.md) |
| A1.2 | Giải pháp | Transfer learning YOLO26 + kiến trúc đa luồng | `Assignment_1/docs/ARCHITECTURE.md` | Định tính | PARTIAL (theo progress.md) |
| A1.3 | Thu thập dữ liệu | Roboflow "rice-disease-and-pest" (CC BY 4.0), 4 lớp: blight, rice blast, rice bug, rice-leaf roller | `Assignment_1/reports/training/v3/RESULTS.md` (attribution), DATASETS.md | Test: 51 ảnh / 292 box | DONE |
| A1.4 | Fine-tune YOLO26 | Notebook Colab `training/AgriVision_YOLO26_Training.ipynb`, đóng băng lớp đầu, yolo26n @640 (v1) | `Assignment_1/reports/training/metrics_test.json` | P 0.844, R 0.689, F1 0.759, mAP50 0.772, mAP50-95 0.526 | DONE |
| A1.5 | Kiến trúc suy luận | Pipeline như sơ đồ trên, model server tách riêng, giao tiếp gRPC | `reports/pipeline/real_smoke_20261208_140831.json` | onnx-trt FP16, 5 luồng RTSP, khoảng 5.04 fps/luồng | DONE |
| A1.6 | Tăng tốc phần cứng | Đo e2e p50 với b=1 trên cùng mô hình | `reports/model/rice_yolo26n_20261208_135711.json` | torch-cpu 132.0 ms; onnx-cpu 52.3; torch-cuda 19.4; onnx-cuda 9.9; TRT FP16 7.4 ms (134.6 img/s; b=5: 158.1 img/s) | DONE |
| A1.7 | Nén / batch | TRT FP16 + micro-batch động | `reports/model/rice_yolo26n_val_precision.json` | mAP50 FP16 0.7755 so với FP32 0.7720 (không mất độ chính xác); batch trung bình 4.95 khi chạy 5 luồng | DONE |
| A1.8 | Kiểm thử hiệu năng | `make benchmark`: 1/3/5 luồng + chạy bền 150 s | `reports/benchmarks/pipeline_real_trt_fp16_20261208_140914.csv` | 1/3/5 luồng: 4.98 / 14.30 / 22.47 fps; 5 luồng 150 s: 24.45 fps, drop 0.21%, e2e p50/p95 303/538 ms, VRAM 594 MB | DONE |

Phân lớp (v1, AP50-95): blight 0.267, rice blast 0.236, rice bug 0.826, rice-leaf roller 0.773. Hai lớp bệnh trên lá là điểm yếu.

## 3. Assignment 2

### Kiến trúc agent (LangGraph, `Assignment_2/src/agents/graph.py`)

```
question -> orchestrator (LLM ReAct + bind_tools, hoặc deterministic planner để test)
         -> specialist được route theo tool: monitoring | knowledge_risk | report
         -> quay lại orchestrator (tối đa MAX_TOOL_CALLS = 6) -> finalize (kiểm tra grounding)
```
- **4 vai trò:** orchestrator, monitoring, knowledge_risk, report.
- **7 tool** (`src/tools/tools.py`, tham số kiểm tra bằng Pydantic, trả về kết quả có cấu trúc): `get_stream_status`, `get_detection_history`,
  `aggregate_detections` (gọi event store FastAPI của A1), `search_pest_knowledge`, `assess_risk`, `get_weather`, `generate_report`.
- **LLM:** Google Gemini (gemini-3.8-flash) qua `src/agents/llm.py`. Nếu LLM lỗi thì chuyển sang deterministic planner (có ghi vào steps).
- **Chính sách an toàn:** câu hỏi về liều thuốc bị từ chối ở mọi chế độ. Khi tool lỗi và không có dữ liệu thì dừng, không bịa câu trả lời.

### Bảng rubric

| ID | Yêu cầu | Cách làm | Bằng chứng | Kết quả thật | Trạng thái |
|---|---|---|---|---|---|
| A2.1 | Mô tả bài toán | Từ detection thô ra insight giám sát đồng ruộng | `Assignment_2/README.md`, `docs/` | Định tính | DONE (nội dung) |
| A2.2 | Giải pháp | Agent ReAct + tool + câu trả lời bám bằng chứng | `src/agents/graph.py` | Định tính | DONE |
| A2.3 | Luồng ReAct | Vòng decision/action/observation, giới hạn 6 tool call, soft timeout, degrade khi lỗi | `reports/use_cases/live_gemini_latest.json` (7 use case) | Gemini live L01–L03: task_success 1.0 | DONE |
| A2.4 | Mô tả agent | 4 vai trò, `TOOL_OWNER` quyết định tool nào thuộc vai trò nào | `docs/components/agents.md` | — | DONE |
| A2.5 | Tool calling | 7 tool, validate tham số, kết quả có cấu trúc | `src/tools/tools.py`, tests | schema_validity 1.0 | DONE |
| A2.6 | Sequence diagram | Mermaid cho các use case chính | `docs/components/agents.md` | — | DONE |
| A2.7 | Dashboard giám sát | Langfuse v4 tự host bằng Docker (`scripts/langfuse.sh up`, 127.0.0.1:3003) | `reports/langfuse/langfuse_dashboard.png` | 5 trace, 30 observation lúc chụp | DONE (ít trace) |
| A2.8 | Trace | Mỗi câu hỏi là một trace Langfuse; vẫn giữ bản ghi JSONL cục bộ | `reports/langfuse/langfuse_trace.png`, `reports/runtime/traces.jsonl` | UC3: 3 lần gọi Gemini, 4 tool, 30.5 s, ~15k token | DONE |
| A2.9 | Đánh giá live | 7 evaluator: expected_tool_use, numeric_correctness, source_grounding, schema_validity, graceful_handling, latency_budget, task_success | `reports/evaluation/live_gemini_summary_20261208_195113.json`, `live_deterministic_summary_...`, `replay_summary.json`, `evaluators.md`, `reports/langfuse/langfuse_scores.png` | Điểm `eval.*` gắn vào từng trace Langfuse. Live (3 case, Gemini và deterministic): tất cả metric có áp dụng đều 1.0 (source_grounding: 0 case áp dụng). Replay: 12 case, task_success 1.0 | DONE (cỡ mẫu nhỏ) |
| A2.10 | Hạn chế | Xem mục 5 | docs, slides | — | PARTIAL |

Độ trễ: Gemini khoảng 8–17 s mỗi câu hỏi, deterministic dưới 0.3 s (progress.md).
Video demo A2: `Assignment_2/reports/demo/agrivision_demo_a2_gemini.mp4` (UC1–UC3 với Gemini thật, rồi Langfuse).

## 4. Quyết định kỹ thuật và bài học

- **Không dùng Triton:** máy không có NVIDIA container runtime để chạy Triton container, nên tự viết model server gRPC (ONNX Runtime + TensorRT EP, FP16, micro-batch) với cùng contract `inference.proto`
  (i7-11800H, GPU NVIDIA laptop). Cần nói rõ đây là lựa chọn có chủ đích khi thuyết trình.
- **ONNX one2one và one2many:** `best.onnx` xuất từ Colab (nms=False, head one2one) chỉ đạt mAP50 0.168 khi chạy qua server.
  Xuất lại với head one2many + NMS phía server (`optimized/model_640.onnx`) đạt mAP50 0.609 trên server path, và đây là bản mặc định hiện tại.
  Bài học: luôn đánh giá đúng đường suy luận sẽ triển khai, không chỉ dựa vào số của Ultralytics.
- **v2 bị bỏ:** yolo26s + mixup/copy_paste mất runtime Colab ở epoch 109 (val mAP50-95 lúc đó 0.442, thấp hơn 0.518 của v1).
  Colab chỉ cho một phiên GPU nên nhóm chuyển sang chạy v3.
- **v3 (YOLO26s @800, thêm dữ liệu công khai CC BY 4.0 và 126 hard negative):** test mAP50 0.747 / mAP50-95 0.497, thấp hơn v1 (0.772 / 0.526).
  Đổi lại, false positive trên 160 frame ruộng không có sâu giảm từ 25 xuống 4 (0.156 xuống 0.025 mỗi frame), và hết lỗi nhận nhầm "leaf roller".
  Theo quy tắc đặt trước (chỉ thay khi tốt hơn ở cả hai mặt), `models/current` giữ v1, còn v3 nằm trong `models/v3`.
  Nguồn: `Assignment_1/reports/training/v3/RESULTS.md`.
- **Hard negative** có hiệu quả rõ với FP ngoài thực địa. Ảnh phải resize xuống 512x288 vì giới hạn upload 10 MB của Colab.
- **Colab dễ mất phiên:** lưu checkpoint và bundle (`best.pt`, `best.onnx`, `manifest.json`) thường xuyên, rồi đưa vào repo bằng `make import-model`.
- **Langfuse:** ban đầu nhóm bỏ qua, ngày 2026-12-13 đã dựng bản tự host: chỉ mở cho máy này, có giới hạn RAM, secret sinh ngẫu nhiên trong file `.env` không commit.
  Evaluator vẫn chạy trong ứng dụng rồi gửi điểm lên, nên Langfuse tắt thì agent vẫn hoạt động.
- **Video giật:** trước đây dashboard chỉ hiện các frame AI đã xử lý (khoảng 5 fps). Giải pháp là phát video riêng ở 25 fps và chạy song song việc nén/giải nén ảnh,
  không phải ép model chạy nhanh hơn.
- **Trung thực về bằng chứng:** chế độ MOCK và REPLAY đều được gắn nhãn trên UI và trong báo cáo.

## 5. Hạn chế còn lại

- Langfuse chạy cục bộ trên laptop nên mới có ít trace, chưa có số liệu dài hạn.
- Đánh giá live chỉ có 3 case (L01–L03), replay 12 case. Metric source_grounding chưa có case áp dụng trong lần chạy live.
- Hai lớp bệnh trên lá (blight, blast) có AP50-95 thấp (khoảng 0.24–0.27). Tập test nhỏ (51 ảnh).
- Mô hình đang triển khai (v1) có FP cao trên video ruộng thật (0.156 mỗi frame). v3 tốt hơn ở điểm này nhưng có mAP thấp hơn.
- Server path đạt mAP50 0.609, thấp hơn 0.772 của Ultralytics do khác biệt tiền xử lý và hậu xử lý.
- Gemini mất 8–17 s cho câu hỏi thường, báo cáo 5 camera có thể hơn 30 s; phụ thuộc API key và mạng. Khi lỗi, hệ thống chuyển sang planner tất định.
- Media từ YouTube bị chặn tải (HTTP 403), phải dùng video do người dùng cung cấp. Luồng camera điện thoại thật cần 2 điện thoại trong cùng LAN.
- Video demo A1 (`reports/demo/agrivision_demo_real.mp4`) dùng mô hình thật nhưng nguồn video là giả lập (video YouTube phát lặp và ảnh test). Bản `agrivision_demo_mock.mp4` là MOCK.
- Tất cả benchmark chỉ chạy trên một laptop, chưa thử trên edge device.

## 6. Cách chạy nhanh

Chạy cả hai bài và Langfuse: `./start_all.sh`, dừng: `./stop_all.sh` (bỏ Langfuse: `NO_LANGFUSE=1 ./start_all.sh`). Chạy từng phần:

```bash
# Assignment 1
cd Assignment_1
make setup                       # uv sync, gRPC stubs, MediaMTX, media tổng hợp
make test                        # log -> reports/tests/
make import-model MODEL_DIR=/abs/path/bundle   # nếu chưa có trọng số
make streams-start               # MediaMTX + FFmpeg RTSP (STREAM_ARGS="--synthetic --simulate-phones")
make demo                        # mô hình thật (make demo-mock: detector MOCK)
make benchmark                   # benchmark mô hình + 1/3/5 luồng + biểu đồ
make stop && make streams-stop

# Assignment 2 (cần A1 đang chạy cho chế độ live)
cd ../Assignment_2
make setup                       # tạo .env: điền key Gemini nếu muốn dùng LLM thật
make test
make demo-replay                 # không cần A1 (nhãn REPLAY)
make demo                        # live với A1
make evaluate                    # chạy evaluator -> reports/
```
Slides: `cd slides && nice -n 19 .venv/bin/python build_deck.py --pdf` (32 slide, kèm hai video demo ở cuối).
