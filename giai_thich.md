# Giải thích slide — AgriVision AI (33 slide)

Tài liệu cho người thuyết trình. Mọi số liệu dưới đây đều lấy từ deck hoặc file bằng chứng trong repo. Sơ đồ chi tiết: `so_do_flow.md`.

## Slide 1 — AgriVision AI (trang bìa)
- Đề tài: phát hiện sâu bệnh lúa thời gian thực trên nhiều luồng video (YOLO26n) + agent ReAct giám sát, quan sát bằng Langfuse.
- Gồm Lab 1 (A1, hệ thống suy luận) và Lab 2 (A2, agent).
- Gợi ý: "Mọi con số trong bài đều có file bằng chứng; dữ liệu giả lập/replay đều được ghi nhãn rõ."

## Slide 2 — System Overview: Lab 1 + Lab 2 + Langfuse
- Sơ đồ toàn hệ thống trên một trang, chia 3 khối màu.
- **Lab 1 (xanh lá, phía trên):** 5 camera giả lập (ffmpeg phát lặp video) → MediaMTX (RTSP :8554) → mỗi camera 1 luồng đọc, lấy 5 frame/giây → Queue 1 → worker gom tối đa 5 frame → model server riêng (gRPC :50051, YOLO26n, TensorRT FP16 trên GPU). Kết quả → Queue 2 → Display phát 25 fps lên dashboard qua WebSocket; đồng thời lưu SQLite và mở API chỉ đọc FastAPI :8001.
- **Lab 2 (xanh dương, dưới phải):** người dùng hỏi trên Agent UI :8002 → Orchestrator (LangGraph ReAct) gọi Gemini để quyết định → 3 agent: Monitoring (đọc Lab 1 qua HTTP GET, chỉ đọc), Knowledge & Risk (ghi chú có trích dẫn, BM25), Report (viết báo cáo chỉ từ bằng chứng đã thu).
- **Langfuse (vàng, dưới trái):** chạy bằng Docker ngay trên laptop. Mỗi câu hỏi là 1 trace gồm các lần gọi LLM, tool, số token và điểm eval.*; Langfuse web nhận trace, worker ghi vào ClickHouse/Postgres (Redis làm hàng đợi, MinIO lưu sự kiện gốc).
- Gợi ý: "Hai lab chỉ nối với nhau qua API chỉ đọc :8001, nên Lab 2 không thể làm hỏng luồng realtime của Lab 1."

## Slide 3 — Individual Lab #1
- Slide chuyển phần: YOLO26n fine-tune, phục vụ 5 luồng video song song qua hệ thống tách rời dùng hàng đợi (queue).

## Slide 4 — Problem Description (A1.1)
- Bài toán: sâu bệnh làm giảm năng suất; đi thăm đồng thủ công chậm, thưa.
- Ràng buộc: dataset nhỏ (~313 ảnh, 4 lớp), 1 GPU RTX 3050 Laptop 4 GB.
- Mục tiêu: 5 luồng độc lập, ≈5 FPS suy luận/luồng (tổng 25 FPS), model server tách riêng.
- Lưu ý: "không có box ≠ cây khỏe" — model không chẩn đoán cây.
- Gợi ý: "Câu hỏi là: một detector nhỏ có theo dõi nhiều camera gần thời gian thực trên laptop 4 GB không?"

## Slide 5 — Solutions (A1.2)
- Model: transfer learning từ YOLO26n pretrained COCO, đóng băng (freeze) 10 module đầu vì dữ liệu ít.
- Serving: server gRPC riêng; 1 RPC = 1 lần forward theo batch. Không dùng Triton (không có NVIDIA container runtime, image ~15 GB).
- Pipeline: mỗi luồng 1 thread nhận; Queue 1 có giới hạn → micro-batching ≤5 → Queue 2 → renderer → web UI; SQLite lưu sự kiện cho A2.
- Micro-batching: gom vài frame từ nhiều luồng thành một batch nhỏ để GPU xử lý một lần, nhanh hơn từng frame.
- Gợi ý: "Nguyên tắc: một luồng chậm/chết không bao giờ được chặn các luồng khác — bỏ frame cũ, không xếp hàng vô hạn."

## Slide 6 — Data Collection (A1.3)
- Dataset Roboflow "rice-disease-and-pest" (label-knoos), CC BY 4.0, COCO JSON, 4 lớp.
- Script coco_to_yolo.py kiểm tra class map, cắt/bỏ box lỗi, ảnh hỏng.
- Chống rò rỉ dữ liệu (leakage): chia split theo perceptual hash + tên gốc, để các ảnh augment cùng gốc nằm chung một split.
- Video: chỉ clip CC BY (AV3) được tái sử dụng tự do; clip test SYNTHETIC chỉ để thử pipeline.

## Slide 7 — Finetune YOLO26 Model (A1.4)
- Cấu hình: imgsz 640, freeze 10, epochs 50 / patience 10, batch 16, seed 42, Colab T4.
- Kết quả test: Precision 0.844, Recall 0.689, F1 0.759, mAP50 0.772, mAP50-95 0.526 (51 ảnh / 292 box).
- mAP50: độ chính xác trung bình khi box dự đoán trùng ≥50% (IoU 0.5) với box thật; mAP50-95 khắt khe hơn (trung bình IoU 0.5→0.95).
- AP50 theo lớp: blight 0.55, rice blast 0.63, rice bug 1.00, leaf roller 0.91.
- Gợi ý: "Tập test nhỏ nên độ bất định khá rộng."

## Slide 8 — Curves & Test Predictions (A1.4)
- Trái: đường loss/metric train-val (early stop). Phải: dự đoán trên ảnh test.
- AP50-95: blight 0.27, blast 0.24 (yếu — vết bệnh lan tỏa, ít box); rice bug 0.83, leaf roller 0.77 (tốt).

## Slide 9 — Inference System Architecture (A1.5)
- Sơ đồ: 5 nguồn qua MediaMTX → thread nhận mỗi luồng (decode, lấy 5 fps, resize) → Queue 1 bỏ frame cũ.
- Prediction worker lấy ≤5 frame round-robin, chờ tối đa 40 ms, gửi 1 lệnh PredictBatch gRPC; kết quả trả đúng thứ tự kèm stream/frame id.
- Kết quả → Queue 2 → phần hiển thị (Display). Phần này phát mọi frame ở 25 fps và vẽ kết quả gần nhất lên, nên video mượt dù model chỉ xử lý 5 fps mỗi camera.
- Kết quả cũng được ghi bất đồng bộ vào SQLite cho A2 đọc.
- Gợi ý: đi theo mũi tên từ trái sang phải trên sơ đồ.

## Slide 10 — Running System (A1.5)
- Ảnh dashboard mới: model thật, 3 video RTSP + 2 "điện thoại" GIẢ LẬP (phát ảnh test).
- Video 25 fps mỗi camera, model 5 fps mỗi camera; cả 5 ô dùng chung một WebSocket.
- Đo 60 giây: video 24.8–25 fps, model 25.25 fps tổng, e2e p50/p95 128/182 ms (`reports/pipeline/live_view_ws_20261213.json`).
- stream_id, frame_id, captured_at đi kèm từ đầu đến cuối; RPC timeout → bỏ batch, đếm lỗi, back off.
- Test: 50 passed.

## Slide 11 — Hardware Acceleration (A1.6)
- Batch 1: 125 ms trên CPU → 3.8 ms với TensorRT FP16 (nhanh 33×); throughput 158 ảnh/s (batch 5).
- TensorRT: bộ tối ưu suy luận của NVIDIA cho GPU. FP16: số thực 16-bit, nhẹ và nhanh hơn FP32.
- Phương pháp: cùng model/ảnh, warm-up, 30 vòng × 2 lần, CPU FP32 làm baseline.

## Slide 12 — Model Compression / Batch Processing (A1.7)
- Bảng forward p50 (b=1 / b=5): PyTorch FP32 14.3/24.1 ms; PyTorch FP16 13.7/15.3; ORT CUDA FP32 7.0/30.1; ORT TRT FP16 3.8/12.3 ms.
- Batching có lợi: batch 5 = 12.3 ms so với 5 × 3.8 ms; 158 vs 135 ảnh/s.
- FP16 gần như không mất độ chính xác: mAP50 0.772 → 0.776, mAP50-95 0.526 → 0.524. INT8 chưa đo.
- p50: trung vị (50% lần chạy nhanh hơn mức này).

## Slide 13 — Lesson Learned — ONNX Export Head (A1.7)
- YOLO26 có 2 head: one2one (không cần NMS) và one2many (cần NMS — lọc box trùng).
- Export Colab với nms=False giữ head one2one → trên server mAP50 chỉ 0.168.
- Re-export one2many + NMS phía server: ~0.608 mAP50, ORT CPU/CUDA/TRT FP16 khớp PyTorch.
- Lưu ý: số ở đây đo trên đường server, không so trực tiếp với mAP Ultralytics.
- Gợi ý: "Bài học: luôn kiểm tra file export trên đúng đường phục vụ, không chỉ checkpoint huấn luyện."

## Slide 14 — Accuracy Gaps — Field Video vs Test Set (A1.7)
- Video thực địa: người/cảnh rộng bị gán "rice-leaf roller" (conf ≈0.3–0.6); CAM03: 163 box leaf roller vs 1 box blast.
- Nguyên nhân: domain shift (dữ liệu cận cảnh vs video cảnh rộng), chỉ 217 ảnh train, lớp blight/blast yếu.
- Domain shift: dữ liệu thực tế khác phân bố dữ liệu huấn luyện.
- Gợi ý: thẳng thắn nhận hạn chế — đây là điểm cộng khi thuyết trình.

## Slide 15 — Accuracy Improvement Plan (A1.7)
- Xếp theo tác động/công sức: lọc theo thời gian (k-of-n frame), hard-negative mining (126 frame nền), công thức cho dữ liệu nhỏ, gộp dataset công khai, SAHI (chậm ≈4×), chỉnh ngưỡng conf.
- Hard-negative mining: thêm ảnh không có sâu bệnh để model bớt báo nhầm.
- FP trên 160 frame thực địa (conf 0.4): v1 25 box → v3 chỉ 4. Nhưng test mAP v3 thấp hơn (0.747 vs 0.772) → giữ v1, v3 làm ứng viên cho video thực địa; v2 bỏ.
- Gợi ý: "Đánh đổi: giảm báo nhầm ngoài đồng nhưng giảm chút mAP trên tập test."

## Slide 16 — Performance Testing (A1.8)
- 5 luồng liên tục: 24.4 FPS tổng (mục tiêu 25), drop 0.21%, e2e p95 538 ms, Q1 max 10.
- Restart CAM03: các luồng khác vẫn chạy (True), CAM03 trở lại online.
- Smoke test: 616 batch, 0 lỗi, 0 lỗi gán id, model p50 45.79 ms.
- p95: 95% lượt nhanh hơn mức này; e2e = từ lúc chụp frame đến khi có kết quả.

## Slide 17 — Individual Lab #2
- Slide chuyển phần: agent ReAct biến detection của A1 thành câu trả lời giám sát, có trace và đánh giá.

## Slide 18 — Problem Description (A2.1)
- A1 sinh hàng nghìn box ở mức từng frame, khó hành động. Cần trả lời: camera nào, xu hướng gì, kiểm tra gì tiếp — kèm độ bất định.
- Rủi ro: bịa số, khuyên quá tự tin, prompt injection qua text của tool.
- Yêu cầu: mọi con số phải đến từ output của tool.
- 3 use case: UC1 camera nhiều sâu nhất 30 phút; UC2 ý nghĩa rice blast ở CAM03; UC3 báo cáo 5 camera.

## Slide 19 — Solutions (A2.2)
- LangGraph vòng ReAct có giới hạn: Orchestrator + 3 agent chuyên trách; LLM qua bind_tools hoặc planner luật.
- 7 tool chỉ đọc, có kiểu; dữ liệu từ API A1 hoặc fixture replay; knowledge base có trích dẫn (BM25 — tìm kiếm theo từ khóa).
- Chế độ: live A1 (LLM thật) vs replay/test (dữ liệu SYNTHETIC, planner luật — KHÔNG phải LLM).

## Slide 20 — ReAct Workflow (A2.3)
- ReAct = Reason + Act: model suy luận, gọi tool, quan sát kết quả, lặp lại rồi kết luận.
- Giới hạn: ≤6 tool call, recursion limit, timeout tool 8 s.
- Tool call lỗi được sửa; LLM lỗi → fallback planner luật; số không có trong output tool bị gắn cờ (grounding check).
- Bản chạy LLM thật dùng Gemini trên dữ liệu A1 live.

## Slide 21 — Agents Description (A2.4)
- Orchestrator: chỉ chọn tool, giữ ngân sách, dừng.
- Monitoring: truy vấn A1, kiểm tra camera id/khung thời gian.
- Knowledge & Risk: tìm ghi chú có trích dẫn, đánh giá rủi ro chỉ từ dữ liệu quan sát.
- Report: báo cáo từ output đã thu; finalize: ghép câu trả lời + grounding check + nguồn.

## Slide 22 — Tool Calling Description (A2.5)
- 7 tool, ví dụ get_detection_history (limit ≤200), search_pest_knowledge (top_k ≤5).
- ToolResult: ok · data | error{code} | source_mode | ghi chú "dữ liệu không tin cậy".
- Luật rủi ro: unknown nếu offline, <5 frame, conf <0.40; elevated nếu ≥3 sự cố hoặc ≥20 box; conf TB <0.60 → tối đa moderate.
- Gợi ý: "Rủi ro là luật minh bạch, thiếu bằng chứng thì trả unknown."

## Slide 23 — Use Case Flow — UC1 (A2.6)
- Sơ đồ tuần tự: status → aggregate 30 phút → lịch sử camera đứng đầu → finalize + grounding → điểm eval gắn vào trace.

## Slide 24 — Use Case Flow — UC2 (A2.6)
- Aggregate CAM03 → tra knowledge base → tính rủi ro theo luật; conf thấp → giới hạn ở moderate.

## Slide 25 — Use Case Flow — UC3 (A2.6)
- Status + aggregate tất cả camera → Report agent tạo báo cáo, đánh dấu camera thiếu dữ liệu/conf thấp.

## Slide 26 — Monitoring with Langfuse (Dashboard) (A2.7)
- Langfuse: nền tảng quan sát LLM (trace, thời gian, token, điểm). Bản v4 tự host bằng Docker trên laptop, chỉ mở ở 127.0.0.1:3003.
- Ảnh chụp thật: 5 trace, 30 observation. Trong đó 4 trace là câu hỏi cho agent, 1 trace là lần kiểm tra kết nối.
- Observation = một bước trong trace (agent, lần gọi LLM hoặc tool).
- Gợi ý: "Số trace còn ít vì Langfuse mới được dựng; điều cần thấy là mọi câu hỏi đều được ghi lại."

## Slide 27 — Monitoring with Langfuse (Traces) (A2.8)
- Ảnh trace UC3 (báo cáo 5 camera): 30.5 giây, khoảng 15 nghìn token, 3 lần gọi Gemini và 4 lần gọi tool.
- Điểm nghẽn: lần gọi Gemini cuối mất 22 giây để viết báo cáo; các tool cộng lại chỉ khoảng 2.5 giây.
- Phía trên là điểm eval gắn vào trace: task_success 1.00, source_grounding 1.00, latency_budget 0.98, schema_validity 1.00.
- Gợi ý: "Nhờ trace, ta biết muốn nhanh hơn thì phải rút ngắn câu trả lời của LLM, không phải tối ưu API."

## Slide 28 — Live Evaluations with Langfuse (A2.9)
- 7 evaluator tất định: expected_tool_use, numeric_correctness, source_grounding, schema_validity, graceful_handling, latency_budget, task_success (đạt khi mọi chỉ số chính ≥0.8).
- Câu hỏi thật không có đáp án chuẩn, nên chỉ các điểm áp dụng được mới gửi lên Langfuse.
- LLM-as-judge (dùng LLM chấm điểm) đã cài nhưng tắt.
- Biểu đồ là 3 câu hỏi live do Gemini trả lời (8/12). source_grounding ghi "n/a" vì không câu nào trong 3 câu áp dụng được.
- Gợi ý: "3 câu là quá ít để kết luận chất lượng LLM. 12 câu replay dùng planner theo luật, chủ yếu chứng minh hệ thống chạy đúng."

## Slide 29 — Live Evaluations with Langfuse — Scores (A2.9)
- Bảng điểm thật trong Langfuse: mỗi câu hỏi có eval.task_success, eval.latency_budget, eval.schema_validity, và eval.source_grounding nếu áp dụng được.
- Cột Comment giải thích cách tính, ví dụ thời gian thực tế so với ngân sách 30 giây.
- Điểm không phải lúc nào cũng 1.0: câu trả lời chậm hơn ngân sách sẽ bị trừ điểm.

## Slide 30 — Limitations (A2.10)
- A2 kế thừa lỗi A1 (~313 ảnh, domain shift); số box ≠ số con sâu.
- Gemini live: L01–L03 task_success 1.0, độ trễ 8–17 s. Câu trả lời dài như báo cáo 5 camera có thể mất hơn 30 s. Grounding check gắn cờ số không có trong output tool.
- Replay là SYNTHETIC; live eval chỉ 3 case; Langfuse chạy cục bộ và mới có ít trace; rủi ro là chỉ báo, không phải chẩn đoán; không đưa liều thuốc.

## Slide 31 — Data Attribution
- 4 dataset Roboflow, đều CC BY 4.0; dữ liệu bổ sung được map về 4 lớp, lọc, khử trùng, chỉ dùng train v3.
- Video thực địa do người dùng cung cấp, chỉ làm luồng test.

## Slide 32 — Demo — Lab 1
- Video agrivision_demo_real.mp4 (64.8 s), quay màn hình dashboard mới với model thật. Bấm vào video để phát.
- 0:04 năm camera trực tiếp · 0:22 số liệu hệ thống · 0:31 ngắt và nối lại CAM03 · 0:45 lịch sử detection · 0:52 lọc CAM05 "rice bug" · 0:58 kết quả đo.
- Độ trễ trong video cao hơn số đo ở slide 10 vì phần mềm quay màn hình dùng chung CPU.

## Slide 33 — Demo — Lab 2 (Gemini)
- Gemini thật trên dữ liệu A1 live: UC1, UC2, UC3, sau đó mở Langfuse để xem trace, điểm và dashboard.
- Đoạn chờ được tua nhanh 6×; phụ đề ghi thời gian thật của từng câu hỏi.
- Gợi ý kết: "A1 chạy đủ 5 camera trên laptop 4 GB với video 25 fps; A2 trả lời có căn cứ, mọi bước đều xem lại được trong Langfuse."
