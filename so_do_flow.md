# Sơ đồ luồng hoạt động — Assignment 1 và Assignment 2

Dành cho người thuyết trình. GitHub hiển thị trực tiếp các sơ đồ Mermaid bên dưới.
Số liệu lấy từ `Assignment_1/reports/pipeline/live_view_ws_20261213.json` và `Assignment_2/reports/langfuse/`.

**Tóm tắt một câu:** A1 nhìn video và ghi lại "camera nào, lúc nào, thấy sâu bệnh gì"; A2 đọc dữ liệu đó để trả lời câu hỏi, và Langfuse ghi lại từng bước A2 đã làm.

## 1. Toàn hệ thống

```mermaid
flowchart LR
  V["5 luồng video RTSP<br/>CAM01–CAM05"] --> A1["Assignment 1<br/>YOLO26n, 5 camera<br/>cổng 8001"]
  A1 --> DB[("SQLite<br/>lịch sử detection")]
  A1 --> UI1["Dashboard A1<br/>video + khung nhận diện"]
  DB -->|"API chỉ đọc (HTTP)"| A2["Assignment 2<br/>agent ReAct + Gemini<br/>cổng 8002"]
  U["Người dùng"] -->|"câu hỏi"| A2
  A2 -->|"câu trả lời + nguồn"| U
  A2 -.->|"trace + điểm đánh giá"| LF["Langfuse tự host<br/>cổng 3003"]
```

1. A1 chạy liên tục, không cần A2. A2 chỉ **đọc** dữ liệu của A1, không điều khiển camera.
2. Hai bên nối với nhau bằng HTTP API, nên có thể thay hoặc sửa một bên mà không đụng bên kia.
3. Langfuse hỏng hoặc tắt thì A2 vẫn trả lời bình thường; trace vẫn có bản ghi cục bộ dạng JSONL.

## 2. Assignment 1 — từ video đến khung nhận diện

```mermaid
flowchart TD
  F["3 video lặp + 2 điện thoại giả lập"] --> M["MediaMTX<br/>RTSP :8554"]
  M --> R["StreamReceiver<br/>1 thread cho mỗi camera"]
  R -->|"5 hình/giây mỗi camera"| Q1["Queue 1<br/>tối đa 2 hình/camera, bỏ hình cũ"]
  Q1 --> P["PredictionWorker<br/>gom batch tối đa 5, chờ tối đa 40 ms"]
  P -->|"gRPC PredictBatch"| S["Model server :50051<br/>YOLO26n, TensorRT FP16"]
  S -->|"kết quả đúng thứ tự"| P
  P --> Q2["Queue 2<br/>có giới hạn"]
  Q2 -->|"kết quả nhận diện"| D["DisplayHub<br/>phát 25 hình/giây, vẽ khung"]
  R -->|"mọi hình đã giải mã"| D
  D -->|"1 WebSocket cho cả 5 camera"| W["Dashboard :8001"]
  P -->|"ghi bất đồng bộ"| DB[("SQLite")]
  DB --> API["FastAPI<br/>/detections, /aggregate, /streams, /metrics"]
  API --> W
  API --> A2["Assignment 2"]
```

1. **Nhận video:** mỗi camera có một thread riêng. Một camera mất kết nối thì tự nối lại, 4 camera kia vẫn chạy.
2. **Queue 1:** chỉ giữ 2 hình mới nhất của mỗi camera. Khi quá tải, hệ thống bỏ hình cũ thay vì để độ trễ tăng dần.
3. **Gom batch (micro-batching):** lấy tối đa 5 hình từ nhiều camera rồi xử lý một lần, GPU hiệu quả hơn xử lý từng hình.
4. **Model server:** là tiến trình riêng, nhận ảnh qua gRPC. Mỗi lần gọi là một lần chạy model cho cả batch.
5. **Hai đường riêng cho video và AI:** AI chỉ xử lý 5 hình/giây mỗi camera, còn DisplayHub phát mọi hình ở 25 hình/giây và vẽ kết quả gần nhất lên. Nhờ vậy video mượt mà không cần AI chạy nhanh hơn.
6. **Lưu lịch sử:** mỗi hình đã xử lý thành một sự kiện trong SQLite. FastAPI cung cấp dữ liệu này cho dashboard và A2.

### Ví dụ: một hình của CAM03

1. Thread của CAM03 giải mã hình. Hình này đi thẳng vào DisplayHub, và vì đến lượt lấy mẫu nên cũng vào Queue 1 kèm `stream_id`, `frame_id`, `captured_at`.
2. PredictionWorker gom hình này với hình của các camera khác, nén JPEG và gửi một lệnh `PredictBatch`.
3. Model server trả về, ví dụ, một khung "rice blast" kèm độ tin cậy và đúng `stream_id` + `frame_id` ban đầu.
4. Kết quả được ghi vào SQLite và đưa sang DisplayHub. DisplayHub giữ hình lại 0,45 giây trước khi phát, nên thường đã có kết quả để vẽ khung đúng hình.

Đo thật trong 60 giây, 5 camera:

| Chỉ số | Kết quả |
|---|---|
| Video trên dashboard | 24,8–25 hình/giây mỗi camera |
| AI xử lý | 25,25 hình/giây tổng cộng (mục tiêu 25) |
| Từ lúc nhận hình đến khi có kết quả | 128 ms (p50), 182 ms (p95) |

p50 nghĩa là một nửa số hình nhanh hơn mức này; p95 nghĩa là 95% số hình nhanh hơn.

## 3. Assignment 2 — từ câu hỏi đến câu trả lời

```mermaid
flowchart TD
  U["Câu hỏi của người dùng"] --> O["Orchestrator<br/>Gemini chọn tool cần gọi"]
  O -->|"cần số liệu"| MON["Monitoring Agent"]
  O -->|"cần kiến thức, rủi ro"| KR["Knowledge & Risk Agent"]
  O -->|"cần báo cáo"| REP["Report Agent"]
  MON --> T1["get_stream_status<br/>get_detection_history<br/>aggregate_detections"]
  KR --> T2["search_pest_knowledge<br/>assess_risk<br/>get_weather"]
  REP --> T3["generate_report"]
  T1 --> A1["API của Assignment 1"]
  T2 --> KB["knowledge/*.md<br/>ghi chú có trích dẫn"]
  T1 & T2 & T3 -->|"kết quả tool"| O
  O -->|"đủ dữ liệu hoặc hết 6 lượt gọi tool"| FIN["finalize<br/>kiểm tra từng con số, gom nguồn"]
  FIN --> ANS["Câu trả lời"]
  O -.-> LF["Langfuse<br/>LLM, tool, thời gian, token, điểm"]
  FIN -.-> LF
```

1. **ReAct = suy luận rồi hành động:** Gemini đọc câu hỏi, chọn tool, xem kết quả, rồi quyết định gọi tiếp hay trả lời.
2. **Agent chuyên trách:** mỗi tool thuộc về đúng một agent. Orchestrator chỉ chọn tool, agent chuyên trách mới thực thi và kiểm tra tham số.
3. **Có giới hạn:** tối đa 6 lượt gọi tool cho mỗi câu hỏi, nên không lặp vô hạn.
4. **Kiểm tra số liệu (grounding check):** mọi con số trong câu trả lời phải có trong kết quả tool. Số nào không tìm thấy sẽ bị gắn cờ cho người đọc thấy.
5. **Khi có lỗi:** Gemini lỗi thì chuyển sang bộ lập kế hoạch theo luật; A1 tắt thì báo không có dữ liệu, không bịa số.
6. **Langfuse:** mỗi câu hỏi là một trace, gồm từng lần gọi LLM, từng tool, số token và các điểm `eval.*`.

### Ví dụ: "Lập báo cáo cho cả 5 camera" (trace thật trong Langfuse)

| Bước | Việc xảy ra | Thời gian |
|---|---|---|
| 1 | Gemini chọn hai tool về trạng thái và số liệu | 3,10 s |
| 2 | `get_stream_status`, rồi `aggregate_detections` | 0,02 s và 2,47 s |
| 3 | Gemini thấy đủ số liệu, chọn tool báo cáo và kiến thức | 2,87 s |
| 4 | `generate_report`, rồi `search_pest_knowledge` | khoảng 0,01 s |
| 5 | Gemini viết báo cáo hoàn chỉnh | 21,95 s |

Tổng cộng 30,5 giây và khoảng 15 nghìn token. Phần lớn thời gian là lúc Gemini viết câu trả lời, không phải lúc đọc dữ liệu từ A1.
Ảnh trace: `Assignment_2/reports/langfuse/langfuse_trace.png`.

## 4. Câu hỏi hay gặp

- **Vì sao AI chỉ 5 hình/giây?** Sâu bệnh thay đổi chậm, 5 hình/giây là đủ và vừa sức GPU 4 GB. Video vẫn mượt vì được phát riêng.
- **Vì sao tách model server?** Để đổi hoặc khởi động lại model mà không dừng phần nhận video, và để cả 5 camera dùng chung một GPU.
- **Số box có phải số con sâu không?** Không. Một con xuất hiện trong 50 hình sẽ tạo 50 box.
- **Dữ liệu có thật không?** Model và Gemini là thật. Nguồn video là giả lập: 3 video YouTube phát lặp và 2 "điện thoại" phát ảnh test.
