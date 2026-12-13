# Assignment 2 demo video — Gemini on live A1 detections

File: `agrivision_demo_a2_gemini.mp4` (H.264, 1600x900, 25 fps, no audio). Recorded 2026-12-13 with the new UI.

**What is real:** the answers come from Gemini (`gemini-3.8-flash`) calling tools on live Assignment 1 data, and every request is
traced in a self-hosted Langfuse. The recorder stops if an answer does not come from Gemini.

**What is simulated:** the Assignment 1 camera inputs (looped videos and held-out test images).

## Content
1. Title card.
2. UC1: which camera saw the most pests in the last 30 minutes.
3. UC2: what rice blast on CAM03 might mean and what to inspect next, with sources.
4. UC3: report for all five cameras.
5. Langfuse: the UC3 trace, the score table and the dashboard.

Each use case shows the answer, then the tool calls and decision steps. Waiting time is sped up 6×; the caption gives the real time
and the result of the number check against tool output.

Key frames: `a2_gemini_00_title.png`, `a2_gemini_uc{1,2,3}_answer.png`, `a2_gemini_uc{1,2,3}_tools.png`.

## Record it again
```bash
./start_all.sh        # A1, A2 and Langfuse; needs a Gemini key in Assignment_2/.env
uv run --no-project --with websocket-client slides/record_demo.py a2
```
