# Slides

`AgriVision_AI_Individual_Report.pptx` (and `.pdf`) covers both assignments. The last two slides hold the demo videos; they play
in the PPTX, not in the PDF. Speaker notes in Vietnamese: [`../giai_thich.md`](../giai_thich.md).

## Rebuild the deck

```bash
cd slides
uv venv && . .venv/bin/activate
uv pip install python-pptx matplotlib defusedxml
python build_deck.py --pdf      # --pdf needs LibreOffice
```

`build_deck.py` reads the numbers, screenshots and videos from the `reports/` folders. If evidence is missing, the slide shows a
marked PENDING box instead of a made-up value.

| Slides | Evidence |
|---|---|
| A1.3–A1.4 data and training | `Assignment_1/reports/training/`, model `manifest.json` |
| A1.5 architecture and dashboard | `Assignment_1/reports/pipeline/dashboard_*.png` |
| A1.6–A1.8 speed, compression, pipeline tests | `Assignment_1/reports/model/`, `Assignment_1/reports/benchmarks/` |
| A2.3–A2.6 agent flow and use cases | `Assignment_2/reports/use_cases/`, `Assignment_2/docs/components/agents.md` |
| A2.7–A2.9 Langfuse and evaluation | `Assignment_2/reports/langfuse/*.png`, `Assignment_2/reports/evaluation/` |
| Demo | `Assignment_1/reports/demo/agrivision_demo_real.mp4`, `Assignment_2/reports/demo/agrivision_demo_a2_gemini.mp4` |

## Record the demo videos again

Start the system with `./start_all.sh`, then from the repository root:

```bash
uv run --no-project --with websocket-client slides/record_demo.py a1
uv run --no-project --with websocket-client slides/record_demo.py a2
```

The script opens its own Chrome window and records only that window. It needs X11, `xwininfo`, FFmpeg and NVENC (or
`ENCODER=libx264`). Do not minimise the window. `a2` calls Gemini and needs Langfuse running. While the agent is thinking, the
video is sped up 6×, and the caption says so. Rebuild the deck afterwards.
