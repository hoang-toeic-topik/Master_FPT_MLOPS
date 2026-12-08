"""Start the A2 API + UI on 127.0.0.1:${A2_API_PORT:-8002}. Usage: uv run python scripts/run_a2.py [--mode replay|live]"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception: pass
import uvicorn
p = argparse.ArgumentParser(); p.add_argument("--mode", choices=["replay", "live"], default=os.getenv("A2_MODE", "replay"))
p.add_argument("--host", default=os.getenv("A2_API_HOST", "127.0.0.1")); p.add_argument("--port", type=int, default=int(os.getenv("A2_API_PORT", "8002")))
a = p.parse_args(); os.environ["A2_MODE"] = a.mode
uvicorn.run("src.api.main:app", host=a.host, port=a.port, log_level="info")
