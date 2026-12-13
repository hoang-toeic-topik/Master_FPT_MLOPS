#!/usr/bin/env python3
"""Record the demo videos from the running stack (./start_all.sh): real screen recording of one Chrome window.

  uv run --no-project --with websocket-client slides/record_demo.py a1   # Assignment 1 dashboard
  uv run --no-project --with websocket-client slides/record_demo.py a2   # Assignment 2 agent, UC1-UC3

A separate Chrome window with an empty profile is opened and driven over CDP; ffmpeg x11grab captures that window only
(by window id), so other windows, tabs and notifications never get into the video. Needs X11, xwininfo and NVENC (or
set ENCODER=libx264). Do not minimise the window while recording. The caption bar is added by this script; everything above it is the real UI. While the agent is thinking the video is sped up (WAIT_SPEED) and
the caption says so.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent
W, H, PORT = 1600, 900, 9333
ENCODER = os.environ.get("ENCODER", "h264_nvenc")
WAIT_SPEED = 6.0
A1_URL, A2_URL, LF_URL = "http://127.0.0.1:8001/", "http://127.0.0.1:8002/", "http://127.0.0.1:3003"


class Recorder:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="agri_demo_"))
        pref = self.tmp / "profile/Default/Preferences"
        pref.parent.mkdir(parents=True)
        pref.write_text(json.dumps({"credentials_enable_service": False, "profile": {"password_manager_enabled": False}}))
        self.proc = subprocess.Popen(
            ["google-chrome", "--app=data:text/html,<title>agri-demo-rec</title>", f"--remote-debugging-port={PORT}",
             f"--user-data-dir={self.tmp}/profile", f"--window-size={W},{H + 40}", "--window-position=80,30", "--no-first-run",
             "--no-default-browser-check", "--hide-scrollbars", "--mute-audio", "--disable-extensions",
             "--disable-features=CalculateNativeWinOcclusion,Translate,PasswordManagerOnboarding", "--disable-save-password-bubble", "--password-store=basic", "--disable-backgrounding-occluded-windows",
             "--disable-renderer-backgrounding", f"--remote-allow-origins=http://127.0.0.1:{PORT}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Chrome did not start")
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], origin=f"http://127.0.0.1:{PORT}", max_size=None)
        self.lock, self.n, self.replies = threading.Lock(), 0, {}
        self.rec = None
        self.t0 = 0.0
        self.speed: list[tuple[float, float]] = []  # (video time, speed from then on)
        threading.Thread(target=self._read, daemon=True).start()
        self.cmd("Page.enable")
        # no text selection by stray key presses while the window has the focus
        self.cmd("Page.addScriptToEvaluateOnNewDocument", source="addEventListener('DOMContentLoaded',()=>{document.documentElement.style.userSelect='none'})")
        self.cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        win = self.cmd("Browser.getWindowForTarget")["windowId"]
        iw, ih, ow, oh = json.loads(self.js("JSON.stringify([innerWidth,innerHeight,outerWidth,outerHeight])"))
        self.cmd("Browser.setWindowBounds", windowId=win, bounds={"width": ow + W - iw, "height": oh + H - ih})
        time.sleep(1.5)
        tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True, check=True).stdout
        self.wid = next(x for x in tree.splitlines() if "agri-demo-rec" in x).split()[0]

    def _send(self, method, params):
        with self.lock:
            self.n += 1
            self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
            return self.n

    def _read(self):
        while True:
            try:
                m = json.loads(self.ws.recv())
            except Exception:
                return
            if "id" in m:
                self.replies[m["id"]] = m

    def cmd(self, method, **params):
        i = self._send(method, params)
        end = time.time() + 30
        while i not in self.replies:
            if time.time() > end:
                raise TimeoutError(method)
            time.sleep(0.005)
        r = self.replies.pop(i)
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r["result"]

    def js(self, code):
        r = self.cmd("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def goto(self, url, ready):
        self.cmd("Page.navigate", url=url)
        self.wait(ready)

    def wait(self, cond, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if self.js(f"!!({cond})"):
                    return
            except Exception:
                pass
            time.sleep(0.2)
        raise TimeoutError(cond)

    def caption(self, text):
        self.js("""(t=>{let c=document.getElementById('__cap');if(!c){c=document.createElement('div');c.id='__cap';
          c.style.cssText='position:fixed;left:0;right:0;bottom:0;z-index:99999;background:rgba(17,40,22,.94);color:#fff;'+
          'font:600 21px/1.35 Ubuntu,sans-serif;padding:13px 26px;border-top:3px solid #7cc47f';document.body.appendChild(c);
          document.body.style.paddingBottom='70px'}
          c.textContent=t})(%s)""" % json.dumps(text))

    def card(self, title, lines, seconds):
        body = "".join(f"<p>{x}</p>" for x in lines)
        html = ("<body style='margin:0;height:100vh;display:flex;flex-direction:column;justify-content:center;padding:0 110px;"
                "box-sizing:border-box;background:#1b4d20;color:#fff;font:400 27px/1.45 Ubuntu,sans-serif'>"
                f"<h1 style='font-size:54px;line-height:1.15;margin:0 0 26px'>{title}</h1>{body}</body>")
        self.cmd("Page.navigate", url="data:text/html;charset=utf-8;base64," + base64.b64encode(html.encode()).decode())
        time.sleep(seconds)

    def start(self, fps=25):
        """Capture the Chrome window, cropped to the page area (no title bar)."""
        wid = self.wid
        info = subprocess.run(["xwininfo", "-id", wid], capture_output=True, text=True, check=True).stdout
        ww, wh = (int(re.search(rf"{k}: (\d+)", info)[1]) for k in ("Width", "Height"))
        iw, ih = json.loads(self.js("JSON.stringify([innerWidth,innerHeight])"))
        left, top = (ww - iw) // 2, wh - ih - (ww - iw) // 2
        print(f"window {wid} {ww}x{wh}, page {iw}x{ih} at +{left}+{top}")
        q = ["-preset", "p4", "-rc", "vbr", "-cq", "19"] if "nvenc" in ENCODER else ["-preset", "veryfast", "-crf", "18"]
        self.rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0", "-framerate", str(fps),
                                     "-window_id", wid, "-i", os.environ["DISPLAY"], "-vf", f"crop={iw // 2 * 2}:{ih // 2 * 2}:{left}:{top}",
                                     *([] if "nvenc" in ENCODER else ["-pix_fmt", "yuv420p"]), "-c:v", ENCODER, *q, str(self.tmp / "raw.mkv")], stdin=subprocess.DEVNULL)
        self.t0 = time.time()
        time.sleep(1.0)
        if self.rec.poll() is not None:
            raise RuntimeError("screen capture did not start")

    def mark(self, sel):
        """Outline one element of the page ('' removes it)."""
        self.js("document.querySelectorAll('.__m').forEach(e=>{e.classList.remove('__m');e.style.outline='';e.style.outlineOffset=''});" +
                (f"(e=>{{e.classList.add('__m');e.style.outline='4px solid #e53935';e.style.outlineOffset='3px'}})(document.querySelector({json.dumps(sel)}))" if sel else ""))

    def set_speed(self, s):
        self.speed.append((time.time() - self.t0, s))

    def scroll_to(self, sel, margin=20):
        self.js(f"window.scrollTo({{top:document.querySelector({json.dumps(sel)}).getBoundingClientRect().top+scrollY-{margin},behavior:'smooth'}})")
        time.sleep(1.0)

    def scroll_top(self):
        self.js("window.scrollTo({top:0,behavior:'smooth'})")
        time.sleep(0.8)

    def shot(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(self.cmd("Page.captureScreenshot", format="png")["data"]))

    def finish(self, out: Path):
        total = time.time() - self.t0
        self.rec.send_signal(signal.SIGINT)
        self.rec.wait(20)
        self.proc.terminate()
        self.proc.wait(10)
        marks = [(1.0, 1.0)] + self.speed + [(total, 1.0)]  # drop the first second (blank page)
        parts, n = [], 0
        for (a, sp), (b, _) in zip(marks, marks[1:]):
            if b - a > 0.05:
                parts.append(f"[0:v]trim={a:.2f}:{b:.2f},setpts=(PTS-STARTPTS)/{sp}[v{n}]")
                n += 1
        graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1,fps=25[v]"
        part = out.with_suffix(".part.mp4")  # renamed only when complete: an interrupted run keeps the old video
        subprocess.run(["nice", "-n", "19", "ffmpeg", "-y", "-loglevel", "error", "-i", str(self.tmp / "raw.mkv"), "-filter_complex", graph,
                        "-map", "[v]", "-c:v", "libx264", "-threads", "4", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(part)], check=True)
        part.replace(out)
        print("saved", out)
        shutil.rmtree(self.tmp, ignore_errors=True)


def langfuse_login(r: Recorder) -> str:
    """Sign in to the local Langfuse with the generated account (infra/langfuse/.env, git-ignored)."""
    env = dict(x.split("=", 1) for x in (ROOT / "Assignment_2/infra/langfuse/.env").read_text().splitlines() if "=" in x and x[0] != "#")
    r.goto(LF_URL + "/auth/sign-in", "document.querySelector('input[name=password]')")
    time.sleep(2)
    for name, key in (("email", "LANGFUSE_INIT_USER_EMAIL"), ("password", "LANGFUSE_INIT_USER_PASSWORD")):
        r.js(f"document.querySelector('input[name={name}]').focus()")
        r.cmd("Input.insertText", text=env[key])
    r.js("document.querySelector('input[name=password]').form.requestSubmit()")
    r.wait("!location.pathname.startsWith('/auth')", 60)
    return f"{LF_URL}/project/agrivision-a2"


def a1():
    demo = ROOT / "Assignment_1/reports/demo"
    keys = demo / "real_keyframes"
    r = Recorder()
    r.start()
    r.card("AgriVision AI — Assignment 1",
           ["Fine-tuned YOLO26n · 5 RTSP streams · micro-batching · gRPC model server (TensorRT FP16)",
            "Real model. SIMULATED inputs: CAM01–03 are looped YouTube videos, CAM04–05 play held-out test images.",
            "Laptop: RTX 3050 4 GB"], 5)
    r.goto(A1_URL, "document.querySelectorAll('.panel canvas').length===5")
    r.caption("Five cameras live: video plays at 25 fps, the model runs on 5 frames per second per camera")
    time.sleep(16)
    r.shot(keys / "01_a1_dashboard.png")
    r.mark("#global")
    r.caption("System metrics: total inferred FPS, model and end-to-end latency, queue depth, batch size, CPU and GPU")
    time.sleep(8)
    r.shot(keys / "02_a1_metrics.png")
    r.mark("#p-CAM03")
    r.caption("Fault test: reconnect CAM03. Its receiver restarts while the other four cameras keep running")
    time.sleep(2)
    r.js("document.querySelector('#p-CAM03 button').click()")
    time.sleep(1.5)
    r.shot(keys / "03_a1_cam03_reconnect.png")
    time.sleep(9)
    r.mark("")
    r.scroll_to("#filters", 170)
    r.caption("Detection history: one event per inferred frame, stored in SQLite and served by the read-only API")
    time.sleep(6)
    r.js("document.querySelector('#f-stream').value='CAM05';document.querySelector('#f-class').value='rice bug';document.querySelector('#filters').requestSubmit()")
    r.caption("Filter: CAM05, class “rice bug”. Assignment 2 reads the same data")
    time.sleep(6)
    r.shot(keys / "04_a1_history_filter.png")
    ev = json.loads((ROOT / "Assignment_1/reports/pipeline/live_view_ws_20261213.json").read_text())
    p, s = ev["pipeline"], ev["streams"].values()
    r.card("Measured on this laptop", [
        f"Video: {min(x['display_fps'] for x in s):.0f} fps on every camera",
        f"Model: {p['inferred_fps_total']:.1f} frames per second in total (target 25)",
        f"End-to-end latency p50 / p95: {p['e2e_latency_ms_p50']:.0f} / {p['e2e_latency_ms_p95']:.0f} ms",
        "<small style='opacity:.8'>60 s run, 2026-12-13 · reports/pipeline/live_view_ws_20261213.json</small>",
        "<small style='opacity:.8'>Known limit: on field video the model sometimes boxes people or wide scenes by mistake.</small>"], 6)
    r.finish(demo / "agrivision_demo_real.mp4")


def a2():
    demo, lf = ROOT / "Assignment_2/reports/demo", ROOT / "Assignment_2/reports/langfuse"
    r = Recorder()
    base = langfuse_login(r)  # before the recording starts
    r.goto("about:blank", "document.body")
    r.start(fps=12)  # mostly still pages
    r.card("AgriVision AI — Assignment 2",
           ["ReAct agent (LangGraph): reason → call a tool → observe → answer with evidence",
            "Real Gemini LLM on live Assignment 1 detections",
            "Every request is traced and scored in a self-hosted Langfuse",
            "<small style='opacity:.8'>Assignment 1 inputs are SIMULATED streams. Waiting time is sped up 6×.</small>"], 5)
    r.shot(demo / "a2_gemini_00_title.png")
    r.goto(A2_URL, "document.querySelector('#llm').textContent.includes('gemini')")
    walls = {}
    for i, intro in enumerate(["UC1: which camera saw the most pests in the last 30 minutes?",
                               "UC2: what might rice blast on CAM03 mean, and what to inspect next?",
                               "UC3: report for all five cameras, with missing or weak evidence"], 1):
        r.scroll_top()
        r.js("$('ans').innerHTML='';$('meta').innerHTML='';$('tc').innerHTML='';$('src').innerHTML='';$('steps').innerHTML=''")
        r.caption(intro)
        time.sleep(2.5)
        t0 = time.time()
        r.js(f"document.querySelectorAll('button[data-q]')[{i - 1}].click()")
        r.caption(intro + "   (agent working, video 6× faster)")
        r.set_speed(WAIT_SPEED)
        r.wait("$('busy').textContent===''&&$('ans').textContent.length>20", 180)
        walls[f"uc{i}"] = round(time.time() - t0, 1)
        r.set_speed(1.0)
        prov = r.js("$('meta').textContent")
        print(f"uc{i}", walls[f"uc{i}"], "s |", prov)
        if "gemini" not in prov:
            raise RuntimeError("not answered by Gemini; not recording a fallback as an LLM run")
        ok = "grounded: true" in prov
        r.caption(f"UC{i} answer in {walls[f'uc{i}']:.0f} s (real time). Number check against tool results: {'passed' if ok else 'flagged some numbers'}")
        r.scroll_to("#meta", 120)
        r.shot(demo / f"a2_gemini_uc{i}_answer.png")
        time.sleep(5)
        bottom = r.js("$('ans').getBoundingClientRect().bottom-innerHeight+90")
        if bottom > 60:
            r.js(f"window.scrollBy({{top:{bottom},behavior:'smooth'}})")
            time.sleep(5)
        r.js("window.scrollTo({top:$('tc').closest('article').getBoundingClientRect().top+scrollY-70,behavior:'smooth'})")
        r.caption(f"UC{i} tool calls and decision steps: which agent called which tool, with arguments and time")
        time.sleep(1)
        r.shot(demo / f"a2_gemini_uc{i}_tools.png")
        time.sleep(5)
    tid = r.js("$('meta').textContent.match(/[0-9a-f]{32}/)[0]")
    for path, name, sec, text in (
            (f"/traces/{tid}", "langfuse_trace", 9, "Langfuse trace of UC3: every LLM and tool call with time, tokens and eval.* scores"),
            ("/scores", "langfuse_scores", 6, "Langfuse scores: the live evaluators rate every request"),
            ("", "langfuse_dashboard", 7, "Langfuse dashboard: traces and observations over time")):
        r.set_speed(WAIT_SPEED)
        r.cmd("Page.navigate", url=base + path)
        time.sleep(9)
        r.set_speed(1.0)
        r.shot(lf / f"{name}.png")
        r.caption(text)
        time.sleep(sec)
    r.finish(demo / "agrivision_demo_a2_gemini.mp4")
    print(json.dumps(walls))


if __name__ == "__main__":
    {"a1": a1, "a2": a2}[sys.argv[1]]()
