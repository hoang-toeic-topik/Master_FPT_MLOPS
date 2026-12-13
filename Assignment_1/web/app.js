// AgriVision A1 dashboard (plain JS, no build step). Polls the A1 API served from the same origin.
const $ = (s) => document.querySelector(s);
const fmt = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let panelsBuilt = false, cursor = null;

async function j(url, opt) { const r = await fetch(url, opt); return r.json(); }

async function refreshHealth() {
  try {
    const h = await j("/health");
    const m = $("#mode");
    m.textContent = `MODE: ${String(h.mode).toUpperCase()}${h.model_is_mock ? " (mock model)" : ""} · ${h.model_id || "no model"}`;
    m.className = "mode " + h.mode;
  } catch { $("#mode").textContent = "API unreachable"; }
}

function buildPanels(items) {
  const root = $("#panels"); root.innerHTML = "";
  const sel = $("#f-stream");
  for (const s of items) {
    const p = document.createElement("div"); p.className = "panel"; p.id = "p-" + s.stream_id;
    p.innerHTML = `<canvas width="640" height="360" role="img" aria-label="${esc(s.stream_id)} live"></canvas>
      <div class="meta"><b>${esc(s.stream_id)}</b><span>${esc(s.name)}</span><span class="st"></span>
      <span class="fps"></span><button data-id="${esc(s.stream_id)}">Reconnect</button></div>`;
    p.querySelector("button").onclick = async (e) => {
      const r = await j(`/api/v1/streams/${e.target.dataset.id}/reconnect`, { method: "POST" });
      e.target.textContent = r.error ? r.error.code : "requested";
      setTimeout(() => (e.target.textContent = "Reconnect"), 2000);
    };
    root.appendChild(p);
    sel.insertAdjacentHTML("beforeend", `<option>${esc(s.stream_id)}</option>`);
  }
  panelsBuilt = true;
  connectVideo();
}

// Live video: every camera over ONE WebSocket ([id length][id][jpeg]), drawn on canvases.
// The socket is closed while the tab is hidden, so a background tab costs no CPU.
let ws = null, retry = null;
const busy = {}, latest = {};
async function paint(id) {
  if (busy[id]) return;           // still decoding: keep only the newest frame
  busy[id] = true;
  try {
    while (latest[id]) {
      const blob = latest[id]; latest[id] = null;
      const bmp = await createImageBitmap(blob);
      const c = document.querySelector(`#p-${CSS.escape(id)} canvas`);
      if (c) {
        if (c.width !== bmp.width || c.height !== bmp.height) { c.width = bmp.width; c.height = bmp.height; }
        c.getContext("2d", { alpha: false }).drawImage(bmp, 0, 0);
      }
      bmp.close();
    }
  } catch { /* skip a broken frame */ } finally { busy[id] = false; }
}
function connectVideo() {
  clearTimeout(retry);
  if (!panelsBuilt || ws || document.hidden) return;
  const sock = ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/v1/ws/frames`);
  sock.binaryType = "arraybuffer";
  sock.onmessage = ({ data }) => {
    const n = new Uint8Array(data, 0, 1)[0];
    const id = new TextDecoder().decode(new Uint8Array(data, 1, n));
    latest[id] = new Blob([new Uint8Array(data, 1 + n)], { type: "image/jpeg" });
    paint(id);
  };
  sock.onclose = () => { if (ws === sock) { ws = null; retry = setTimeout(connectVideo, 1500); } };
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { const s = ws; ws = null; clearTimeout(retry); if (s) s.close(); } else connectVideo();
});

async function refreshStreams() {
  const { items } = await j("/api/v1/streams");
  if (!panelsBuilt && items.length) buildPanels(items);
  let met = {}; try { met = await j("/api/v1/metrics"); } catch {}
  for (const s of items) {
    const p = document.getElementById("p-" + s.stream_id); if (!p) continue;
    const st = p.querySelector(".st"); st.textContent = `${s.status} · ${s.source_mode}`; st.className = "st " + s.status;
    const ms = (met.streams || {})[s.stream_id] || {};
    p.querySelector(".fps").textContent =
      `video ${fmt(s.display_fps)} fps · AI ${fmt(s.inferred_fps)} fps · e2e p50 ${fmt(ms.e2e_latency_ms_p50, 0)} ms · rx ${s.frames_received} · inf ${s.frames_inferred} · drop ${s.frames_dropped}`;
  }
  if (met.error) { $("#global").innerHTML = `<div class="card">metrics: ${esc(met.error.message)}</div>`; return; }
  const q = met.queues || {}, sys = met.system || {};
  const hist = met.batch_size_histogram || {}; const maxH = Math.max(1, ...Object.values(hist));
  const bars = [1, 2, 3, 4, 5].map((k) => `<div title="batch ${k}: ${hist[k] || 0}" style="height:${(100 * (hist[k] || 0)) / maxH}%"></div>`).join("");
  $("#global").innerHTML = `
    <div class="card">Total inferred FPS<b>${fmt(met.inferred_fps_total)}</b></div>
    <div class="card">Model latency p50/p95<b>${fmt(met.model_latency_ms_p50, 0)} / ${fmt(met.model_latency_ms_p95, 0)} ms</b></div>
    <div class="card">E2E latency p50/p95<b>${fmt(met.e2e_latency_ms_p50, 0)} / ${fmt(met.e2e_latency_ms_p95, 0)} ms</b></div>
    <div class="card">Queue 1 / Queue 2<b>${q.queue1_total ?? "–"} / ${q.queue2 ?? "–"}</b></div>
    <div class="card">Batch now / mean<b>${met.current_batch_size ?? "–"} / ${fmt(met.mean_batch_size, 2)}</b><div class="hist-bars">${bars}</div></div>
    <div class="card">CPU / RAM<b>${fmt(sys.cpu_percent, 0)}% / ${fmt(sys.ram_percent, 0)}%</b></div>
    <div class="card">GPU / VRAM<b>${sys.gpu_util_percent !== undefined ? `${sys.gpu_util_percent}% / ${sys.vram_used_mb}/${sys.vram_total_mb} MB` : "n/a"}</b></div>`;
}

async function loadHistory(append = false) {
  const p = new URLSearchParams({ limit: 50, since: $("#f-since").value, only_with_detections: $("#f-only").checked });
  if ($("#f-stream").value) p.set("stream_id", $("#f-stream").value);
  if ($("#f-class").value.trim()) p.set("class_name", $("#f-class").value.trim());
  if (append && cursor) p.set("cursor", cursor);
  const r = await j("/api/v1/detections?" + p);
  if (r.error) { $("#hist").innerHTML = `<tr><td colspan=6>${esc(r.error.message)}</td></tr>`; return; }
  const rows = r.items.map((e) => `<tr><td>${esc(e.captured_at)}</td><td>${esc(e.stream_id)}</td><td>${e.frame_id}</td>
    <td><mark>${esc(e.source_mode.toUpperCase())}</mark></td>
    <td>${e.detections.length ? e.detections.map((d) => `${esc(d.class_name)} ${d.confidence.toFixed(2)}`).join(", ") : "<i>no boxes (not proof of healthy)</i>"}</td>
    <td>${fmt(e.e2e_latency_ms, 0)}</td></tr>`).join("");
  $("#hist").innerHTML = append ? $("#hist").innerHTML + rows : rows;
  cursor = r.next_cursor; $("#more").hidden = !cursor;
}

$("#filters").onsubmit = (e) => { e.preventDefault(); loadHistory(); };
$("#more").onclick = () => loadHistory(true);
refreshHealth(); refreshStreams().catch(() => {}); loadHistory().catch(() => {});
const every = (ms, fn) => setInterval(() => { if (!document.hidden) fn(); }, ms);
every(5000, refreshHealth);
every(2000, () => refreshStreams().catch(() => {}));
every(10000, () => loadHistory().catch(() => {}));
