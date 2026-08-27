"""
annotate_ui.py

Local Web Annotation Tool for HiACC Validation Set (Thinking Pauses & Complete Turns).
Run:
    python annotate_ui.py
Open:
    http://localhost:8000
"""

import os
import sys
import json
import uuid
import soundfile as sf
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_AUDIO_DIR = os.path.join(BASE_DIR, "raw_splits", "val", "audio")
VAL_MANIFEST = os.path.join(BASE_DIR, "raw_splits", "val", "manifest.json")

VAL_OUT_DIR = os.path.join(BASE_DIR, "dataset_smart_turn_hinglish", "val")
COMPLETE_DIR = os.path.join(VAL_OUT_DIR, "hin-eng", "complete")
INCOMPLETE_DIR = os.path.join(VAL_OUT_DIR, "hin-eng", "incomplete")
OUT_MANIFEST = os.path.join(VAL_OUT_DIR, "metadata.jsonl")

os.makedirs(COMPLETE_DIR, exist_ok=True)
os.makedirs(INCOMPLETE_DIR, exist_ok=True)

if not os.path.exists(VAL_MANIFEST):
    print(f"Error: {VAL_MANIFEST} not found. Run prepare_raw_splits.py first.")
    sys.exit(1)

with open(VAL_MANIFEST, "r", encoding="utf-8") as f:
    RAW_ITEMS = json.load(f)

# Load existing annotations
ANNOTATIONS = {}
if os.path.exists(OUT_MANIFEST):
    with open(OUT_MANIFEST, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    obj = json.loads(line)
                    raw_fn = obj.get("raw_filename")
                    if raw_fn:
                        ANNOTATIONS[raw_fn] = obj
                except Exception:
                    pass


class AnnotationHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urlparse(self.path)
        clean_path = parsed.path

        if clean_path == "/" or clean_path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        elif clean_path == "/api/items":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            data = []
            for idx, it in enumerate(RAW_ITEMS):
                fn = it["filename"]
                ann = ANNOTATIONS.get(fn)
                data.append({
                    "index": idx,
                    "filename": fn,
                    "spoken_text": it["spoken_text"],
                    "duration_sec": it["duration_sec"],
                    "category": it.get("category", "adult"),
                    "annotated": ann is not None,
                    "endpoint_bool": ann["endpoint_bool"] if ann else None,
                    "midfiller": ann.get("midfiller", False) if ann else False,
                    "endfiller": ann.get("endfiller", False) if ann else False,
                })
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        elif clean_path.startswith("/api/audio/"):
            fn = os.path.basename(clean_path)
            audio_path = os.path.join(VAL_AUDIO_DIR, fn)
            if os.path.exists(audio_path):
                with open(audio_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(content)
                return
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(f"Audio file not found: {audio_path}".encode("utf-8"))
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/save":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))

            idx = payload["index"]
            raw_item = RAW_ITEMS[idx]
            fname = raw_item["filename"]

            endpoint_bool = bool(payload["endpoint_bool"])
            midfiller = bool(payload.get("midfiller", False))
            endfiller = bool(payload.get("endfiller", False))
            spoken_text = payload.get("spoken_text", raw_item["spoken_text"]).strip()

            uid = os.path.splitext(fname)[0]

            src_wav = os.path.join(VAL_AUDIO_DIR, fname)
            target_dir = COMPLETE_DIR if endpoint_bool else INCOMPLETE_DIR
            out_flac_path = os.path.join(target_dir, f"{uid}.flac")

            if existing and existing.get("audio_path") and os.path.exists(existing["audio_path"]) and existing["audio_path"] != out_flac_path:
                try:
                    os.remove(existing["audio_path"])
                except Exception:
                    pass

            audio, sr = sf.read(src_wav, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            sf.write(out_flac_path, audio, 16000, format="FLAC", subtype="PCM_16")

            rel_flac_path = os.path.relpath(out_flac_path, BASE_DIR)

            record = {
                "id": uid,
                "raw_filename": fname,
                "language": "hin-eng",
                "endpoint_bool": endpoint_bool,
                "midfiller": midfiller,
                "endfiller": endfiller,
                "synthetic": False,
                "spoken_text": spoken_text,
                "dataset": "smart-turn-hinglish-val-v1",
                "source": f"hiacc-{raw_item.get('category', 'adult')}",
                "audio_path": rel_flac_path,
                "duration_sec": round(len(audio) / 16000, 3),
            }

            ANNOTATIONS[fname] = record

            with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
                for r in ANNOTATIONS.values():
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "record": record}).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HiACC Turn Annotation Tool</title>
<style>
  :root {
    --bg: #0b1329;
    --card: #16203c;
    --card-border: #293859;
    --text: #f8fafc;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    background: #070d1e;
    padding: 0.75rem 1.5rem;
    border-bottom: 1px solid var(--card-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  header h1 { font-size: 1.15rem; font-weight: 600; color: var(--accent); }
  .stats-bar { display: flex; gap: 1rem; font-size: 0.85rem; }
  .stat-pill { background: var(--card); padding: 0.3rem 0.7rem; border-radius: 9999px; border: 1px solid var(--card-border); }
  .stat-pill strong { color: var(--accent); }

  .main-layout {
    display: flex;
    flex: 1;
    overflow: hidden;
  }
  .sidebar {
    width: 320px;
    background: #0f172a;
    border-right: 1px solid var(--card-border);
    display: flex;
    flex-direction: column;
  }
  .search-box {
    padding: 0.75rem;
    border-bottom: 1px solid var(--card-border);
  }
  .search-box input {
    width: 100%;
    background: var(--bg);
    border: 1px solid var(--card-border);
    color: var(--text);
    padding: 0.5rem;
    border-radius: 6px;
    font-size: 0.85rem;
  }
  .item-list {
    flex: 1;
    overflow-y: auto;
  }
  .list-item {
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid #1a2638;
    cursor: pointer;
    font-size: 0.82rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    transition: background 0.15s;
  }
  .list-item:hover { background: #1a2942; }
  .list-item.active { background: #1e3a5f; border-left: 3px solid var(--accent); }
  .item-badge {
    font-size: 0.7rem;
    padding: 0.15rem 0.4rem;
    border-radius: 4px;
    font-weight: 600;
  }
  .item-badge.comp { background: #14532d; color: #86efac; }
  .item-badge.incomp { background: #7f1d1d; color: #fca5a5; }
  .item-badge.unlabeled { background: #334155; color: #94a3b8; }

  .content-area {
    flex: 1;
    display: flex;
    flex-direction: column;
    padding: 2rem;
    overflow-y: auto;
    max-width: 900px;
    margin: 0 auto;
    width: 100%;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 1.75rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3);
  }
  .clip-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1rem;
    color: var(--text-muted);
    font-size: 0.85rem;
  }
  .transcript-box {
    font-size: 1.35rem;
    font-weight: 500;
    line-height: 1.6;
    margin-bottom: 1.5rem;
    color: #ffffff;
    background: #0b1329;
    padding: 1.25rem;
    border-radius: 8px;
    border: 1px solid var(--card-border);
    min-height: 80px;
  }
  .audio-player-container {
    margin-bottom: 1.5rem;
    background: #070d1e;
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid var(--card-border);
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  audio { width: 100%; height: 40px; }

  .actions-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-bottom: 1.5rem;
  }
  .btn-choice {
    padding: 1.25rem;
    border-radius: 8px;
    border: 2px solid transparent;
    cursor: pointer;
    font-size: 1.05rem;
    font-weight: 600;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.3rem;
    transition: all 0.15s;
  }
  .btn-complete {
    background: #14532d;
    color: #86efac;
    border-color: #166534;
  }
  .btn-complete:hover, .btn-complete.active {
    background: #16a34a;
    color: #ffffff;
    border-color: #22c55e;
    transform: translateY(-2px);
  }
  .btn-incomplete {
    background: #7f1d1d;
    color: #fca5a5;
    border-color: #991b1b;
  }
  .btn-incomplete:hover, .btn-incomplete.active {
    background: #dc2626;
    color: #ffffff;
    border-color: #ef4444;
    transform: translateY(-2px);
  }
  .btn-subtext {
    font-size: 0.75rem;
    font-weight: normal;
    opacity: 0.85;
  }
  .key-hint {
    display: inline-block;
    background: rgba(0,0,0,0.3);
    padding: 0.1rem 0.4rem;
    border-radius: 4px;
    font-size: 0.75rem;
    margin-left: 0.3rem;
  }

  .options-row {
    display: flex;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
    background: #0b1329;
    padding: 0.75rem 1.25rem;
    border-radius: 8px;
    border: 1px solid var(--card-border);
    font-size: 0.9rem;
  }
  .checkbox-label {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    cursor: pointer;
  }

  .nav-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .btn-nav {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--card-border);
    padding: 0.6rem 1.2rem;
    border-radius: 6px;
    cursor: pointer;
    font-size: 0.9rem;
    font-weight: 500;
  }
  .btn-nav:hover { background: #2d3d54; }
  .shortcuts-footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    margin-top: 1rem;
  }
</style>
</head>
<body>

<header>
  <h1>HiACC Turn Annotation Tool (Validation Split)</h1>
  <div class="stats-bar">
    <div class="stat-pill">Total: <strong id="stat-total">0</strong></div>
    <div class="stat-pill">Labeled: <strong id="stat-labeled" style="color:var(--accent);">0</strong></div>
    <div class="stat-pill">Complete: <strong id="stat-comp" style="color:var(--green);">0</strong></div>
    <div class="stat-pill">Incomplete: <strong id="stat-incomp" style="color:var(--red);">0</strong></div>
  </div>
</header>

<div class="main-layout">
  <div class="sidebar">
    <div class="search-box">
      <input type="text" id="filter-input" placeholder="Search transcript or filename...">
    </div>
    <div class="item-list" id="item-list"></div>
  </div>

  <div class="content-area">
    <div class="card">
      <div class="clip-header">
        <span id="clip-meta">Clip 1 of 518</span>
        <span id="clip-filename" style="font-family:monospace; color:var(--accent);">AD09006.wav</span>
        <span id="clip-duration">0.0s</span>
      </div>

      <div class="transcript-box" id="transcript-display">Loading...</div>

      <div class="audio-player-container">
        <audio id="audio-player" controls preload="auto"></audio>
      </div>

      <div class="actions-grid">
        <button class="btn-choice btn-complete" id="btn-c" onclick="annotate(true)">
          <div>Complete Turn <span class="key-hint">[1] or [C]</span></div>
          <div class="btn-subtext">Finished statement / Full question / Finished turn</div>
        </button>

        <button class="btn-choice btn-incomplete" id="btn-i" onclick="annotate(false)">
          <div>Incomplete / Thinking Pause <span class="key-hint">[2] or [I]</span></div>
          <div class="btn-subtext">Mid-sentence pause / Hesitation / Trailing clause</div>
        </button>
      </div>

      <div class="options-row">
        <label class="checkbox-label">
          <input type="checkbox" id="chk-midfiller">
          <span>Mid-turn filler present <span class="key-hint">[M]</span></span>
        </label>
        <label class="checkbox-label">
          <input type="checkbox" id="chk-endfiller">
          <span>End-turn filler / trailing marker <span class="key-hint">[E]</span></span>
        </label>
      </div>

      <div class="nav-bar">
        <button class="btn-nav" onclick="prevItem()">&#8592; Previous [Left Arrow]</button>
        <span style="color:var(--text-muted); font-size:0.85rem;" id="save-status">Ready</span>
        <button class="btn-nav" onclick="nextItem()">Next [Right Arrow] &#8594;</button>
      </div>
    </div>

    <div class="shortcuts-footer">
      Keyboard Shortcuts: <strong>[1/C]</strong> Complete &middot; <strong>[2/I]</strong> Incomplete &middot; <strong>[Space]</strong> Replay Audio &middot; <strong>[Left/Right]</strong> Navigate
    </div>
  </div>
</div>

<script>
let items = [];
let currentIndex = 0;
const audioPlayer = document.getElementById("audio-player");

async function loadItems() {
  const res = await fetch("/api/items");
  items = await res.json();
  renderSidebar();
  updateStats();
  const firstUnlabeled = items.findIndex(i => !i.annotated);
  const startIdx = firstUnlabeled !== -1 ? firstUnlabeled : 0;
  showItem(startIdx);
}

function updateStats() {
  const total = items.length;
  const labeled = items.filter(i => i.annotated).length;
  const comp = items.filter(i => i.annotated && i.endpoint_bool === true).length;
  const incomp = items.filter(i => i.annotated && i.endpoint_bool === false).length;

  document.getElementById("stat-total").innerText = total;
  document.getElementById("stat-labeled").innerText = `${labeled} (${Math.round(labeled/total*100)}%)`;
  document.getElementById("stat-comp").innerText = comp;
  document.getElementById("stat-incomp").innerText = incomp;
}

function renderSidebar() {
  const query = document.getElementById("filter-input").value.toLowerCase();
  const listEl = document.getElementById("item-list");
  listEl.innerHTML = "";

  items.forEach((it, idx) => {
    if (query && !it.spoken_text.toLowerCase().includes(query) && !it.filename.toLowerCase().includes(query)) {
      return;
    }
    const div = document.createElement("div");
    div.className = `list-item ${idx === currentIndex ? 'active' : ''}`;
    div.onclick = () => showItem(idx);

    let badge = '<span class="item-badge unlabeled">Unlabeled</span>';
    if (it.annotated) {
      badge = it.endpoint_bool ? '<span class="item-badge comp">Complete</span>' : '<span class="item-badge incomp">Incomplete</span>';
    }

    div.innerHTML = `
      <div style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-right:0.5rem;">
        <span style="font-weight:600; color:#94a3b8;">#${idx+1}</span> ${it.spoken_text}
      </div>
      <div>${badge}</div>
    `;
    listEl.appendChild(div);
  });
}

document.getElementById("filter-input").addEventListener("input", renderSidebar);

function showItem(idx) {
  if (idx < 0 || idx >= items.length) return;
  currentIndex = idx;
  const it = items[idx];

  document.getElementById("clip-meta").innerText = `Clip ${idx + 1} of ${items.length} (${it.category})`;
  document.getElementById("clip-filename").innerText = it.filename;
  document.getElementById("clip-duration").innerText = `${it.duration_sec}s`;
  document.getElementById("transcript-display").innerText = it.spoken_text;

  document.getElementById("chk-midfiller").checked = it.midfiller || false;
  document.getElementById("chk-endfiller").checked = it.endfiller || false;

  document.getElementById("btn-c").classList.toggle("active", it.annotated && it.endpoint_bool === true);
  document.getElementById("btn-i").classList.toggle("active", it.annotated && it.endpoint_bool === false);

  audioPlayer.src = `/api/audio/${it.filename}`;
  audioPlayer.load();
  audioPlayer.play().catch(() => {});

  renderSidebar();
}

async function annotate(endpoint_bool) {
  const it = items[currentIndex];
  const midfiller = document.getElementById("chk-midfiller").checked;
  const endfiller = document.getElementById("chk-endfiller").checked;

  document.getElementById("save-status").innerText = "Saving...";

  const payload = {
    index: currentIndex,
    endpoint_bool: endpoint_bool,
    midfiller: midfiller,
    endfiller: endfiller,
    spoken_text: it.spoken_text,
  };

  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  if (res.ok) {
    it.annotated = true;
    it.endpoint_bool = endpoint_bool;
    it.midfiller = midfiller;
    it.endfiller = endfiller;
    document.getElementById("save-status").innerText = "Saved ✓";
    updateStats();
    renderSidebar();

    setTimeout(() => {
      if (currentIndex < items.length - 1) {
        showItem(currentIndex + 1);
      }
    }, 250);
  }
}

function nextItem() {
  if (currentIndex < items.length - 1) showItem(currentIndex + 1);
}

function prevItem() {
  if (currentIndex > 0) showItem(currentIndex - 1);
}

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

  if (e.key === "1" || e.key.toLowerCase() === "c") {
    annotate(true);
  } else if (e.key === "2" || e.key.toLowerCase() === "i") {
    annotate(false);
  } else if (e.key.toLowerCase() === "m") {
    const chk = document.getElementById("chk-midfiller");
    chk.checked = !chk.checked;
  } else if (e.key.toLowerCase() === "e") {
    const chk = document.getElementById("chk-endfiller");
    chk.checked = !chk.checked;
  } else if (e.key === " ") {
    e.preventDefault();
    if (audioPlayer.paused) audioPlayer.play();
    else { audioPlayer.currentTime = 0; audioPlayer.play(); }
  } else if (e.key === "ArrowRight") {
    nextItem();
  } else if (e.key === "ArrowLeft") {
    prevItem();
  }
});

loadItems();
</script>
</body>
</html>
"""


def main():
    port = 8000
    server_address = ("", port)
    httpd = HTTPServer(server_address, AnnotationHandler)
    print("=" * 60)
    print(f" HiACC Turn Annotation Tool running at:")
    print(f"   --> http://localhost:{port}")
    print("=" * 60)
    print(" Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
