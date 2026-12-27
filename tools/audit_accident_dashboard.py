#!/usr/bin/env python3
"""Phase 0.5a: Blind 120-Window ACCIDENT Label-Quality Audit Dashboard.

Displays 5 exact-boundary frames (0%, 25%, 50%, 75%, 100%) + instant native
H.264 full-clip playback ([V]) for the 120 stratified ACCIDENT windows
(60 impact / 60 pre-impact) strictly blind to window_type, label, source_video,
and collision_type.

Usage:
    python tools/audit_accident_dashboard.py --port 8765
    python tools/audit_accident_dashboard.py --self-test
    python tools/audit_accident_dashboard.py --summarize
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import http.server
import json
import os
import pathlib
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "data_v2" / "accident_clips"
MAPPING_CSV = ROOT / "artifacts_v2" / "accident_audit_mapping.csv"
LABELS_CSV = ROOT / "artifacts_v2" / "accident_audit_labels.csv"
SUMMARY_JSON = ROOT / "artifacts_v2" / "accident_audit_summary.json"
FRAMES_CACHE = ROOT / "artifacts_v2" / "dashboard_cache" / "accident_audit_frames"

VALID_DECISIONS = {"accident", "normal", "discard"}
LABELS_COLS = ["opaque_id", "decision", "note", "updated_utc"]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_mapping() -> list[dict[str, str]]:
    with MAPPING_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class AuditStore:
    def __init__(self, rows: list[dict[str, str]], labels_path: pathlib.Path) -> None:
        self.rows = rows
        self.by_id = {r["opaque_id"]: r for r in rows}
        self.ordered_ids = [r["opaque_id"] for r in rows]
        self.index_of = {oid: i for i, oid in enumerate(self.ordered_ids)}
        self.labels_path = labels_path
        self.lock = threading.RLock()
        self._flocks: dict[str, threading.Lock] = {}
        self.labels: dict[str, dict[str, str]] = {}
        self.undo_stack: list[dict[str, Any]] = []
        FRAMES_CACHE.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self.labels_path.exists():
            return
        with self.labels_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                oid = r.get("opaque_id", "").strip()
                dec = r.get("decision", "").strip().lower()
                if oid in self.by_id and dec in VALID_DECISIONS:
                    self.labels[oid] = {c: str(r.get(c, "")) for c in LABELS_COLS}

    def _persist_locked(self) -> None:
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.labels_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABELS_COLS)
            w.writeheader()
            for oid in self.ordered_ids:
                if oid in self.labels:
                    w.writerow(self.labels[oid])
        os.replace(tmp, self.labels_path)

    def counts(self) -> dict[str, int]:
        with self.lock:
            c = collections.Counter(v["decision"] for v in self.labels.values())
            tot = len(self.ordered_ids)
            rev = len(self.labels)
            return {
                "total": tot, "reviewed": rev, "remaining": tot - rev,
                "accident": c["accident"], "normal": c["normal"], "discard": c["discard"],
                "undo_depth": len(self.undo_stack),
            }

    def first_unreviewed(self) -> str:
        with self.lock:
            for oid in self.ordered_ids:
                if oid not in self.labels:
                    return oid
            return self.ordered_ids[0]

    def get_state(self) -> dict[str, Any]:
        return {"total": len(self.ordered_ids), "counts": self.counts(), "first_unreviewed_id": self.first_unreviewed()}

    def get_list(self, flt: str) -> list[str]:
        flt = (flt or "all").lower()
        with self.lock:
            if flt == "unreviewed":
                return [oid for oid in self.ordered_ids if oid not in self.labels]
            if flt in VALID_DECISIONS:
                return [oid for oid in self.ordered_ids if oid in self.labels and self.labels[oid]["decision"] == flt]
            return list(self.ordered_ids)

    def get_clip(self, oid: str) -> dict[str, Any] | None:
        if oid not in self.by_id:
            return None
        with self.lock:
            e = self.labels.get(oid)
            dec = e["decision"] if e else ""
            note = e["note"] if e else ""
        tags = ["0.00s [START]", "1.00s [25%]", "2.00s [50%]", "3.00s [75%]", "3.9s [FINAL]"]
        # STRICT BLINDNESS: zero leakage of window_type, label, source_video, collision_type
        return {
            "opaque_id": oid,
            "index": self.index_of[oid] + 1,
            "total": len(self.ordered_ids),
            "decision": dec,
            "note": note,
            "frames": [{"slot": k, "label": f"Frame {k+1} · {tags[k]}", "url": f"/frames/{oid}/{k}.jpg", "is_boundary": k in (0, 4)} for k in range(5)],
            "video_url": f"/video/{oid}",
            "counts": self.counts(),
        }

    def save(self, oid: str, dec: str, note: str = "") -> dict[str, Any]:
        if oid not in self.by_id:
            raise KeyError(oid)
        dec = dec.strip().lower()
        if dec not in VALID_DECISIONS:
            raise ValueError(dec)
        with self.lock:
            prev = dict(self.labels[oid]) if oid in self.labels else None
            self.undo_stack.append({"opaque_id": oid, "previous": prev})
            self.labels[oid] = {"opaque_id": oid, "decision": dec, "note": note.strip()[:500], "updated_utc": utc_now()}
            self._persist_locked()
        return {"ok": True, "opaque_id": oid, "decision": dec, "counts": self.counts()}

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if not self.undo_stack:
                return {"ok": False, "counts": self.counts()}
            act = self.undo_stack.pop()
            oid = act["opaque_id"]
            if act["previous"] is None:
                self.labels.pop(oid, None)
            else:
                self.labels[oid] = act["previous"]
            self._persist_locked()
            return {"ok": True, "opaque_id": oid, "counts": self.counts()}

    def ensure_frames(self, oid: str) -> pathlib.Path:
        out_dir = FRAMES_CACHE / oid
        if all((out_dir / f"{k}.jpg").exists() and (out_dir / f"{k}.jpg").stat().st_size > 0 for k in range(5)):
            return out_dir
        with self.lock:
            lk = self._flocks.setdefault(oid, threading.Lock())
        with lk:
            if all((out_dir / f"{k}.jpg").exists() and (out_dir / f"{k}.jpg").stat().st_size > 0 for k in range(5)):
                return out_dir
            src = CLIPS_DIR / self.by_id[oid]["rel_path"]
            out_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"acc_aud_{oid}_") as td:
                pat = str(pathlib.Path(td) / "f_%05d.jpg")
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "scale='min(640,iw)':-2", "-q:v", "4", pat],
                    capture_output=True, timeout=45,
                )
                all_f = sorted(pathlib.Path(td).glob("f_*.jpg"))
                if not all_f:
                    raise RuntimeError(f"No frames decoded for {oid}")
                m = len(all_f)
                picks = [0, round(0.25 * (m - 1)), round(0.50 * (m - 1)), round(0.75 * (m - 1)), m - 1]
                for k, pi in enumerate(picks):
                    shutil.copyfile(all_f[pi], out_dir / f"{k}.jpg")
        return out_dir


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ACCIDENT 120-Window Blind Audit</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --panel-2:#1f2630; --border:#30363d; --text:#e6edf3; --muted:#8b949e;
    --acc:#f85149; --acc-bg:rgba(248,81,73,.16); --norm:#3fb950; --norm-bg:rgba(63,185,80,.16);
    --disc:#d29922; --disc-bg:rgba(210,153,34,.16); --blue:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .topbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:center; gap:10px; }
  .brand h1 { font-size:16px; margin:0; }
  .pill { font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; background:rgba(88,166,255,.15); color:var(--blue); border:1px solid rgba(88,166,255,.35); text-transform:uppercase; }
  .stats { display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }
  .stats b { color:var(--text); }
  .progress { height:4px; background:#21262d; }
  .bar { height:100%; background:linear-gradient(90deg,var(--blue),var(--norm)); width:0%; transition:width .2s; }
  .wrap { max-width:1560px; margin:0 auto; padding:16px 20px 28px; }
  .row { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }
  .cid { font-size:22px; font-weight:700; font-family:ui-monospace,Menlo,monospace; }
  .badge { font-size:12px; font-weight:700; padding:4px 10px; border-radius:6px; text-transform:uppercase; border:1px solid var(--border); color:var(--muted); }
  .badge.accident { color:var(--acc); background:var(--acc-bg); border-color:var(--acc); }
  .badge.normal { color:var(--norm); background:var(--norm-bg); border-color:var(--norm); }
  .badge.discard { color:var(--disc); background:var(--disc-bg); border-color:var(--disc); }
  .grid { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:10px; margin-bottom:14px; }
  @media (max-width:1100px) { .grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  .card.boundary { border:2px solid var(--blue); }
  .lbl { font-size:11px; font-weight:600; padding:6px 8px; text-align:center; background:var(--panel-2); color:var(--muted); border-bottom:1px solid var(--border); }
  .card.boundary .lbl { color:var(--blue); background:rgba(88,166,255,.12); }
  .iw { aspect-ratio:4/3; background:#05070a; display:flex; align-items:center; justify-content:center; cursor:zoom-in; }
  .iw img { width:100%; height:100%; object-fit:contain; }
  .vpanel { display:none; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:14px; text-align:center; }
  .vpanel.open { display:block; }
  .vpanel video { max-width:100%; max-height:440px; width:720px; background:#000; border-radius:6px; }
  .acts { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
  .btns { display:flex; flex-wrap:wrap; gap:10px; }
  button, select, input { font-family:inherit; font-size:13px; color:var(--text); background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:7px 11px; }
  button { cursor:pointer; font-weight:600; }
  button:hover { background:var(--panel-2); }
  .kbd { font-family:ui-monospace,Menlo,monospace; font-size:12px; padding:2px 6px; border-radius:4px; background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); margin-right:6px; }
  .ba { background:var(--acc-bg); border-color:var(--acc); color:#ffb3ae; padding:11px 18px; }
  .bn { background:var(--norm-bg); border-color:var(--norm); color:#b4f1be; padding:11px 18px; }
  .bx { background:var(--disc-bg); border-color:var(--disc); color:#f6dc8d; padding:11px 18px; }
  .bv { background:rgba(88,166,255,.14); border-color:var(--blue); color:#b5d8ff; padding:11px 18px; }
  .toast { position:fixed; bottom:20px; right:20px; background:#21262d; border:1px solid var(--border); border-radius:8px; padding:10px 14px; font-size:13px; opacity:0; pointer-events:none; transition:opacity .16s; }
  .toast.show { opacity:1; }
  .modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,.88); z-index:99; align-items:center; justify-content:center; flex-direction:column; cursor:zoom-out; }
  .modal.open { display:flex; }
  .modal img { max-width:96vw; max-height:86vh; border:1px solid var(--border); border-radius:6px; }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand"><h1>ACCIDENT 120-Window Label Audit</h1><span class="pill">Blind · Zero Metadata</span></div>
  <div class="stats">
    <span>Reviewed: <b id="s-rev">0</b> / <b id="s-tot">0</b></span>
    <span>Accident: <b id="s-a" style="color:#ff8e88">0</b></span>
    <span>Normal: <b id="s-n" style="color:#6ee787">0</b></span>
    <span>Ambiguous: <b id="s-x" style="color:#f6dc8d">0</b></span>
  </div>
</div>
<div class="progress"><div class="bar" id="bar"></div></div>
<div class="wrap">
  <div class="row">
    <div style="display:flex;align-items:center;gap:12px;">
      <span class="cid" id="cid">loading...</span>
      <span id="cpos" style="font-size:13px;color:var(--muted);"></span>
      <span class="badge" id="badge">Unreviewed</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <select id="flt"><option value="all">All (120)</option><option value="unreviewed">Unreviewed</option><option value="accident">Accident</option><option value="normal">Normal</option><option value="discard">Ambiguous</option></select>
      <button id="prev">← Prev</button><button id="next">Next →</button><button id="undo">↩ Undo</button>
    </div>
  </div>
  <div class="grid" id="grid"></div>
  <div class="vpanel" id="vp"><video id="vid" controls loop playsinline></video></div>
  <div class="acts">
    <div class="btns">
      <button class="ba" id="ba"><span class="kbd">A</span>Accident (Impact visible)</button>
      <button class="bn" id="bn"><span class="kbd">N</span>Normal (Clean pre-impact)</button>
      <button class="bx" id="bx"><span class="kbd">X</span>Ambiguous / Corrupted</button>
      <button class="bv" id="bv"><span class="kbd">V</span>Play Full 4s Clip</button>
    </div>
    <input type="text" id="note" style="flex:1 1 240px;max-width:380px;" placeholder="Optional note..." />
  </div>
  <div style="margin-top:8px;font-size:12px;color:var(--muted);display:flex;justify-content:space-between;">
    <span>Hotkeys: <b>A</b> Accident · <b>N</b> Normal · <b>X</b> Ambiguous · <b>V</b> Video · <b>Z</b> Undo · <b>←/→</b> Nav</span>
    <span>Auto-saves to <code>artifacts_v2/accident_audit_labels.csv</code></span>
  </div>
</div>
<div class="modal" id="modal"><img id="mimg" src="" /></div>
<div class="toast" id="toast"></div>
<script>
const S = { ids:[], pos:0, cur:null, vopen:false };
function toast(m){ const e=document.getElementById('toast'); e.textContent=m; e.classList.add('show'); clearTimeout(toast._t); toast._t=setTimeout(()=>e.classList.remove('show'),1600); }
function ucnt(c){
  document.getElementById('s-rev').textContent=c.reviewed; document.getElementById('s-tot').textContent=c.total;
  document.getElementById('s-a').textContent=c.accident; document.getElementById('s-n').textContent=c.normal; document.getElementById('s-x').textContent=c.discard;
  document.getElementById('bar').style.width=(c.total?100*c.reviewed/c.total:0).toFixed(1)+'%';
}
async function rlist(flt, keep=null){
  S.ids = (await (await fetch('/api/list?filter='+encodeURIComponent(flt))).json()).ids;
  if (!S.ids.length) { document.getElementById('cid').textContent='All matching clips reviewed'; document.getElementById('grid').innerHTML=''; return false; }
  S.pos = keep ? Math.max(0, S.ids.indexOf(keep)) : Math.min(S.pos, S.ids.length-1);
  return true;
}
function closeV(){ const v=document.getElementById('vid'); v.pause(); v.removeAttribute('src'); v.load(); document.getElementById('vp').classList.remove('open'); S.vopen=false; }
function toggleV(){ if(!S.cur) return; if(S.vopen) closeV(); else { document.getElementById('vp').classList.add('open'); S.vopen=true; const v=document.getElementById('vid'); v.src=S.cur.video_url; v.load(); v.play().catch(()=>{}); } }
async function load(oid){
  closeV();
  const c = await (await fetch('/api/clip/'+encodeURIComponent(oid))).json();
  S.cur=c; document.getElementById('cid').textContent=c.opaque_id;
  document.getElementById('cpos').textContent=`(${c.index} / ${c.total})`;
  const b=document.getElementById('badge'); b.className='badge '+(c.decision||''); b.textContent=c.decision?c.decision.toUpperCase():'Unreviewed';
  document.getElementById('note').value=c.note||''; ucnt(c.counts);
  const g=document.getElementById('grid'); g.innerHTML='';
  for(const f of c.frames){
    const d=document.createElement('div'); d.className='card'+(f.is_boundary?' boundary':'');
    d.innerHTML=`<div class="lbl">${f.label}</div><div class="iw"><img src="${f.url}" /></div>`;
    d.querySelector('.iw').addEventListener('click',()=>{ document.getElementById('mimg').src=f.url; document.getElementById('modal').classList.add('open'); });
    g.appendChild(d);
  }
}
async function dec(d){
  if(!S.cur) return;
  const r=await (await fetch('/api/decision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({opaque_id:S.cur.opaque_id,decision:d,note:document.getElementById('note').value})})).json();
  if(!r.ok) return; ucnt(r.counts); toast(`${S.cur.opaque_id} → ${d.toUpperCase()}`);
  if(document.getElementById('flt').value==='unreviewed'){ if(await rlist('unreviewed')) await load(S.ids[S.pos]); else closeV(); }
  else if(S.pos+1<S.ids.length){ S.pos++; await load(S.ids[S.pos]); } else await load(S.cur.opaque_id);
}
async function undo(){
  const r=await (await fetch('/api/undo',{method:'POST'})).json(); if(!r.ok) return;
  await rlist(document.getElementById('flt').value, r.opaque_id); await load(r.opaque_id); toast(`Undid ${r.opaque_id}`);
}
document.getElementById('ba').onclick=()=>dec('accident');
document.getElementById('bn').onclick=()=>dec('normal');
document.getElementById('bx').onclick=()=>dec('discard');
document.getElementById('bv').onclick=toggleV;
document.getElementById('undo').onclick=undo;
document.getElementById('prev').onclick=()=>{ if(S.pos>0){S.pos--;load(S.ids[S.pos]);} };
document.getElementById('next').onclick=()=>{ if(S.pos+1<S.ids.length){S.pos++;load(S.ids[S.pos]);} };
document.getElementById('flt').onchange=async e=>{ if(await rlist(e.target.value)) await load(S.ids[0]); };
document.getElementById('modal').onclick=()=>document.getElementById('modal').classList.remove('open');
document.addEventListener('keydown',e=>{
  if(['input','textarea','select'].includes((e.target.tagName||'').toLowerCase())) return;
  const k=e.key.toLowerCase();
  if(k==='a'){e.preventDefault();dec('accident');}
  else if(k==='n'){e.preventDefault();dec('normal');}
  else if(k==='x'){e.preventDefault();dec('discard');}
  else if(k==='v'){e.preventDefault();toggleV();}
  else if(k==='z'){e.preventDefault();undo();}
  else if(e.key==='ArrowLeft' && S.pos>0){e.preventDefault();S.pos--;load(S.ids[S.pos]);}
  else if(e.key==='ArrowRight' && S.pos+1<S.ids.length){e.preventDefault();S.pos++;load(S.ids[S.pos]);}
});
(async()=>{ const st=await (await fetch('/api/state')).json(); ucnt(st.counts); await rlist('all', st.first_unreviewed_id); if(S.ids.length) await load(S.ids[S.pos]); })();
</script>
</body>
</html>
"""


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(store: AuditStore):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _file(self, path: pathlib.Path, ctype: str) -> None:
            size = path.stat().st_size
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
                if m:
                    s_s, e_s = m.group(1), m.group(2)
                    start = int(s_s) if s_s else max(0, size - int(e_s or "0"))
                    end = min(int(e_s) if (s_s and e_s) else size - 1, size - 1)
                    cl = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(cl))
                    self.end_headers()
                    with path.open("rb") as f:
                        f.seek(start)
                        rem = cl
                        while rem > 0:
                            b = f.read(min(65536, rem))
                            if not b:
                                break
                            self.wfile.write(b); rem -= len(b)
                    return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with path.open("rb") as f:
                while True:
                    b = f.read(65536)
                    if not b:
                        break
                    self.wfile.write(b)

        def do_GET(self) -> None:
            p = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(p.query)
            if p.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw); return
            if p.path == "/api/state":
                self._json(200, store.get_state()); return
            if p.path == "/api/list":
                self._json(200, {"ids": store.get_list((qs.get("filter") or ["all"])[0])}); return
            m = re.fullmatch(r"/api/clip/(acc_\d{4})", p.path)
            if m:
                c = store.get_clip(m.group(1))
                self._json(200 if c else 404, c or {"error": "not_found"}); return
            m = re.fullmatch(r"/frames/(acc_\d{4})/([0-4])\.jpg", p.path)
            if m:
                od = store.ensure_frames(m.group(1))
                self._file(od / f"{m.group(2)}.jpg", "image/jpeg"); return
            m = re.fullmatch(r"/video/(acc_\d{4})", p.path)
            if m and m.group(1) in store.by_id:
                self._file(CLIPS_DIR / store.by_id[m.group(1)]["rel_path"], "video/mp4"); return
            self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            p = urllib.parse.urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if p == "/api/decision":
                self._json(200, store.save(str(body["opaque_id"]), str(body["decision"]), str(body.get("note", "")))); return
            if p == "/api/undo":
                self._json(200, store.undo()); return
            self._json(404, {"ok": False})

    return Handler


def summarize() -> int:
    with MAPPING_CSV.open("r", encoding="utf-8", newline="") as f:
        mapping = {r["opaque_id"]: r for r in csv.DictReader(f)}
    with LABELS_CSV.open("r", encoding="utf-8", newline="") as f:
        audit = {r["opaque_id"]: r for r in csv.DictReader(f)}

    stats = {"impact": collections.Counter(), "pre_impact": collections.Counter()}
    by_type = collections.defaultdict(collections.Counter)
    for oid, a in audit.items():
        m = mapping[oid]
        wt = m["window_type"]
        exp = m["label"]
        dec = a["decision"].strip().lower()
        if dec == "discard":
            stats[wt]["ambiguous"] += 1
            by_type[m["collision_type"]]["ambiguous"] += 1
        elif dec == exp:
            stats[wt]["correct"] += 1
            by_type[m["collision_type"]]["correct"] += 1
        else:
            stats[wt]["mismatch"] += 1
            by_type[m["collision_type"]]["mismatch"] += 1

    tot_ok = stats["impact"]["correct"] + stats["pre_impact"]["correct"]
    tot_err = stats["impact"]["mismatch"] + stats["pre_impact"]["mismatch"]
    tot_amb = stats["impact"]["ambiguous"] + stats["pre_impact"]["ambiguous"]
    tot_eval = tot_ok + tot_err

    def pct(ok, den): return round(100.0 * ok / den, 2) if den else 0.0
    out = {
        "total_sampled": len(mapping),
        "total_reviewed": len(audit),
        "overall_correct": tot_ok,
        "overall_mismatch": tot_err,
        "overall_ambiguous": tot_amb,
        "overall_accuracy_excl_ambiguous_pct": pct(tot_ok, tot_eval),
        "overall_accuracy_incl_ambiguous_pct": pct(tot_ok, tot_ok + tot_err + tot_amb),
        "impact": dict(stats["impact"]),
        "impact_accuracy_excl_ambiguous_pct": pct(stats["impact"]["correct"], stats["impact"]["correct"] + stats["impact"]["mismatch"]),
        "pre_impact": dict(stats["pre_impact"]),
        "pre_impact_accuracy_excl_ambiguous_pct": pct(stats["pre_impact"]["correct"], stats["pre_impact"]["correct"] + stats["pre_impact"]["mismatch"]),
        "by_collision_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "generated_utc": utc_now(),
    }
    SUMMARY_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


def self_test() -> int:
    rows = load_mapping()
    assert len(rows) == 120, f"Expected 120 audit rows, got {len(rows)}"
    r0 = rows[0]
    oid = r0["opaque_id"]
    with tempfile.TemporaryDirectory(prefix="acc_aud_test_") as td:
        store = AuditStore(rows, pathlib.Path(td) / "labels.csv")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        try:
            raw_s = urllib.request.urlopen(base + "/api/state").read().decode("utf-8")
            raw_c = urllib.request.urlopen(base + f"/api/clip/{oid}").read().decode("utf-8")
            for tok in ("window_type", "collision_type", "source_video", "pre_impact", r0["window_id"], r0["collision_type"]):
                assert tok not in raw_s and tok not in raw_c, f"LEAK: {tok}"
            for k in range(5):
                d = urllib.request.urlopen(base + f"/frames/{oid}/{k}.jpg").read()
                assert len(d) > 500 and d[:2] == b"\xff\xd8"
            req = urllib.request.Request(base + f"/video/{oid}", headers={"Range": "bytes=0-1023"})
            resp = urllib.request.urlopen(req)
            assert resp.status == 206 and len(resp.read()) == 1024
            s_req = urllib.request.Request(
                base + "/api/decision",
                data=json.dumps({"opaque_id": oid, "decision": "accident"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            assert json.loads(urllib.request.urlopen(s_req).read().decode("utf-8"))["counts"]["accident"] == 1
            assert json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/undo", data=b"{}", method="POST")).read().decode("utf-8"))["counts"]["reviewed"] == 0
        finally:
            srv.shutdown(); srv.server_close()
    print("SELF-TEST PASSED! (120 blind windows, zero leaks, 5 JPEGs, HTTP 206 video, save & undo)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.summarize:
        return summarize()
    rows = load_mapping()
    store = AuditStore(rows, LABELS_CSV)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"ACCIDENT 120-Window Audit running at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown(); srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
