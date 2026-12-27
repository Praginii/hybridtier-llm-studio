"""Local workspace APIs. All persistent user data stays in data/."""
import hmac
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

import psutil
import requests
from flask import Blueprint, jsonify, request

from engine_bootstrap import APP_DIR, control_download

api = Blueprint("studio", __name__)
DATA = Path(APP_DIR) / "data"
VERSION = "2.0.0"
REPO = "Praginii/hybridtier-llm-studio"
_sample_lock = threading.Lock()
_last_disk = None


@api.before_app_request
def local_only():
    host = request.host.lower()
    if not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?", host):
        return jsonify(error="Invalid local host"), 403
    origin = request.headers.get("Origin")
    if (origin and origin.lower() != request.host_url.rstrip("/").lower()) or \
            request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify(error="Cross-origin request blocked"), 403
    if request.path.startswith("/v1/"):
        key = os.environ.get("HYBRIDTIER_API_KEY")
        if key and not hmac.compare_digest(request.headers.get("Authorization", "").encode(),
                                           ("Bearer " + key).encode()):
            return jsonify(error={"message": "Invalid API key"}), 401
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.get_data(cache=True):
        if not request.is_json or not isinstance(request.get_json(silent=True), dict):
            return jsonify(ok=False, error="Expected a JSON object"), 400


@api.after_app_request
def restrict_browser(response):
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    )
    if request.path.startswith(("/api/", "/v1/")):
        response.headers["Cache-Control"] = "no-store"
    return response


def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA / "chats.sqlite3", timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS chats(
            id TEXT PRIMARY KEY, title TEXT NOT NULL, updated INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS turns(
            id INTEGER PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            prompt TEXT NOT NULL, answer TEXT NOT NULL, model TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS by_chat ON turns(chat, id);
    """)
    return db


@api.get("/api/chats")
def chats():
    q = request.args.get("q", "").strip()[:256]
    with closing(connect()) as db:
        rows = db.execute("""
            SELECT * FROM chats c WHERE instr(lower(title), lower(?))
            OR EXISTS(SELECT 1 FROM turns WHERE chat=c.id AND
                (instr(lower(prompt),lower(?)) OR instr(lower(answer),lower(?))))
            ORDER BY updated DESC
        """, (q, q, q))
        return jsonify(chats=[dict(r) for r in rows])


@api.post("/api/chats")
def save_turn():
    body = request.json
    prompt, answer, model = [body.get(k, "") for k in ("prompt", "answer", "model")]
    if not all(isinstance(x, str) and x.strip() for x in (prompt, answer, model)):
        return jsonify(error="Incomplete chat turn"), 400
    chat = body.get("id")
    if chat is not None and not isinstance(chat, str):
        return jsonify(error="Invalid conversation"), 400
    now = time.time_ns() // 1_000_000
    with closing(connect()) as db, db:
        if chat is None:
            chat = uuid.uuid4().hex
            db.execute("INSERT INTO chats VALUES(?,?,?)", (chat, " ".join(prompt.split())[:72], now))
        elif not db.execute("UPDATE chats SET updated=? WHERE id=?", (now, chat)).rowcount:
            return jsonify(error="Conversation no longer exists"), 404
        db.execute("INSERT INTO turns(chat,prompt,answer,model) VALUES(?,?,?,?)",
                   (chat, prompt, answer, model))
    return jsonify(id=chat)


@api.route("/api/chats/<chat>", methods=["GET", "PATCH", "DELETE"])
def chat_detail(chat):
    with closing(connect()) as db, db:
        row = db.execute("SELECT * FROM chats WHERE id=?", (chat,)).fetchone()
        if not row:
            return jsonify(error="Conversation not found"), 404
        if request.method == "DELETE":
            db.execute("DELETE FROM chats WHERE id=?", (chat,))
            return jsonify(ok=True)
        if request.method == "PATCH":
            title = request.json.get("title")
            if not isinstance(title, str) or not 0 < len(title.strip()) <= 120:
                return jsonify(error="Enter a title of 1 to 120 characters"), 400
            db.execute("UPDATE chats SET title=? WHERE id=?", (title.strip(), chat))
            return jsonify(ok=True)
        turns = db.execute("SELECT prompt,answer,model FROM turns WHERE chat=? ORDER BY id", (chat,))
        return jsonify(**dict(row), turns=[dict(t) for t in turns])


@api.post("/api/downloads/<action>")
def downloads(action):
    return jsonify(control_download(request.json.get("id"), action))


def gpu_sample():
    tool = shutil.which("nvidia-smi")
    if tool:
        try:
            line = subprocess.check_output(
                [tool, "--query-gpu=utilization.gpu,memory.free,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=2, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).splitlines()[0]
            used, free, total = map(int, line.split(","))
            return {"gpu": used, "free_mib": free, "total_mib": total}
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return {"gpu": None, "free_mib": None, "total_mib": None}


@api.get("/api/metrics")
def metrics():
    global _last_disk
    with _sample_lock:
        now = time.monotonic()
        io = psutil.disk_io_counters()
        speed = None
        if io:
            if _last_disk:
                at, count = _last_disk
                speed = max(0, round((io.read_bytes-count) / max(.01, now-at) / 2**20, 1))
            _last_disk = now, io.read_bytes
    ram = psutil.virtual_memory()
    return jsonify(cpu=psutil.cpu_percent(interval=.12), ram=ram.percent,
                   available=round(ram.available / 2**30, 1), disk=speed, **gpu_sample())


@api.get("/api/updates")
def updates():
    try:
        r = requests.get(f"https://api.github.com/repos/{REPO}/releases/latest", timeout=6)
        if r.status_code == 404:
            return jsonify(version=VERSION, latest=None, available=False)
        r.raise_for_status()
        tag = r.json()["tag_name"]
        if not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
            raise ValueError
        latest = tag.lstrip("v")
        newer = tuple(map(int, latest.split("."))) > tuple(map(int, VERSION.split(".")))
        return jsonify(version=VERSION, latest=latest, available=newer,
                       url=f"https://github.com/{REPO}/releases/tag/{tag}")
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return jsonify(error="Cannot check releases. Try again when online."), 503
