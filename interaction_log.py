"""Interaction log: one JSON line per request, in logs/interactions-YYYY-MM-DD.jsonl.

Fields (Section 4 of the report): time, conversation_id, screen, office, message, action, kb,
model, latency_ms. Emails, phone numbers, IP addresses and passwords are redacted before
anything is written. Files older than 90 days are deleted when the server starts.
"""
import json
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
RETENTION_DAYS = 90
_lock = threading.Lock()

_REDACT = [
    (re.compile(r"\b(password|passcode|passwd|pwd|pin)(\s+is|\s*[:=])\s*\S+", re.I), r"\1\2 [REDACTED]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[IP]"),
    (re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[PHONE]"),
]


def redact(text):
    text = text or ""
    for pat, rep in _REDACT:
        text = pat.sub(rep, text)
    return text[:500]


def purge_old():
    if not LOG_DIR.is_dir():
        return
    cutoff = (datetime.now() - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%d")
    for f in LOG_DIR.glob("interactions-*.jsonl"):
        if f.stem.replace("interactions-", "") < cutoff:
            f.unlink(missing_ok=True)


def log(screen, action, message="", office=None, kb=None, model=None, started=None, conversation_id=None, **extra):
    """Write one record. `started` is time.perf_counter() at the start of the request."""
    rec = {"time": datetime.now().isoformat(timespec="seconds"),
           "conversation_id": conversation_id or uuid.uuid4().hex[:12],
           "screen": screen, "office": office, "message": redact(message), "action": action,
           "kb": kb or [], "model": model,
           "latency_ms": round((time.perf_counter() - started) * 1000) if started else None}
    rec.update(extra)
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with _lock, open(LOG_DIR / f"interactions-{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as e:                       # logging must never break the assistant
        print(f"[log] could not write interaction log: {e}")
