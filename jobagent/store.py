"""Saved results for the app, so repeated demo questions replay from disk instead of spending Groq quota.

Works like the notebook's eval_runs.jsonl: one JSON line per finished run, appended as it finishes. A saved run is reused only
when the question, the data file and the code (core.py + agent.py) are exactly the same as when it was saved.
"""
import datetime
import functools
import hashlib
import json
import os
from pathlib import Path

from . import core

HERE = Path(__file__).resolve().parent


def folder():
    return Path(os.environ.get("JOBAGENT_SAVED", HERE.parent / "saved_runs"))


def file():
    return folder() / "app_runs.jsonl"


@functools.lru_cache(maxsize=1)
def data_fingerprint():
    return hashlib.sha256(Path(core.DATA_PATH).read_bytes()).hexdigest()[:12]


def code_version():
    """Short fingerprint of the code that decides answers. Any edit to core.py or agent.py gives saved results a new version."""
    h = hashlib.sha256()
    for name in ("core.py", "agent.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:8]


def make_key(question, extra=None):
    payload = {"q": " ".join(str(question).split()), "extra": extra or {}, "code": code_version(), "data": data_fingerprint()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load():
    """All saved runs as {key: record}; the newest line wins. Damaged lines are skipped."""
    out = {}
    p = file()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except (ValueError, KeyError):
                continue
    return out


def save(key, question, result):
    folder().mkdir(parents=True, exist_ok=True)
    rec = {"key": key, "saved_at": datetime.datetime.now().isoformat(timespec="seconds"), "question": question, "result": result}
    with open(file(), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def clear():
    p = file()
    if p.exists():
        p.unlink()
