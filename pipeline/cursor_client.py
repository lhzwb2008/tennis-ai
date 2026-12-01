"""Cursor Cloud Agents REST client: start a run on a warm agent and wait for the text result."""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from pipeline.env import ROOT, env

_RETRY = {408, 425, 429, 500, 502, 503, 504}


def model_id() -> str:
    return env("CURSOR_MODEL_ID", "grok-4.7")


def model_params() -> list[dict[str, str]]:
    """grok-4.7 names its effort knob `reasoning_effort`; override with CURSOR_EFFORT_PARAM for other models."""
    out = [
        {"id": env("CURSOR_EFFORT_PARAM", "reasoning_effort"), "value": env("CURSOR_MODEL_EFFORT", "low")},
        {"id": "fast", "value": env("CURSOR_MODEL_FAST", "true")},
    ]
    return out


def available() -> bool:
    return bool(env("CURSOR_API_KEY") and env("CURSOR_SANDBOX_REPO_URL"))


def _auth() -> str:
    key = env("CURSOR_API_KEY")
    if not key:
        raise RuntimeError("缺少 CURSOR_API_KEY")
    return "Basic " + base64.b64encode(f"{key}:".encode()).decode()


def _http(method: str, path: str, body: dict | None = None, attempts: int = 4) -> tuple[int, Any, str]:
    url = env("CURSOR_BASE_URL", "https://api.cursor.com").rstrip("/") + path
    data = None if body is None else json.dumps(body).encode()
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Authorization": _auth(), "Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode()
                return resp.status, (json.loads(raw) if raw else None), raw
        except urllib.error.HTTPError as e:
            raw = e.read().decode() if e.fp else ""
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = None
            if e.code in _RETRY and attempt < attempts:
                time.sleep(min(20.0, 2.0 * attempt))
                continue
            return e.code, parsed, raw
        except Exception as e:  # network
            last = e
            if attempt < attempts:
                time.sleep(1.0 * attempt)
                continue
    raise RuntimeError(f"Cursor API {method} {path} 失败: {last}")


def _create_agent(prompt: str) -> tuple[str, str]:
    repo = env("CURSOR_SANDBOX_REPO_URL")
    if not repo:
        raise RuntimeError("缺少 CURSOR_SANDBOX_REPO_URL")
    status, data, raw = _http(
        "POST",
        "/v1/agents",
        {
            "prompt": {"text": prompt},
            "model": {"id": model_id(), "params": model_params()},
            "name": "qido-tennis-report",
            "repos": [{"url": repo}],
            "autoCreatePR": False,
        },
    )
    if status not in (200, 201) or not isinstance(data, dict):
        raise RuntimeError(f"createAgent 失败 {status}: {raw[:400]}")
    return data["agent"]["id"], data["run"]["id"]


def _create_run(agent_id: str, prompt: str) -> str:
    for _ in range(20):
        status, data, raw = _http("POST", f"/v1/agents/{agent_id}/runs", {"prompt": {"text": prompt}})
        if status in (200, 201) and isinstance(data, dict):
            return data["run"]["id"]
        if status == 409:  # previous run still finishing
            time.sleep(1.5)
            continue
        raise RuntimeError(f"createRun 失败 {status}: {raw[:400]}")
    raise RuntimeError("点评会话一直繁忙")


def wait_run(agent_id: str, run_id: str, timeout_s: float, poll_s: float = 1.0) -> tuple[str, str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            status, data, _ = _http("GET", f"/v1/agents/{agent_id}/runs/{run_id}", attempts=2)
        except RuntimeError:
            time.sleep(poll_s)
            continue
        if status == 200 and isinstance(data, dict):
            st = data.get("status", "")
            if st in ("FINISHED", "ERROR", "CANCELLED", "EXPIRED"):
                return str(data.get("result") or ""), st
        time.sleep(poll_s)
    return "", "TIMEOUT"


# ----------------------------------------------------------------- warm agent reuse

_lock = threading.Lock()


def _cache_path():
    return ROOT / "outputs" / ".cursor_agent.json"


def _fingerprint() -> str:
    return json.dumps({"m": model_id(), "p": model_params(), "r": env("CURSOR_SANDBOX_REPO_URL")}, sort_keys=True)


def _cached_agent() -> str | None:
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("fp") == _fingerprint() and isinstance(data.get("agent_id"), str):
        return data["agent_id"]
    return None


def _save_agent(agent_id: str | None) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if agent_id is None:
        path.unlink(missing_ok=True)
        return
    path.write_text(json.dumps({"agent_id": agent_id, "fp": _fingerprint()}), encoding="utf-8")


def ask(prompt: str, timeout_s: float | None = None) -> tuple[str, str, float]:
    """Run one prompt, reusing the warm agent. Returns (text, status, seconds)."""
    if timeout_s is None:
        timeout_s = float(env("CURSOR_AGENT_TIMEOUT_MS", "150000")) / 1000.0
    t0 = time.time()
    with _lock:
        agent_id = _cached_agent()
        run_id = None
        if agent_id:
            try:
                run_id = _create_run(agent_id, prompt)
            except RuntimeError as exc:
                print(f"[cursor] reuse failed: {exc}", flush=True)
                _save_agent(None)
        if run_id is None:
            agent_id, run_id = _create_agent(prompt)
            _save_agent(agent_id)
        text, status = wait_run(agent_id, run_id, timeout_s)
    return text, status, time.time() - t0


def warm() -> None:
    """Boot the sandbox at startup so the first report is not a cold start."""
    if not available() or _cached_agent():
        return
    try:
        print("[cursor] warming agent…", flush=True)
        _, status, sec = ask('连通性检查。不要读写文件，不要运行命令。只回复 {"ok":true}。', timeout_s=300)
        print(f"[cursor] warm {status} in {sec:.1f}s", flush=True)
    except Exception as exc:
        print(f"[cursor] warm failed: {exc}", flush=True)
