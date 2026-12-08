#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Live smoke probes for heylook-cli against real checkpoints.

Starts `heylook-cli serve` on a free port with an isolated SQLite store, vector
store and log directory, then drives `/v1/*` over HTTP. Each probe is tagged
with the docs/project/PARITY_EXECUTION_PLAN.md item it exercises, so a failure
maps to queued work instead of reading as a new discovery.

The server is restarted after a crash, so one fatal probe does not hide the
results of the probes after it.

Run through the wrapper, which builds first:
    ./scripts/live_smoke.sh
    ./scripts/live_smoke.sh --model Qwen3.5-27B-8bit-mlx --model gemma-4-26B-A4B-it-8bit
    ./scripts/live_smoke.sh --build none --only turn1_generate,turn2_cache_reuse
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = ["Qwen3.5-0.8B-MLX-8bit", "Qwen3-0.6B-8bit-mlx"]
SERVER_START_TIMEOUT_S = 90.0
REQUEST_TIMEOUT_S = 600.0
SERVER_LOG_TAIL_LINES = 25
SHORT_MAX_TOKENS = 64
THINKING_MAX_TOKENS = 1024
TRUNCATION_MAX_TOKENS = 4

START_MARKER = "===== server start"

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"

LISTEN_RE = re.compile(r"listening on http://([^\s:]+|\[[^\]]+\]):(\d+)")

# Loopback requests must never go through a proxy: urllib otherwise honors
# HTTP_PROXY and the macOS system proxy, and reports the proxy's failure as the
# server's.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ServerDied(Exception):
    """The server process exited or dropped the connection mid-request."""


@dataclasses.dataclass
class HTTPResult:
    status: int
    body: bytes
    headers: dict[str, str]

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def text(self, limit: int = 300) -> str:
        return self.body.decode("utf-8", errors="replace")[:limit]


@dataclasses.dataclass
class Outcome:
    status: str
    detail: str
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Probe:
    name: str
    plan: str
    needs_model: bool
    run: Callable[["Context"], Outcome]


class Server:
    def __init__(self, binary: Path, run_dir: Path, port: int) -> None:
        self.binary = binary
        self.run_dir = run_dir
        self.requested_port = port
        self.proc: subprocess.Popen[bytes] | None = None
        self.base_url = ""
        self.starts = 0
        self.log_path = run_dir / "server.log"

    def start(self) -> None:
        self.starts += 1
        port = self.requested_port or free_port()
        env = dict(os.environ)
        env.update(
            {
                "HEYLOOK_STORE_DB_PATH": str(self.run_dir / "heylook.sqlite"),
                "HEYLOOK_VECTOR_DB_PATH": str(self.run_dir / "vectors.sqlite"),
                "HEYLOOK_LOGS_DIR": str(self.run_dir / "logs"),
                # Probes never edit model config; refuse writes to the real files.
                "HEYLOOK_READONLY_MODEL_CONFIG": "1",
            }
        )
        env.pop("HEYLOOK_EXIT_ON_STDIN_EOF", None)
        log = open(self.log_path, "ab")
        log.write(f"\n{START_MARKER} #{self.starts} on port {port} =====\n".encode())
        log.flush()
        offset = log.tell()
        self.proc = subprocess.Popen(
            [str(self.binary), "serve", str(port)],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + SERVER_START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ServerDied(f"server exited during startup ({describe_exit(self.proc.returncode)})")
            with open(self.log_path, "rb") as fh:
                fh.seek(offset)
                match = LISTEN_RE.search(fh.read().decode("utf-8", errors="replace"))
            if match:
                host = match.group(1)
                if host in ("0.0.0.0", "[::]", "::"):
                    host = "127.0.0.1"
                self.base_url = f"http://{host}:{match.group(2)}"
                return
            time.sleep(0.2)
        self.stop()
        raise ServerDied(f"server did not report a listening address within {SERVER_START_TIMEOUT_S:.0f}s")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def exited_soon(self, wait_s: float = 2.0) -> bool:
        """True when the process is gone, allowing a crashing one a moment to finish exiting."""
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not self.alive():
                return True
            time.sleep(0.1)
        return not self.alive()

    def exit_description(self) -> str:
        if self.proc is None:
            return "never started"
        code = self.proc.poll()
        return "still running" if code is None else describe_exit(code)

    def ensure_running(self) -> None:
        if not self.alive():
            self.start()

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)

    def log_tail(self) -> str:
        """Last lines the current server process wrote (earlier starts excluded)."""
        try:
            text = self.log_path.read_text(errors="replace")
        except OSError:
            return ""
        current = text.rsplit(START_MARKER, 1)[-1]
        lines = [line for line in current.splitlines()[1:] if line.strip()]
        return "\n".join(lines[-SERVER_LOG_TAIL_LINES:])


class Context:
    def __init__(self, server: Server, model: str | None) -> None:
        self.server = server
        self.model = model
        self.shared: dict[str, Any] = {}

    def request(self, method: str, path: str, body: Any | None = None, timeout: float = REQUEST_TIMEOUT_S) -> HTTPResult:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.server.base_url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        token = os.environ.get("HEYLOOK_ADMIN_TOKEN", "").strip()
        if token:
            req.add_header("X-Heylook-Admin-Token", token)
        try:
            with DIRECT.open(req, timeout=timeout) as resp:
                return HTTPResult(resp.status, resp.read(), dict(resp.headers.items()))
        except urllib.error.HTTPError as err:
            return HTTPResult(err.code, err.read(), dict(err.headers.items()))
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as err:
            self._raise_transport(err)
            raise  # unreachable; keeps type checkers honest

    def stream(self, path: str, body: Any, timeout: float = REQUEST_TIMEOUT_S) -> tuple[int, list[tuple[str, Any]], bytes]:
        """POST and parse a Server-Sent Events reply into (event, data) pairs."""
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.server.base_url + path, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "text/event-stream")
        events: list[tuple[str, Any]] = []
        try:
            with DIRECT.open(req, timeout=timeout) as resp:
                event_name, data_lines = "", []
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                    elif line == "":
                        if event_name or data_lines:
                            payload_text = "\n".join(data_lines)
                            try:
                                payload = json.loads(payload_text) if payload_text else None
                            except json.JSONDecodeError:
                                payload = payload_text
                            events.append((event_name, payload))
                        event_name, data_lines = "", []
                return resp.status, events, b""
        except urllib.error.HTTPError as err:
            return err.code, events, err.read()
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as err:
            if events and not self.server.alive():
                raise ServerDied(
                    f"server died mid-stream after {len(events)} events ({self.server.exit_description()})"
                ) from err
            self._raise_transport(err)
            raise

    def _raise_transport(self, err: Exception) -> None:
        if self.server.exited_soon():
            raise ServerDied(f"server process exited ({self.server.exit_description()})") from err
        raise ServerDied(f"transport error with server still running: {err}") from err

    def messages(self, turns: list[dict[str, Any]], **fields: Any) -> HTTPResult:
        body = {"model": self.model, "messages": turns, "stream": False, **fields}
        return self.request("POST", "/v1/messages", body)


# --------------------------------------------------------------------------- helpers


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def describe_exit(code: int | None) -> str:
    if code is None:
        return "running"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"


def reply_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    blocks = payload.get("content") or []
    return "".join(b.get("text") or "" for b in blocks if isinstance(b, dict) and b.get("type") == "text")


def reply_thinking(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    blocks = payload.get("content") or []
    return "".join(
        (b.get("thinking") or b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"
    )


def cache_report(payload: Any) -> dict[str, Any]:
    """Normalize `performance.cache`, accepting snake_case and camelCase keys.

    The plan (C.2) wants snake_case on the wire; `key_style` records what the
    server actually sent.
    """
    cache = ((payload or {}).get("performance") or {}).get("cache") if isinstance(payload, dict) else None
    if not isinstance(cache, dict):
        return {"present": False}

    def pick(snake: str, camel: str) -> Any:
        return cache.get(snake, cache.get(camel))

    style = "snake_case" if "cached_tokens" in cache else ("camelCase" if "cachedTokens" in cache else "unknown")
    return {
        "present": True,
        "key_style": style,
        "outcome": cache.get("outcome"),
        "cause": cache.get("cause"),
        "prompt_tokens": pick("prompt_tokens", "promptTokens"),
        "cached_tokens": pick("cached_tokens", "cachedTokens"),
        "processed_tokens": pick("processed_tokens", "processedTokens"),
    }


def generation_evidence(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    perf = payload.get("performance") or {}
    return {
        "stop_reason": payload.get("stop_reason"),
        "usage": payload.get("usage"),
        "generation_tps": perf.get("generation_tps"),
        "prompt_tps": perf.get("prompt_tps"),
        "cache": cache_report(payload),
        "text_preview": reply_text(payload)[:160],
    }


def http_failure(result: HTTPResult, what: str) -> Outcome:
    return Outcome(FAIL, f"{what}: HTTP {result.status}", {"body": result.text()})


def model_row(ctx: Context) -> dict[str, Any] | None:
    return ctx.shared.get("model_row")


# --------------------------------------------------------------------------- probes

TURN1_USER = "Name three primary colors. Answer in one short sentence."
TURN2_USER = "Now name three secondary colors. Answer in one short sentence."


def probe_models_listed(ctx: Context) -> Outcome:
    result = ctx.request("GET", "/v1/models")
    if result.status != 200:
        return http_failure(result, "GET /v1/models")
    rows = (result.json() or {}).get("data") or []
    row = next((r for r in rows if r.get("id") == ctx.model), None)
    if row is None:
        ids = sorted(r.get("id", "") for r in rows)
        return Outcome(FAIL, f"model '{ctx.model}' is not registered", {"registered_ids": ids})
    ctx.shared["model_row"] = row
    return Outcome(
        PASS,
        f"registered as provider={row.get('provider')}",
        {"provider": row.get("provider"), "capabilities": row.get("capabilities"), "modalities": row.get("modalities")},
    )


def probe_turn1_generate(ctx: Context) -> Outcome:
    turns = [{"role": "user", "content": TURN1_USER}]
    result = ctx.messages(turns, max_tokens=SHORT_MAX_TOKENS, temperature=0, thinking=False)
    if result.status != 200:
        return http_failure(result, "turn 1")
    payload = result.json()
    text = reply_text(payload)
    evidence = generation_evidence(payload)
    if not text.strip():
        return Outcome(FAIL, "turn 1 returned no text", evidence)
    ctx.shared["turn1"] = {"turns": turns, "text": text, "cache": evidence["cache"]}
    return Outcome(PASS, "cold generation produced text", evidence)


def probe_cache_report_keys(ctx: Context) -> Outcome:
    first = ctx.shared.get("turn1")
    if not first:
        return Outcome(SKIP, "turn 1 did not produce a reply to inspect")
    cache = first["cache"]
    if not cache.get("present"):
        return Outcome(FAIL, "reply carried no performance.cache report", cache)
    if cache.get("key_style") != "snake_case":
        return Outcome(FAIL, f"performance.cache uses {cache.get('key_style')} keys; the wire contract is snake_case", cache)
    return Outcome(PASS, "performance.cache uses snake_case keys", cache)


def probe_turn2_cache_reuse(ctx: Context) -> Outcome:
    first = ctx.shared.get("turn1")
    if not first:
        return Outcome(SKIP, "turn 1 did not produce a reply to continue from")
    turns = first["turns"] + [
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": TURN2_USER},
    ]
    result = ctx.messages(turns, max_tokens=SHORT_MAX_TOKENS, temperature=0, thinking=False)
    if result.status != 200:
        return http_failure(result, "turn 2")
    payload = result.json()
    evidence = generation_evidence(payload)
    cache = evidence["cache"]
    if not reply_text(payload).strip():
        return Outcome(FAIL, "turn 2 returned no text", evidence)
    if not cache.get("present"):
        return Outcome(FAIL, "turn 2 answered but sent no performance.cache report", evidence)
    cached = cache.get("cached_tokens") or 0
    if cache.get("outcome") != "reused" or cached <= 0:
        return Outcome(FAIL, f"turn 2 answered without prefix reuse (outcome={cache.get('outcome')}, cause={cache.get('cause')})", evidence)
    return Outcome(PASS, f"turn 2 reused {cached} of {cache.get('prompt_tokens')} prompt tokens", evidence)


def probe_turn2_after_thinking(ctx: Context) -> Outcome:
    row = model_row(ctx) or {}
    caps = [str(c).lower() for c in (row.get("capabilities") or [])]
    if not row.get("thinking_default") and not any("think" in c or "reason" in c for c in caps):
        return Outcome(SKIP, "model does not advertise a thinking capability")
    turns = [{"role": "user", "content": TURN1_USER}]
    first = ctx.messages(turns, max_tokens=THINKING_MAX_TOKENS, temperature=0, thinking=True)
    if first.status != 200:
        return http_failure(first, "thinking turn 1")
    first_payload = first.json()
    text = reply_text(first_payload)
    thinking = reply_thinking(first_payload)
    if not text.strip():
        first_evidence = {"thinking_chars": len(thinking), **generation_evidence(first_payload)}
        if (first_payload or {}).get("stop_reason") == "max_tokens":
            return Outcome(SKIP, f"model spent all {THINKING_MAX_TOKENS} tokens thinking, so there is no answer to continue from", first_evidence)
        return Outcome(FAIL, "thinking turn 1 ended without answer text", first_evidence)
    # History carries the answer only, as clients send it: the thinking block is stripped.
    turns2 = turns + [{"role": "assistant", "content": text}, {"role": "user", "content": TURN2_USER}]
    second = ctx.messages(turns2, max_tokens=THINKING_MAX_TOKENS, temperature=0, thinking=True)
    if second.status != 200:
        return http_failure(second, "thinking turn 2")
    payload = second.json()
    evidence = {"turn1_thinking_chars": len(thinking), **generation_evidence(payload)}
    cache = evidence["cache"]
    if not reply_text(payload).strip():
        return Outcome(FAIL, "thinking turn 2 returned no answer text", evidence)
    cached = cache.get("cached_tokens") or 0
    if cache.get("outcome") != "reused" or cached <= 0:
        return Outcome(FAIL, f"thinking turn 2 answered without prefix reuse (outcome={cache.get('outcome')}, cause={cache.get('cause')})", evidence)
    return Outcome(PASS, f"thinking turn 2 reused {cached} of {cache.get('prompt_tokens')} prompt tokens", evidence)


def probe_stream_sse(ctx: Context) -> Outcome:
    body = {
        "model": ctx.model,
        "messages": [{"role": "user", "content": TURN1_USER}],
        "max_tokens": SHORT_MAX_TOKENS,
        "temperature": 0,
        "thinking": False,
        "stream": True,
    }
    status, events, error_body = ctx.stream("/v1/messages", body)
    names = [name for name, _ in events]
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    evidence: dict[str, Any] = {"status": status, "event_counts": counts}
    if status != 200:
        evidence["body"] = error_body.decode("utf-8", errors="replace")[:300]
        return Outcome(FAIL, f"stream: HTTP {status}", evidence)
    errors = [data for name, data in events if name == "error"]
    if errors:
        evidence["error"] = errors[0]
        return Outcome(FAIL, "stream carried an error event", evidence)
    text = "".join(
        ((data or {}).get("delta") or {}).get("text") or ""
        for name, data in events
        if name == "content_block_delta" and isinstance(data, dict)
    )
    evidence["text_preview"] = text[:160]
    missing = [name for name in ("message_start", "content_block_delta", "message_stop") if name not in counts]
    if missing and ctx.server.exited_soon():
        raise ServerDied(f"server process exited mid-stream after {len(events)} events ({ctx.server.exit_description()})")
    if missing:
        return Outcome(FAIL, f"stream is missing events: {', '.join(missing)}", evidence)
    if not text.strip():
        return Outcome(FAIL, "stream deltas carried no text", evidence)
    if names[0] != "message_start" or names[-1] != "message_stop":
        return Outcome(FAIL, f"stream is not framed by message_start..message_stop (first={names[0]}, last={names[-1]})", evidence)
    return Outcome(PASS, "stream framed correctly and carried text", evidence)


def probe_max_tokens_stop_reason(ctx: Context) -> Outcome:
    result = ctx.messages(
        [{"role": "user", "content": "Count from one to fifty in words."}],
        max_tokens=TRUNCATION_MAX_TOKENS,
        temperature=0,
        thinking=False,
    )
    if result.status != 200:
        return http_failure(result, "truncated turn")
    payload = result.json()
    evidence = generation_evidence(payload)
    output_tokens = ((payload or {}).get("usage") or {}).get("output_tokens")
    if (payload or {}).get("stop_reason") != "max_tokens":
        return Outcome(FAIL, f"expected stop_reason=max_tokens, got {(payload or {}).get('stop_reason')}", evidence)
    if isinstance(output_tokens, int) and output_tokens > TRUNCATION_MAX_TOKENS:
        return Outcome(FAIL, f"usage.output_tokens={output_tokens} exceeds max_tokens={TRUNCATION_MAX_TOKENS}", evidence)
    return Outcome(PASS, "truncation reported as max_tokens", evidence)


JSON_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
    "additionalProperties": False,
}


def probe_json_schema(ctx: Context) -> Outcome:
    result = ctx.messages(
        [{"role": "user", "content": "Give the city Paris and its approximate population."}],
        max_tokens=SHORT_MAX_TOKENS * 2,
        temperature=0,
        thinking=False,
        response_format={"type": "json_schema", "json_schema": {"name": "city_fact", "schema": JSON_SCHEMA, "strict": True}},
    )
    if result.status != 200:
        return http_failure(result, "json_schema turn")
    payload = result.json()
    text = reply_text(payload).strip()
    evidence = generation_evidence(payload)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return Outcome(FAIL, "reply is not JSON, so response_format did not constrain decoding", evidence)
    if not isinstance(parsed, dict) or set(parsed) != {"city", "population"}:
        return Outcome(FAIL, f"reply JSON does not match the schema keys: {sorted(parsed) if isinstance(parsed, dict) else type(parsed).__name__}", evidence)
    if not isinstance(parsed["city"], str) or isinstance(parsed["population"], bool) or not isinstance(parsed["population"], int):
        return Outcome(FAIL, "reply JSON has the right keys but wrong value types", evidence)
    return Outcome(PASS, "reply is JSON matching the schema", evidence)


def _idle_conversation(ctx: Context) -> tuple[str | None, Outcome | None]:
    conv_id = ctx.shared.get("conversation_id")
    if conv_id:
        return conv_id, None
    created = ctx.request("POST", "/v1/conversations", {"title": "live smoke"})
    payload = created.json() or {}
    conv_id = payload.get("id") or (payload.get("conversation") or {}).get("id")
    if created.status not in (200, 201) or not conv_id:
        return None, http_failure(created, "POST /v1/conversations")
    ctx.shared["conversation_id"] = conv_id
    return conv_id, None


def _idle_generation_route(ctx: Context, method: str, suffix: str) -> Outcome:
    """The Python server answers these on an idle conversation with 404 and a
    body naming the missing generation. A missing route answers 404 or 405
    without that wording."""
    conv_id, failure = _idle_conversation(ctx)
    if failure:
        return failure
    result = ctx.request(method, f"/v1/conversations/{conv_id}{suffix}")
    evidence = {"status": result.status, "body": result.text()}
    body_lower = result.text().lower()
    if result.status == 200 or (result.status == 404 and "active generation" in body_lower):
        return Outcome(PASS, f"route registered (HTTP {result.status} on an idle conversation)", evidence)
    return Outcome(FAIL, f"route not registered (HTTP {result.status})", evidence)


def probe_route_stop_generation(ctx: Context) -> Outcome:
    return _idle_generation_route(ctx, "DELETE", "/generate")


def probe_route_reasoning_end(ctx: Context) -> Outcome:
    return _idle_generation_route(ctx, "POST", "/generate/reasoning-end")


def probe_route_generation_status(ctx: Context) -> Outcome:
    conv_id, failure = _idle_conversation(ctx)
    if failure:
        return failure
    result = ctx.request("GET", f"/v1/conversations/{conv_id}/generate")
    evidence = {"status": result.status, "body": result.text()}
    if result.status == 200 and isinstance(result.json(), dict):
        return Outcome(PASS, "status route registered", evidence)
    return Outcome(FAIL, f"status route not registered (HTTP {result.status})", evidence)


def probe_route_openapi(ctx: Context) -> Outcome:
    result = ctx.request("GET", "/openapi.json")
    payload = result.json()
    if result.status == 200 and isinstance(payload, dict) and isinstance(payload.get("paths"), dict):
        return Outcome(PASS, f"serves {len(payload['paths'])} paths", {"status": result.status})
    return Outcome(FAIL, f"GET /openapi.json: HTTP {result.status}", {"status": result.status, "body": result.text()})


PROBES: list[Probe] = [
    Probe("models_listed", "baseline", True, probe_models_listed),
    Probe("turn1_generate", "baseline", True, probe_turn1_generate),
    Probe("cache_report_keys", "C.2", True, probe_cache_report_keys),
    Probe("turn2_cache_reuse", "B.1", True, probe_turn2_cache_reuse),
    Probe("turn2_after_thinking", "B.1", True, probe_turn2_after_thinking),
    Probe("stream_sse", "C.5", True, probe_stream_sse),
    Probe("max_tokens_stop_reason", "C.5", True, probe_max_tokens_stop_reason),
    Probe("json_schema", "B.4", True, probe_json_schema),
    Probe("route_stop_generation", "C.1", False, probe_route_stop_generation),
    Probe("route_reasoning_end", "C.1", False, probe_route_reasoning_end),
    Probe("route_generation_status", "v2.0.282", False, probe_route_generation_status),
    Probe("route_openapi", "C.1", False, probe_route_openapi),
]


# --------------------------------------------------------------------------- runner


def run_probe(probe: Probe, ctx: Context) -> dict[str, Any]:
    started = time.monotonic()
    crashed = False
    try:
        ctx.server.ensure_running()
        outcome = probe.run(ctx)
    except ServerDied as died:
        crashed = True
        outcome = Outcome(FAIL, str(died), {"server_log_tail": ctx.server.log_tail()})
    except Exception as err:  # a probe bug must not hide the remaining probes
        outcome = Outcome(FAIL, f"probe raised {type(err).__name__}: {err}")
    record = {
        "probe": probe.name,
        "plan": probe.plan,
        "model": ctx.model if probe.needs_model else None,
        "status": outcome.status,
        "detail": outcome.detail,
        "seconds": round(time.monotonic() - started, 2),
        "server_crashed": crashed,
        "evidence": outcome.evidence,
    }
    marker = {PASS: "ok  ", FAIL: "FAIL", SKIP: "skip"}[outcome.status]
    scope = f" [{ctx.model}]" if probe.needs_model else ""
    print(f"  {marker} {probe.name:<24} ({probe.plan}){scope}: {outcome.detail}", flush=True)
    if crashed:
        for line in ctx.server.log_tail().splitlines()[-8:]:
            print(f"         | {line}", flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", required=True, type=Path, help="path to a built heylook-cli")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="registered model id to probe; repeatable (default: HEYLOOK_SMOKE_MODEL, comma-separated, else "
        + ", ".join(DEFAULT_MODELS)
        + ")",
    )
    parser.add_argument("--only", default="", help="comma-separated probe names to run")
    parser.add_argument("--list", action="store_true", help="list probe names and exit")
    parser.add_argument("--port", type=int, default=0, help="server port (default: pick a free one)")
    parser.add_argument("--report", type=Path, help="write the JSON report here (default: inside the run directory)")
    args = parser.parse_args()

    if args.list:
        for probe in PROBES:
            print(f"{probe.name:<26} {probe.plan}")
        return 0

    models = args.model or [m.strip() for m in os.environ.get("HEYLOOK_SMOKE_MODEL", "").split(",") if m.strip()] or DEFAULT_MODELS
    selected = {name.strip() for name in args.only.split(",") if name.strip()}
    unknown = selected - {p.name for p in PROBES}
    if unknown:
        parser.error(f"unknown probe(s): {', '.join(sorted(unknown))}")
    probes = [p for p in PROBES if not selected or p.name in selected]

    binary = args.bin.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"{binary} is not an executable file")

    run_dir = Path(tempfile.mkdtemp(prefix="heylook-smoke-"))
    server = Server(binary, run_dir, args.port)
    records: list[dict[str, Any]] = []
    print(f"run directory: {run_dir}", flush=True)

    try:
        try:
            server.start()
        except ServerDied as died:
            print(f"server failed to start: {died}", flush=True)
            print(server.log_tail(), flush=True)
            return 2
        print(f"server: {server.base_url}", flush=True)

        model_probes = [p for p in probes if p.needs_model]
        for model in models if model_probes else []:
            print(f"\nmodel: {model}", flush=True)
            ctx = Context(server, model)
            for probe in model_probes:
                records.append(run_probe(probe, ctx))
                if probe.name == "models_listed" and records[-1]["status"] == FAIL:
                    print("  skipping the remaining probes for this model", flush=True)
                    break

        route_probes = [p for p in probes if not p.needs_model]
        if route_probes:
            print("\nroutes:", flush=True)
            ctx = Context(server, None)
            for probe in route_probes:
                records.append(run_probe(probe, ctx))
    finally:
        server.stop()

    failed = [r for r in records if r["status"] == FAIL]
    summary = {
        "binary": str(binary),
        "models": models,
        "server_starts": server.starts,
        "counts": {status: sum(1 for r in records if r["status"] == status) for status in (PASS, FAIL, SKIP)},
        "failed_plan_items": sorted({r["plan"] for r in failed}),
        "results": records,
    }
    report_path = args.report or (run_dir / "report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2))

    counts = summary["counts"]
    print(f"\n{counts[PASS]} passed, {counts[FAIL]} failed, {counts[SKIP]} skipped; server started {server.starts} time(s)")
    if failed:
        print("failed plan items: " + ", ".join(summary["failed_plan_items"]))
    print(f"report: {report_path}")
    print(f"server log: {server.log_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
