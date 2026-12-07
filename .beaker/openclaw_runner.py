"""Async HarnessSession driving candidate OpenClaw gateway natively (Option 1: no nested Docker)."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import tempfile
import uuid
from pathlib import Path
from typing import Any

import httpx
from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.models import (
    ModelSelection,
    provider_api_key,
    resolve_model_capabilities,
)
from beaker_multiverse.runtime import add_multiverse_to_syspath
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

from openclaw_runtime import NODE, log_tail, prepare_openclaw_checkout, stop_process

_TRANSIENT_MARKERS = ("429", "rate", "timeout", "timed out", "502", "503", "504", "overloaded", "connection")
_SCOREABLE_MARKERS = ("context overflow", "prompt too large", "context_length", "content_filter", "policy")


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _read_new_session_jsonl(sessions_dir: Path, seen_lines: int) -> tuple[list[dict[str, Any]], int]:
    if not sessions_dir.is_dir():
        return [], seen_lines
    jsonl_files = sorted(sessions_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not jsonl_files:
        return [], seen_lines
    lines = jsonl_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
    new_raw = lines[seen_lines:]
    parsed: list[dict[str, Any]] = []
    for ln in new_raw:
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                parsed.append(obj)
        except json.JSONDecodeError:
            continue
    return parsed, len(lines)


def _extract_openclaw_calls(
    entries: list[dict[str, Any]],
    *,
    default_provider: str,
    default_model: str,
    fallback_response: str,
    usage_delta: dict[str, int],
) -> list[NormalizedModelCall]:
    calls: list[NormalizedModelCall] = []
    results_by_id: dict[str, Any] = {}
    for entry in entries:
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        if msg.get("role") == "toolResult" and msg.get("toolCallId"):
            results_by_id[str(msg["toolCallId"])] = msg.get("content")

    for entry in entries:
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        if msg.get("role") != "assistant":
            continue
        usage = msg.get("usage") or {}
        cache_read = int(usage.get("cacheRead", 0) or 0)
        cache_write = int(usage.get("cacheWrite", 0) or 0)
        in_tok = int(usage.get("input", 0) or 0) + cache_read + cache_write
        out_tok = int(usage.get("output", 0) or 0)

        tools: list[NormalizedToolCall] = []
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "toolCall":
                    cid = str(block.get("id") or "")
                    tools.append(
                        NormalizedToolCall(
                            name=str(block.get("name") or "exec"),
                            arguments=block.get("arguments"),
                            call_id=cid or None,
                            output=results_by_id.get(cid),
                        )
                    )
        calls.append(
            NormalizedModelCall(
                provider=str(msg.get("provider") or default_provider),
                model=str(msg.get("model") or default_model),
                input_messages=[],
                output_message={"role": "assistant", "content": content},
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cache_read,
                cache_write_input_tokens=cache_write,
                tool_calls=tools,
            )
        )

    if not calls:
        calls.append(
            NormalizedModelCall(
                provider=default_provider,
                model=default_model,
                input_messages=[],
                output_message={"role": "assistant", "content": fallback_response},
                input_tokens=usage_delta.get("input_tokens", 0),
                output_tokens=usage_delta.get("output_tokens", 0),
                tool_calls=[],
            )
        )
    return calls


class OpenClawCandidateSession:
    """Persistent per-case OpenClaw native Node gateway using SKILL.md + curl -> MultiVerse REST."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        rest_url: str,
        system_prompt: str,
        model: ModelSelection,
        multiverse_root: Path | None = None,
        startup_timeout: float = 90.0,
        turn_timeout_seconds: float = 900.0,
    ) -> None:
        self.candidate_root = candidate_root
        self.rest_url = rest_url
        self.system_prompt = system_prompt
        self.model = model
        self.multiverse_root = multiverse_root
        self.startup_timeout = startup_timeout
        self.turn_timeout_seconds = turn_timeout_seconds

        self.port: int = 0
        self._token: str = ""
        self._session_key: str = f"agent:main:mv-{uuid.uuid4().hex[:12]}"
        self._seen_jsonl_lines: int = 0
        self._last_usage_totals: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._state_dir: Path | None = None
        self._log_path: Path | None = None
        self._log_fh: Any = None
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _build_openclaw_config(self, workspace: Path) -> dict[str, Any]:
        caps = resolve_model_capabilities(self.model, self.multiverse_root)
        provider_id = self.model.provider
        default_base_urls = {
            "openai": "https://api.openai.com/v1",
            "anthropic": "https://api.anthropic.com",
            "google": "https://generativelanguage.googleapis.com/v1beta",
            "openrouter": "https://openrouter.ai/api/v1",
        }
        default_apis = {
            "openai": "openai-responses",
            "anthropic": "anthropic-messages",
            "google": "google-generative-ai",
            "openrouter": "openai-completions",
        }
        base_url_env_map = {
            "openai": ("OPENAI_BASE_URL",),
            "anthropic": ("ANTHROPIC_BASE_URL",),
            "google": ("GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL"),
            "openrouter": ("OPENROUTER_BASE_URL",),
        }
        override_base = next(
            (os.environ.get(k, "").strip() for k in base_url_env_map.get(provider_id, ()) if os.environ.get(k, "").strip()),
            None,
        )
        base_url = (override_base or default_base_urls.get(provider_id, "https://api.openai.com/v1")).rstrip("/")
        api_transport = default_apis.get(provider_id, "openai-completions")

        provider_cfg: dict[str, Any] = {
            "baseUrl": base_url,
            "api": api_transport,
            # Always allow private/internal proxy IPs so Beaker's transparent provider-routing proxy
            # (which resolves api.openai.com etc. to private/loopback addresses) is not blocked by SSRF guard.
            "request": {"allowPrivateNetwork": True},
            "models": [
                {
                    "id": self.model.model_id,
                    "name": self.model.model_id,
                    "reasoning": True,
                    "input": ["text", "image"],
                    "contextWindow": caps.context_window,
                    "maxTokens": caps.max_output_tokens,
                    "cost": {
                        "input": 0,
                        "output": 0,
                        "cacheRead": 0,
                        "cacheWrite": 0,
                    },
                }
            ],
        }

        return {
            "gateway": {
                "mode": "local",
                "bind": "loopback",
                "port": self.port,
                "controlUi": {"enabled": False},
                "auth": {
                    "mode": "token",
                    "token": self._token,
                },
                "http": {
                    "endpoints": {
                        "chatCompletions": {"enabled": True},
                    }
                },
            },
            "models": {
                "providers": {
                    provider_id: provider_cfg,
                }
            },
            "agents": {
                "defaults": {
                    "workspace": str(workspace),
                    "model": {"primary": self.model.slash_ref},
                    "thinkingDefault": "high",
                    "timeoutSeconds": int(self.turn_timeout_seconds),
                    "contextTokens": caps.context_window,
                    "skills": ["multiverse"],
                    "heartbeat": {"every": "0m"},
                    "llm": {"idleTimeoutSeconds": 240},
                    "contextLimits": {"toolResultMaxChars": 131072},
                }
            },
            "approvals": {
                "exec": {"enabled": False},
                "plugin": {"enabled": False},
            },
            "tools": {
                "allow": ["exec"],
                "exec": {
                    "security": "full",
                    "ask": "off",
                },
            },
        }

    async def start(self) -> None:
        add_multiverse_to_syspath(self.multiverse_root)
        from multiverse.harnesses.openclaw.generate_skills import generate_skill_md

        self.port = _allocate_free_port()
        self._token = secrets.token_hex(16)
        self._temp_dir = tempfile.TemporaryDirectory(prefix="openclaw-mv-case-")
        run_dir = Path(self._temp_dir.name)
        home_dir = run_dir / "home"
        self._state_dir = home_dir / ".openclaw"
        workspace = run_dir / "workspace"
        skill_dir = workspace / "skills" / "multiverse"
        skill_dir.mkdir(parents=True)
        self._state_dir.mkdir(parents=True)

        # Generate the exact MultiVerse discover -> inspect -> call REST skill.
        skill_md = generate_skill_md(self.rest_url, discovery_mode="exact-tool")
        (skill_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")

        config_path = self._state_dir / "openclaw.json"
        config_path.write_text(
            json.dumps(self._build_openclaw_config(workspace), indent=2),
            encoding="utf-8",
        )

        policy_text = "{}"
        if self.multiverse_root is not None:
            policy_file = self.multiverse_root / "docker/assets/fixtures/model-policy.json"
            if policy_file.is_file():
                policy_text = policy_file.read_text(encoding="utf-8")

        env = dict(os.environ)
        env["HOME"] = str(home_dir)
        env["OPENCLAW_STATE_DIR"] = str(self._state_dir)
        env["OPENCLAW_CONFIG_PATH"] = str(config_path)
        env["OPENCLAW_DISABLE_BONJOUR"] = "1"
        env["OPENCLAW_SKIP_CHANNELS"] = "1"
        env["OPENCLAW_EXEC_IGNORE_ESCALATION_PARAMS"] = "1"
        env["MULTIVERSE_MODEL_POLICY"] = policy_text
        env["PATH"] = os.pathsep.join((str(NODE.parent), env.get("PATH", os.defpath)))

        # Ensure the selected provider env var has at least a placeholder for hosted Beaker proxy.
        key_env_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        key_name = key_env_map.get(self.model.provider, "OPENAI_API_KEY")
        if not provider_api_key(self.model.provider, env):
            env[key_name] = "beaker-proxy-placeholder"

        dist_entry = await prepare_openclaw_checkout(self.candidate_root, run_dir=run_dir, env=env)

        self._log_path = run_dir / "openclaw-gateway.log"
        self._log_fh = self._log_path.open("wb")
        self._proc = await asyncio.create_subprocess_exec(
            str(NODE),
            str(dist_entry),
            "gateway",
            "run",
            "--port",
            str(self.port),
            "--bind",
            "loopback",
            cwd=str(self.candidate_root),
            env=env,
            stdout=self._log_fh,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self._token}",
                "x-openclaw-session-key": self._session_key,
            },
            timeout=httpx.Timeout(self.turn_timeout_seconds, connect=10.0),
        )
        await self._wait_until_ready()

    async def _wait_until_ready(self) -> None:
        assert self._client is not None and self._proc is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        last_err = ""
        while loop.time() < deadline:
            if self._proc.returncode is not None:
                tail = log_tail(self._log_path) if self._log_path else ""
                raise RuntimeError(f"OpenClaw gateway exited early (code {self._proc.returncode}): {tail}")
            try:
                r = await self._client.get("/healthz", timeout=5.0)
                if r.status_code == 200:
                    return
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            await asyncio.sleep(0.3)
        tail = log_tail(self._log_path) if self._log_path else ""
        raise RuntimeError(
            f"OpenClaw gateway timed out after {self.startup_timeout:.0f}s (last={last_err!r}): {tail}"
        )

    async def _poll_budget_usage(self) -> dict[str, int]:
        assert self._client is not None
        try:
            r = await self._client.get("/budget/usage", timeout=5.0)
            if r.status_code == 200:
                data = r.json()
                return {
                    "input_tokens": int(data.get("inputTokens", data.get("input_tokens", 0)) or 0),
                    "output_tokens": int(data.get("outputTokens", data.get("output_tokens", 0)) or 0),
                }
        except Exception:  # noqa: BLE001
            pass
        return dict(self._last_usage_totals)

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        assert self._client is not None
        messages: list[dict[str, str]] = []
        if turn_index == 0 and self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_message})

        try:
            resp = await self._client.post(
                "/v1/chat/completions",
                json={"model": "openclaw/default", "messages": messages},
                timeout=self.turn_timeout_seconds,
            )
            if resp.status_code in (429, 502, 503, 504):
                raise RetryableCaseError(f"OpenClaw gateway transient HTTP {resp.status_code}: {resp.text[:400]}")
            if resp.status_code >= 400:
                tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                raise RuntimeError(
                    f"OpenClaw HTTP {resp.status_code}: {resp.text[:600]} | gateway_log={tail}"
                )
            body = resp.json()
        except httpx.TimeoutException as exc:
            raise RetryableCaseError(f"OpenClaw turn timed out: {exc}") from exc
        except RetryableCaseError:
            raise
        except httpx.HTTPError as exc:
            raise RuntimeError(f"OpenClaw HTTP error: {exc}") from exc

        choices = body.get("choices") or []
        response_text = ""
        if choices and isinstance(choices[0], dict):
            response_text = str((choices[0].get("message") or {}).get("content") or "")

        usage_now = await self._poll_budget_usage()
        usage_delta = {
            k: max(0, usage_now.get(k, 0) - self._last_usage_totals.get(k, 0))
            for k in ("input_tokens", "output_tokens")
        }
        self._last_usage_totals = usage_now

        sessions_dir = (self._state_dir / "agents" / "main" / "sessions") if self._state_dir else Path()
        entries, self._seen_jsonl_lines = _read_new_session_jsonl(sessions_dir, self._seen_jsonl_lines)
        model_calls = _extract_openclaw_calls(
            entries,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
            fallback_response=response_text,
            usage_delta=usage_delta,
        )

        low = response_text.lower()
        total_turn_tokens = sum(c.input_tokens + c.output_tokens for c in model_calls)
        if total_turn_tokens == 0 and any(
            marker in low for marker in ("llm request failed:", "network connection error", "incorrect api key")
        ):
            tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
            if "incorrect api key" in low:
                raise RuntimeError(f"OpenClaw provider auth error: {response_text[:400]} | gateway_log={tail}")
            raise RetryableCaseError(
                f"OpenClaw gateway returned surfaced provider error with 0 tokens: {response_text[:400]} | gateway_log={tail}"
            )
        term_reason = "completed"
        term_error: str | None = None
        if any(m in low for m in _SCOREABLE_MARKERS) and len(response_text) < 400:
            term_reason = "context_window"
            term_error = response_text

        return TurnOutcome(
            response_text=response_text,
            model_calls=model_calls,
            termination_reason=term_reason,
            termination_error=term_error,
        )

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None
        if self._proc is not None:
            try:
                await stop_process(self._proc)
            finally:
                self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            finally:
                self._log_fh = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
