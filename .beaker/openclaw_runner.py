"""Async HarnessSession driving candidate OpenClaw gateway with Option A restricted local sandbox."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import socket
import tempfile
import uuid
from pathlib import Path
from typing import Any

import httpx
from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.errors import (
    AsyncModelCallWatchdog,
    LLM_CALL_TIMEOUT_SECONDS,
    MAX_MODEL_CALLS_ALLOWED,
    TURN_TIMEOUT_SECONDS,
    classify_harness_error,
    scoreable_termination_reason,
)
from beaker_multiverse.models import (
    ModelSelection,
    multiverse_model_policy_json,
    provider_api_key,
    resolve_model_capabilities,
)
from beaker_multiverse.runtime import add_multiverse_to_syspath
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

from openclaw_runtime import NODE, log_tail, prepare_openclaw_checkout, stop_process

# Exact POSIX/HTTP utilities matching upstream MultiVerse `docker/openclaw-sandbox.Dockerfile`
# (explicitly omitting python*, node*, npm, npx, pnpm, bun, uv, perl, ruby, chmod, compilers).
ALLOWED_SANDBOX_BINARIES: tuple[str, ...] = (
    "bash",
    "sh",
    "dash",
    "jq",
    "gawk",
    "awk",
    "sed",
    "grep",
    "egrep",
    "fgrep",
    "gzip",
    "gunzip",
    "zcat",
    "tar",
    "find",
    "xargs",
    "cat",
    "head",
    "tail",
    "cut",
    "sort",
    "uniq",
    "wc",
    "tr",
    "tee",
    "printf",
    "echo",
    "env",
    "mktemp",
    "mkdir",
    "rm",
    "mv",
    "cp",
    "ls",
    "stat",
    "touch",
    "basename",
    "dirname",
    "readlink",
    "realpath",
    "date",
    "sleep",
    "true",
    "false",
    "test",
    "[",
    "expr",
    "bc",
    "base64",
    "sha256sum",
    "md5sum",
    "od",
    "diff",
    "comm",
    "join",
    "paste",
    "fold",
    "fmt",
    "nl",
    "seq",
    "yes",
    "pwd",
    "id",
    "uname",
    "nc",
    "timeout",
    "ln",
    "dd",
    "rev",
    "split",
    "strings",
    "file",
)

UPSTREAM_AGENT_FILE_ROOT_SENTINEL = "/tmp/multiverse-agent-files"


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def build_restricted_bin_dir(bin_dir: Path, *, search_path: str | None = None) -> Path:
    """Create a restricted PATH directory with ONLY upstream-allowed POSIX tools + spooling curl."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    host_path = search_path if search_path is not None else os.environ.get("PATH", "/usr/bin:/bin")

    for name in ALLOWED_SANDBOX_BINARIES:
        resolved = shutil.which(name, path=host_path)
        if not resolved:
            continue
        link_path = bin_dir / name
        if not link_path.exists():
            os.symlink(resolved, link_path)

    real_curl = shutil.which("curl", path=host_path)
    if real_curl:
        curl_wrapper = bin_dir / "curl"
        # Modeled on upstream `docker/openclaw-sandbox/curl-wrapper.sh`: spool the full HTTP
        # response before printing so downstream `| head` SIGPIPE does not abort curl mid-read.
        curl_wrapper.write_text(
            f"""#!/bin/sh
set -eu
response_file=""
cleanup() {{
  if [ -n "${{response_file}}" ]; then
    rm -f -- "${{response_file}}"
  fi
}}
trap cleanup EXIT HUP INT TERM
response_file="$(mktemp "${{TMPDIR:-/tmp}}/multiverse-curl-response.XXXXXX")"
set +e
"{real_curl}" "$@" >"${{response_file}}"
curl_status=$?
set -e
cat -- "${{response_file}}" || true
exit "${{curl_status}}"
""",
            encoding="utf-8",
        )
        os.chmod(curl_wrapper, 0o755)

    return bin_dir


def render_multiverse_skill_md(
    rest_url: str,
    *,
    agent_file_root: Path | None,
    multiverse_root: Path | None = None,
    discovery_mode: str = "exact-tool",
) -> str:
    """Generate upstream MultiVerse SKILL.md with the per-case MULTIVERSE_AGENT_FILE_ROOT path."""
    add_multiverse_to_syspath(multiverse_root)
    from multiverse.harnesses.openclaw.generate_skills import generate_skill_md

    skill_md = generate_skill_md(rest_url, discovery_mode=discovery_mode)
    if agent_file_root is not None:
        skill_md = skill_md.replace(UPSTREAM_AGENT_FILE_ROOT_SENTINEL, str(agent_file_root))
    return skill_md


def _read_new_session_jsonl(
    sessions_dir: Path,
    seen_lines_by_file: dict[str, int],
) -> list[dict[str, Any]]:
    """Read newly appended JSONL entries across all session files (safe under file rotation)."""
    if not sessions_dir.is_dir():
        return []
    jsonl_files = sorted(sessions_dir.glob("*.jsonl"), key=lambda p: (p.stat().st_mtime, p.name))
    parsed: list[dict[str, Any]] = []
    for path in jsonl_files:
        key = path.name
        seen = seen_lines_by_file.get(key, 0)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) <= seen:
            continue
        for ln in lines[seen:]:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    parsed.append(obj)
            except json.JSONDecodeError:
                continue
        seen_lines_by_file[key] = len(lines)
    return parsed


def _count_session_assistant_messages(sessions_dir: Path) -> int:
    """Count total assistant LLM generations recorded across all session JSONL files."""
    if not sessions_dir.is_dir():
        return 0
    total = 0
    for path in sessions_dir.glob("*.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                entry = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
            if msg.get("role") == "assistant":
                total += 1
    return total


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

    if not calls and (fallback_response or usage_delta.get("input_tokens") or usage_delta.get("output_tokens")):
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


_OPENCLAW_MODEL_TERMINATION_MAP: dict[str, str] = {
    "context_overflow": "context_window",
    "context_window": "context_window",
    "output_length": "output_limit",
    "output_limit": "output_limit",
    "content_filter": "policy_block",
    "policy_block": "policy_block",
    "token_budget": "model_call_budget",
    "model_call_budget": "model_call_budget",
    "malformed_function_call": "malformed",
    "planning_only_retries_exhausted": "malformed",
    "reasoning_only_retries_exhausted": "malformed",
    "incomplete_assistant_turn": "malformed",
    "malformed": "malformed",
}

_OPENCLAW_SETUP_FAILURE_CODES = frozenset({"auth", "auth_permanent", "billing", "model_not_found"})
_OPENCLAW_RETRYABLE_UNRESOLVED_CODES = frozenset(
    {
        "provider_failure_unclassified",
        "fallback_unclassified",
        "gateway_exception_unclassified",
        "request_aborted_unclassified",
    }
)


def _resolve_openclaw_response_outcome(
    *,
    body: dict[str, Any],
    response_text: str,
    model_calls: list[NormalizedModelCall],
    gateway_log_tail: Any = None,
) -> TurnOutcome:
    """Resolve an HTTP 200 `/v1/chat/completions` body using OpenClaw's structured terminal envelope.

    When `openclaw_terminal` is present (requested via `X-Openclaw-Multiverse-Terminal: 1`):
    - `outcome == "success"` ALWAYS completes without scanning assistant prose for error keywords.
    - `outcome == "provider_failure"` raises `RuntimeError` (`setup_infra`) or `RetryableCaseError`
      (`transient_infra`) instead of silently scoring an empty `choices: []` turn as 0.0.
    - `outcome == "model_termination"` maps `code` to the upstream MultiVerse scored-0 reason.
    - `outcome in ("protocol_failure", "unresolved")` raises `RuntimeError` or `RetryableCaseError`.

    When `openclaw_terminal` is absent (legacy fallback), prose error/termination heuristics only
    run when `body` carries an explicit `error` object or `total_turn_tokens == 0`, never on normal
    completions with recorded token usage.
    """

    def _tail() -> str:
        if callable(gateway_log_tail):
            return str(gateway_log_tail() or "")
        return str(gateway_log_tail or "")

    terminal = body.get("openclaw_terminal")
    if isinstance(terminal, dict):
        outcome = str(terminal.get("outcome") or "").strip().lower()
        code = str(terminal.get("code") or "").strip()
        code_low = code.lower()
        disposition = str(terminal.get("disposition") or "").strip().lower()
        http_status_raw = terminal.get("http_status")
        http_status = http_status_raw if isinstance(http_status_raw, int) else None

        if outcome == "success":
            return TurnOutcome(
                response_text=response_text,
                model_calls=model_calls,
                termination_reason="completed",
                termination_error=None,
            )

        if outcome == "provider_failure":
            detail = (
                f"OpenClaw structured provider_failure (code={code or 'unknown'}, "
                f"disposition={disposition or 'unknown'}, provider={terminal.get('provider')}, "
                f"model={terminal.get('model')}, http_status={http_status})"
            )
            if disposition == "setup_infra" or code_low in _OPENCLAW_SETUP_FAILURE_CODES:
                raise RuntimeError(f"{detail} | gateway_log={_tail()}")
            raise RetryableCaseError(f"{detail} | gateway_log={_tail()}")

        if outcome == "model_termination":
            mapped = _OPENCLAW_MODEL_TERMINATION_MAP.get(code_low)
            if mapped is not None:
                detail = f"OpenClaw model_termination ({code})"
                if response_text.strip():
                    detail = f"{detail}: {response_text.strip()[:400]}"
                return TurnOutcome(
                    response_text=response_text,
                    model_calls=model_calls,
                    termination_reason=mapped,
                    termination_error=detail,
                )
            raise RuntimeError(
                f"OpenClaw unclassified model_termination (code={code or 'unknown'}) | gateway_log={_tail()}"
            )

        if outcome == "protocol_failure":
            raise RuntimeError(
                f"OpenClaw protocol_failure (code={code or 'unknown'}) | gateway_log={_tail()}"
            )

        # `unresolved` or unknown outcome: never silently score 0.0 as completed.
        err_class = classify_harness_error(code, status_code=http_status)
        if err_class == "setup_infra":
            raise RuntimeError(
                f"OpenClaw unresolved setup error (outcome={outcome or 'unknown'}, code={code}) "
                f"| gateway_log={_tail()}"
            )
        if err_class == "transient_infra" or code_low in _OPENCLAW_RETRYABLE_UNRESOLVED_CODES:
            raise RetryableCaseError(
                f"OpenClaw transient unresolved failure (outcome={outcome or 'unknown'}, code={code}) "
                f"| gateway_log={_tail()}"
            )
        raise RuntimeError(
            f"OpenClaw unresolved terminal outcome (outcome={outcome or 'unknown'}, code={code}) "
            f"| gateway_log={_tail()}"
        )

    # Legacy fallback when `openclaw_terminal` is absent.
    error_payload = body.get("error")
    if error_payload is not None:
        err_msg = (
            str(error_payload.get("message") or error_payload.get("code") or error_payload)
            if isinstance(error_payload, dict)
            else str(error_payload)
        )
        raw_status = error_payload.get("status") if isinstance(error_payload, dict) else None
        status_code = raw_status if isinstance(raw_status, int) else None
        err_class = classify_harness_error(err_msg, status_code=status_code)
        if err_class == "transient_infra":
            raise RetryableCaseError(f"OpenClaw gateway error payload: {err_msg[:400]} | gateway_log={_tail()}")
        if err_class == "scoreable_model":
            return TurnOutcome(
                response_text=response_text,
                model_calls=model_calls,
                termination_reason=scoreable_termination_reason(err_msg) or "malformed",
                termination_error=err_msg[:600],
            )
        raise RuntimeError(f"OpenClaw gateway error payload: {err_msg[:400]} | gateway_log={_tail()}")

    total_turn_tokens = sum(c.input_tokens + c.output_tokens for c in model_calls)
    if total_turn_tokens == 0 and response_text.strip():
        low = response_text.lower()
        err_class = classify_harness_error(response_text)
        if err_class == "setup_infra":
            raise RuntimeError(f"OpenClaw provider setup/auth error: {response_text[:400]} | gateway_log={_tail()}")
        if err_class == "transient_infra" or any(
            marker in low for marker in ("llm request failed:", "network connection error")
        ):
            raise RetryableCaseError(
                f"OpenClaw gateway surfaced transient provider error with 0 tokens: "
                f"{response_text[:400]} | gateway_log={_tail()}"
            )
        if len(response_text) < 600:
            scoreable = scoreable_termination_reason(response_text)
            if scoreable is not None:
                return TurnOutcome(
                    response_text=response_text,
                    model_calls=model_calls,
                    termination_reason=scoreable,
                    termination_error=response_text,
                )

    return TurnOutcome(
        response_text=response_text,
        model_calls=model_calls,
        termination_reason="completed",
        termination_error=None,
    )


class OpenClawCandidateSession:
    """Persistent per-case OpenClaw native Node gateway with Option A restricted POSIX exec sandbox."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        rest_url: str,
        system_prompt: str,
        model: ModelSelection,
        multiverse_root: Path | None = None,
        agent_file_root: Path | None = None,
        startup_timeout: float = 90.0,
        turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS,
    ) -> None:
        self.candidate_root = candidate_root
        self.rest_url = rest_url
        self.system_prompt = system_prompt
        self.model = model
        self.multiverse_root = multiverse_root
        self.agent_file_root = agent_file_root
        self.startup_timeout = startup_timeout
        self.turn_timeout_seconds = turn_timeout_seconds
        self.remaining_model_calls: int = MAX_MODEL_CALLS_ALLOWED

        self.port: int = 0
        self._token: str = ""
        self._session_key: str = f"agent:main:mv-{uuid.uuid4().hex[:12]}"
        self._session_id: str = str(uuid.uuid4())
        self._seen_jsonl_lines_by_file: dict[str, int] = {}
        self._last_usage_totals: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "compaction_calls": 0,
        }
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._state_dir: Path | None = None
        self._log_path: Path | None = None
        self._log_fh: Any = None
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def _sessions_dir(self) -> Path:
        return (self._state_dir / "agents" / "main" / "sessions") if self._state_dir else Path()

    def _build_openclaw_config(self, workspace: Path) -> dict[str, Any]:
        caps = resolve_model_capabilities(self.model, self.multiverse_root)
        provider_id = self.model.provider
        # Native provider URLs & APIs matching Beaker's `provider_proxy.py`:
        # - openai -> /v1/responses
        # - anthropic -> /v1/messages
        # - google -> /v1beta/models/<m>:generateContent / :streamGenerateContent
        # - openrouter -> /api/v1/chat/completions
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
                    "reasoning": bool(caps.supports_thinking),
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
                    "thinkingDefault": "high" if caps.supports_thinking else "off",
                    "timeoutSeconds": int(self.turn_timeout_seconds),
                    "contextTokens": caps.context_window,
                    "skills": ["multiverse"],
                    "heartbeat": {"every": "0m"},
                    "llm": {"idleTimeoutSeconds": LLM_CALL_TIMEOUT_SECONDS},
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
                    "host": "gateway",
                    "security": "full",
                    "ask": "off",
                },
            },
        }

    async def start(self) -> None:
        self.port = _allocate_free_port()
        self._token = secrets.token_hex(16)
        self._temp_dir = tempfile.TemporaryDirectory(prefix="openclaw-mv-case-")
        run_dir = Path(self._temp_dir.name)
        home_dir = run_dir / "home"
        self._state_dir = home_dir / ".openclaw"
        workspace = run_dir / "workspace"
        skill_dir = workspace / "skills" / "multiverse"
        exec_home = run_dir / "exec-home"
        exec_tmp = run_dir / "exec-tmp"
        restricted_bin = build_restricted_bin_dir(run_dir / "restricted-bin")
        for d in (skill_dir, self._state_dir, exec_home, exec_tmp):
            d.mkdir(parents=True, exist_ok=True)

        # Generate the exact MultiVerse discover -> inspect -> call REST skill, aligned with
        # this case's isolated MULTIVERSE_AGENT_FILE_ROOT for file uploads.
        skill_md = render_multiverse_skill_md(
            self.rest_url,
            agent_file_root=self.agent_file_root,
            multiverse_root=self.multiverse_root,
            discovery_mode="exact-tool",
        )
        (skill_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")

        config_path = self._state_dir / "openclaw.json"
        config_path.write_text(
            json.dumps(self._build_openclaw_config(workspace), indent=2),
            encoding="utf-8",
        )

        # Build real upstream-compatible MULTIVERSE_MODEL_POLICY (never the unit-test probe fixture).
        policy_text = multiverse_model_policy_json(
            self.model,
            self.multiverse_root,
            harness="openclaw",
            thinking_level="high",
        )

        env = dict(os.environ)
        env["HOME"] = str(home_dir)
        env["OPENCLAW_STATE_DIR"] = str(self._state_dir)
        env["OPENCLAW_CONFIG_PATH"] = str(config_path)
        env["OPENCLAW_DISABLE_BONJOUR"] = "1"
        env["OPENCLAW_SKIP_CHANNELS"] = "1"
        env["OPENCLAW_EXEC_IGNORE_ESCALATION_PARAMS"] = "1"
        # Option A single-container sandbox enforcement (no python/node/interpreters, scrubbed env).
        env["OPENCLAW_MULTIVERSE_RESTRICTED_EXEC"] = "1"
        env["OPENCLAW_MULTIVERSE_RESTRICTED_PATH"] = str(restricted_bin)
        env["OPENCLAW_MULTIVERSE_EXEC_HOME"] = str(exec_home)
        env["OPENCLAW_MULTIVERSE_EXEC_TMPDIR"] = str(exec_tmp)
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
                "x-openclaw-multiverse-terminal": "1",
                "x-openclaw-multiverse-session-id": self._session_id,
            },
            timeout=httpx.Timeout(self.turn_timeout_seconds + 15.0, connect=10.0),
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
                    "input_tokens": int(data.get("input", data.get("inputTokens", data.get("input_tokens", 0))) or 0),
                    "output_tokens": int(
                        data.get("output", data.get("outputTokens", data.get("output_tokens", 0))) or 0
                    ),
                    "compaction_calls": int(data.get("compactionModelCalls", 0) or 0),
                }
        except Exception:  # noqa: BLE001
            pass
        return dict(self._last_usage_totals)

    async def _abort_in_flight(self) -> None:
        if self._client is None:
            return
        try:
            await self._client.post("/budget/abort", timeout=5.0)
        except Exception:  # noqa: BLE001
            pass

    def _collect_turn_model_calls(
        self,
        *,
        fallback_response: str,
        usage_delta: dict[str, int],
    ) -> list[NormalizedModelCall]:
        entries = _read_new_session_jsonl(self._sessions_dir, self._seen_jsonl_lines_by_file)
        return _extract_openclaw_calls(
            entries,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
            fallback_response=fallback_response,
            usage_delta=usage_delta,
        )

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        assert self._client is not None
        # Upstream MultiVerse invariant (`openclaw/runtime.py:461-477`): OpenClaw folds system-role
        # messages into run-scoped `extraSystemPrompt` (NOT session-persisted), so the MultiVerse
        # system prompt & developer instructions MUST ride on EVERY turn.
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_message})

        baseline_assistant_calls = _count_session_assistant_messages(self._sessions_dir)
        baseline_compaction_calls = self._last_usage_totals.get("compaction_calls", 0)

        async def _poll_turn_calls() -> int:
            usage = await self._poll_budget_usage()
            assistant_delta = max(0, _count_session_assistant_messages(self._sessions_dir) - baseline_assistant_calls)
            compaction_delta = max(0, usage.get("compaction_calls", 0) - baseline_compaction_calls)
            return assistant_delta + compaction_delta

        body: dict[str, Any] = {}
        request_exc: Exception | None = None
        async with AsyncModelCallWatchdog(
            label="openclaw",
            poll_calls=_poll_turn_calls,
            abort=self._abort_in_flight,
            max_model_calls=self.remaining_model_calls,
            turn_timeout_seconds=self.turn_timeout_seconds,
            poll_interval_seconds=1.0,
        ) as wd:
            try:
                resp = await self._client.post(
                    "/v1/chat/completions",
                    json={"model": "openclaw/default", "messages": messages},
                    timeout=self.turn_timeout_seconds + 15.0,
                )
            except Exception as exc:  # noqa: BLE001
                request_exc = exc
                resp = None

        usage_now = await self._poll_budget_usage()
        usage_delta = {
            k: max(0, usage_now.get(k, 0) - self._last_usage_totals.get(k, 0))
            for k in ("input_tokens", "output_tokens")
        }
        self._last_usage_totals = usage_now

        # Watchdog trip (320-call cap or 900s turn deadline) always wins over abort-induced HTTP errors.
        if wd.tripped:
            partial_calls = self._collect_turn_model_calls(fallback_response="", usage_delta=usage_delta)
            if wd.tripped_reason == "model_call_budget":
                return TurnOutcome.budget_exceeded(
                    wd.tripped_error or "OpenClaw model-call budget exceeded",
                    model_calls=partial_calls,
                )
            return TurnOutcome.timeout(
                wd.tripped_error or f"OpenClaw turn exceeded {self.turn_timeout_seconds:.0f}s timeout",
                model_calls=partial_calls,
            )

        if request_exc is not None:
            if isinstance(request_exc, httpx.TimeoutException):
                partial_calls = self._collect_turn_model_calls(fallback_response="", usage_delta=usage_delta)
                return TurnOutcome.timeout(
                    f"OpenClaw turn timed out after {self.turn_timeout_seconds:.0f}s: {request_exc}",
                    model_calls=partial_calls,
                )
            if isinstance(request_exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError)):
                tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                raise RetryableCaseError(f"OpenClaw transient HTTP transport error: {request_exc} | log={tail}") from request_exc
            if classify_harness_error(str(request_exc)) == "transient_infra":
                raise RetryableCaseError(f"OpenClaw transient error: {request_exc}") from request_exc
            raise RuntimeError(f"OpenClaw HTTP error: {request_exc}") from request_exc

        assert resp is not None
        if resp.status_code >= 400:
            err_text = resp.text[:600]
            tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
            err_class = classify_harness_error(err_text, status_code=resp.status_code)
            if err_class == "transient_infra":
                raise RetryableCaseError(
                    f"OpenClaw gateway transient HTTP {resp.status_code}: {err_text} | gateway_log={tail}"
                )
            if err_class == "scoreable_model":
                reason = scoreable_termination_reason(err_text) or "context_window"
                partial_calls = self._collect_turn_model_calls(fallback_response="", usage_delta=usage_delta)
                return TurnOutcome(
                    response_text="",
                    model_calls=partial_calls,
                    termination_reason=reason,
                    termination_error=err_text,
                )
            raise RuntimeError(f"OpenClaw HTTP {resp.status_code}: {err_text} | gateway_log={tail}")

        body = resp.json()
        choices = body.get("choices") or []
        response_text = ""
        if choices and isinstance(choices[0], dict):
            response_text = str((choices[0].get("message") or {}).get("content") or "")

        model_calls = self._collect_turn_model_calls(
            fallback_response=response_text,
            usage_delta=usage_delta,
        )

        return _resolve_openclaw_response_outcome(
            body=body,
            response_text=response_text,
            model_calls=model_calls,
            gateway_log_tail=lambda: log_tail(self._log_path, max_bytes=1200) if self._log_path else "",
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
