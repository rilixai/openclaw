"""Unit tests for OpenClaw MultiVerse v1.1.0 Beaker integration and Option A sandbox parity."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import yaml
import beaker.tracing as beaker_tracing
from beaker import CaseResult, RetryableCaseError
from beaker.sdk.integration import (
    PinnedDatasetInfo,
    RolloutRuntime,
    SetupRuntime,
    validate_integration,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".beaker"))

import beaker_integration  # noqa: E402
from beaker_multiverse.data import MultiVerseCaseInput, MultiVerseExpected, MultiVerseRow  # noqa: E402
from beaker_multiverse.models import DEFAULT_MODEL, ModelSelection, parse_model_spec  # noqa: E402
from openclaw_runner import (  # noqa: E402
    OpenClawCandidateSession,
    _read_new_session_jsonl,
    build_restricted_bin_dir,
    render_multiverse_skill_md,
)


def test_beaker_yaml_model_defaults_and_apt_install():
    cfg = yaml.safe_load((REPO_ROOT / ".beaker" / "beaker.yaml").read_text(encoding="utf-8"))
    extra = cfg["config_defaults"]["extra"]
    assert extra["agent_model"] == "openai:gpt-6-luna"
    assert extra["user_simulator_model"] == "google:gemini-3.6-flash"
    assert extra["verifier_votes"] == 1

    integ = cfg["integrations"]["openclaw-multiverse"]
    assert integ["scorer_model"] == "google:gemini-3.1-pro-preview"
    assert set(integ["apt_install"]) >= {"curl", "jq", "gawk"}


def test_targets_allowlist_seals_eval_and_sandbox_seams_and_fits_limits():
    targets = beaker_integration.OPENCLAW_EDITABLE_TARGETS
    assert "src/gateway/openai-http.ts" not in targets
    assert "skills" not in targets
    assert not any(t.startswith("skills/") for t in targets)
    assert not any(t.startswith("src/gateway") for t in targets)
    assert not any(t.startswith("src/infra") for t in targets)
    assert not any(t.startswith("src/process") for t in targets)
    assert "src/agents/budget-state.ts" not in targets
    assert "src/agents/exec-sandbox-lockdown.ts" not in targets
    assert "src/agents/bash-tools.exec.ts" not in targets
    assert "src/agents/bash-tools.exec-runtime.ts" not in targets
    assert "src/agents/system-prompt.ts" in targets
    assert "src/agents/pi-embedded-runner" in targets

    total_files = 0
    for rel in targets:
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing target path: {rel}"
        if p.is_dir():
            total_files += sum(1 for f in p.rglob("*") if f.is_file())
        else:
            total_files += 1
    assert 100 <= total_files < 1500, f"Unexpected target file count: {total_files}"

    # Repo must have zero symlinks (required for Beaker GitHub archive build).
    symlinks = [p for p in REPO_ROOT.rglob("*") if p.is_symlink() and ".git" not in p.parts and ".venv" not in p.parts]
    assert symlinks == [], f"Unexpected symlinks in repo: {symlinks[:10]}"


def test_restricted_bin_dir_blocks_interpreters_and_spools_curl(tmp_path: Path):
    bin_dir = build_restricted_bin_dir(tmp_path / "restricted-bin")
    entries = {p.name for p in bin_dir.iterdir()}

    # Core POSIX tools + spooling curl present
    assert "bash" in entries or "sh" in entries
    assert "curl" in entries
    assert "sed" in entries
    assert "grep" in entries

    # Blocked interpreters & chmod strictly absent
    for forbidden in ("python", "python3", "node", "nodejs", "npm", "npx", "pnpm", "bun", "uv", "perl", "ruby", "chmod"):
        assert forbidden not in entries

    # Verify curl wrapper script is executable and spools responses
    curl_script = (bin_dir / "curl").read_text(encoding="utf-8")
    assert "multiverse-curl-response" in curl_script
    assert os.access(bin_dir / "curl", os.X_OK)


def test_render_multiverse_skill_md_uses_per_case_agent_file_root(tmp_path: Path):
    case_files = tmp_path / "mv-srv-case123" / "agent_files"
    fake_mv = tmp_path / "mv"
    gen_dir = fake_mv / "multiverse" / "harnesses" / "openclaw"
    gen_dir.mkdir(parents=True)
    (fake_mv / "multiverse" / "__init__.py").write_text("", encoding="utf-8")
    (fake_mv / "multiverse" / "harnesses" / "__init__.py").write_text("", encoding="utf-8")
    (gen_dir / "__init__.py").write_text("", encoding="utf-8")
    (gen_dir / "generate_skills.py").write_text(
        'def generate_skill_md(url, discovery_mode="exact-tool"):\n'
        '    return f"URL={url}\\nUpload from /tmp/multiverse-agent-files/report.txt"\n',
        encoding="utf-8",
    )

    with patch("openclaw_runner.add_multiverse_to_syspath", side_effect=lambda root=None: sys.path.insert(0, str(fake_mv))):
        # Clear any previously cached module to force loading our stub
        for mod in list(sys.modules):
            if mod == "multiverse" or mod.startswith("multiverse."):
                sys.modules.pop(mod, None)
        rendered = render_multiverse_skill_md(
            "http://127.0.0.1:9999",
            agent_file_root=case_files,
            multiverse_root=fake_mv,
        )

    assert "/tmp/multiverse-agent-files" not in rendered
    assert f"{case_files}/report.txt" in rendered


@pytest.mark.parametrize(
    ("spec", "expected_api", "expected_base", "expected_ctx", "expected_out"),
    [
        ("openai:gpt-6-luna", "openai-responses", "https://api.openai.com/v1", 1_050_000, 128_000),
        ("anthropic:claude-opus-5-5", "anthropic-messages", "https://api.anthropic.com", 1_000_000, 128_000),
        ("google:gemini-3.6-flash", "google-generative-ai", "https://generativelanguage.googleapis.com/v1beta", 1_048_576, 65_536),
        ("openrouter:deepseek/deepseek-v4.1-flash", "openai-completions", "https://openrouter.ai/api/v1", 1_000_000, 131_072),
    ],
)
def test_openclaw_config_multi_provider_and_context_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: str,
    expected_api: str,
    expected_base: str,
    expected_ctx: int,
    expected_out: int,
):
    for k in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(k, raising=False)

    sel = parse_model_spec(spec)
    session = OpenClawCandidateSession(
        candidate_root=REPO_ROOT,
        rest_url="http://127.0.0.1:7000",
        system_prompt="SYS",
        model=sel,
    )
    cfg = session._build_openclaw_config(tmp_path)
    prov = cfg["models"]["providers"][sel.provider]
    assert prov["api"] == expected_api
    assert prov["baseUrl"] == expected_base
    assert prov["request"]["allowPrivateNetwork"] is True
    assert prov["models"][0]["contextWindow"] == expected_ctx
    assert prov["models"][0]["maxTokens"] == expected_out
    assert cfg["agents"]["defaults"]["contextTokens"] == expected_ctx
    assert cfg["agents"]["defaults"]["thinkingDefault"] == "high"
    assert cfg["tools"]["exec"]["host"] == "gateway"


@pytest.mark.asyncio
async def test_send_turn_sends_system_prompt_on_every_turn_and_handles_errors(tmp_path: Path):
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/budget/usage":
            return httpx.Response(200, json={"input": 100, "output": 50, "compactionModelCalls": 0})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"reply-{len(seen_payloads)}"}}]},
            )
        return httpx.Response(404)

    session = OpenClawCandidateSession(
        candidate_root=REPO_ROOT,
        rest_url="http://127.0.0.1:7000",
        system_prompt="BENCHMARK_SYSTEM_AND_DI",
        model=ModelSelection("openai", "gpt-6-luna"),
    )
    session._state_dir = tmp_path
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:18000", transport=httpx.MockTransport(handler))
    try:
        out0 = await session.send_turn("first user message", turn_index=0)
        out1 = await session.send_turn("second user message", turn_index=1)
        out2 = await session.send_turn("third user message", turn_index=2)
    finally:
        await session._client.aclose()

    assert out0.response_text == "reply-1"
    assert out1.response_text == "reply-2"
    assert out2.response_text == "reply-3"
    # Critical regression check: system prompt MUST ride on turn 0, turn 1, AND turn 2!
    for idx, payload in enumerate(seen_payloads):
        roles = [m["role"] for m in payload["messages"]]
        assert roles == ["system", "user"], f"Turn {idx} dropped system prompt: {roles}"
        assert payload["messages"][0]["content"] == "BENCHMARK_SYSTEM_AND_DI"


@pytest.mark.asyncio
async def test_send_turn_watchdog_budget_exceeded_returns_scored_zero_and_aborts(tmp_path: Path):
    aborted = False
    sessions_dir = tmp_path / "agents" / "main" / "sessions"
    sessions_dir.mkdir(parents=True)
    # Write 4 assistant entries exceeding remaining_model_calls=2
    (sessions_dir / "s1.jsonl").write_text(
        "\n".join(json.dumps({"role": "assistant", "content": [{"type": "text", "text": f"step {i}"}]}) for i in range(4))
        + "\n",
        encoding="utf-8",
    )

    async def slow_post(*args: Any, **kwargs: Any) -> httpx.Response:
        await asyncio.sleep(0.3)
        raise httpx.RemoteProtocolError("aborted by /budget/abort")

    async def fake_get(path: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json={"input": 10, "output": 10, "compactionModelCalls": 5})

    async def fake_abort() -> None:
        nonlocal aborted
        aborted = True

    session = OpenClawCandidateSession(
        candidate_root=REPO_ROOT,
        rest_url="http://127.0.0.1:7000",
        system_prompt="SYS",
        model=ModelSelection("openai", "gpt-6-luna"),
        turn_timeout_seconds=10.0,
    )
    session._state_dir = tmp_path
    session.remaining_model_calls = 2
    session._client = AsyncMock()
    session._client.post = AsyncMock(side_effect=slow_post)
    session._client.get = AsyncMock(side_effect=fake_get)
    session._abort_in_flight = fake_abort  # type: ignore[method-assign]

    with patch("beaker_multiverse.errors.AsyncModelCallWatchdog.__init__", wraps=None) as _:
        pass

    # Speed up watchdog polling for test
    orig_watchdog = __import__("openclaw_runner").AsyncModelCallWatchdog

    def fast_watchdog(*args: Any, **kwargs: Any) -> Any:
        kwargs["poll_interval_seconds"] = 0.01
        return orig_watchdog(*args, **kwargs)

    with patch("openclaw_runner.AsyncModelCallWatchdog", side_effect=fast_watchdog):
        outcome = await session.send_turn("loop forever", turn_index=0)

    assert aborted is True
    assert outcome.termination_reason == "model_call_budget"


@pytest.mark.asyncio
async def test_send_turn_timeout_is_scored_zero_not_retryable_and_502_is_retryable(tmp_path: Path):
    session = OpenClawCandidateSession(
        candidate_root=REPO_ROOT,
        rest_url="http://127.0.0.1:7000",
        system_prompt="SYS",
        model=ModelSelection("openai", "gpt-6-luna"),
        turn_timeout_seconds=5.0,
    )
    session._state_dir = tmp_path

    # 1. Timeout -> TurnOutcome.timeout (scored 0, NOT RetryableCaseError)
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            raise httpx.ReadTimeout("timed out waiting for turn")
        return httpx.Response(200, json={"input": 0, "output": 0, "compactionModelCalls": 0})

    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:18000", transport=httpx.MockTransport(timeout_handler))
    try:
        outcome = await session.send_turn("hang", turn_index=0)
    finally:
        await session._client.aclose()
    assert outcome.termination_reason == "turn_timeout"

    # 2. HTTP 502 -> RetryableCaseError
    def err502_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json={"input": 0, "output": 0, "compactionModelCalls": 0})

    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:18000", transport=httpx.MockTransport(err502_handler))
    try:
        with pytest.raises(RetryableCaseError):
            await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()


@pytest.mark.asyncio
async def test_send_turn_structured_openclaw_terminal_envelopes(tmp_path: Path):
    """Verify openclaw_terminal structured outcomes + no false zeroing on normal short answers."""
    session = OpenClawCandidateSession(
        candidate_root=REPO_ROOT,
        rest_url="http://127.0.0.1:7000",
        system_prompt="SYS",
        model=ModelSelection("openai", "gpt-6-luna"),
    )
    session._state_dir = tmp_path
    # Session ID must be a valid UUIDv4 matching openai-http.ts SESSION_ID_RE
    assert re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        session._session_id,
        flags=re.I,
    )

    def _run_with_body(body: dict[str, Any], *, usage_tokens: tuple[int, int] = (0, 0)):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/budget/usage":
                return httpx.Response(
                    200,
                    json={"input": usage_tokens[0], "output": usage_tokens[1], "compactionModelCalls": 0},
                )
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(200, json=body)
            return httpx.Response(404)

        session._last_usage_totals = {"input_tokens": 0, "output_tokens": 0, "compaction_calls": 0}
        return httpx.AsyncClient(base_url="http://127.0.0.1:18000", transport=httpx.MockTransport(handler))

    # 1. Transient provider_failure with choices: [] MUST raise RetryableCaseError (not score 0!)
    session._client = _run_with_body(
        {
            "choices": [],
            "openclaw_terminal": {
                "version": 1,
                "outcome": "provider_failure",
                "code": "rate_limit",
                "disposition": "transient_infra",
                "provider": "openai",
                "model": "gpt-6-luna",
                "http_status": 429,
                "session_id": session._session_id,
                "stop_reason": "error",
            },
        }
    )
    try:
        with pytest.raises(RetryableCaseError):
            await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()

    # 2. Setup provider_failure with choices: [] MUST raise RuntimeError (NOT RetryableCaseError!)
    session._client = _run_with_body(
        {
            "choices": [],
            "openclaw_terminal": {
                "version": 1,
                "outcome": "provider_failure",
                "code": "auth",
                "disposition": "setup_infra",
                "provider": "openai",
                "model": "gpt-6-luna",
                "http_status": 401,
                "session_id": session._session_id,
                "stop_reason": "error",
            },
        }
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await session.send_turn("hi", turn_index=0)
        assert not isinstance(exc_info.value, RetryableCaseError)
    finally:
        await session._client.aclose()

    # 3. model_termination with choices: [] maps to scored-0 TurnOutcome
    for code, expected_reason in (
        ("context_overflow", "context_window"),
        ("output_length", "output_limit"),
        ("content_filter", "policy_block"),
        ("token_budget", "model_call_budget"),
        ("malformed_function_call", "malformed"),
        ("planning_only_retries_exhausted", "malformed"),
        ("incomplete_assistant_turn", "malformed"),
    ):
        session._client = _run_with_body(
            {
                "choices": [],
                "openclaw_terminal": {
                    "version": 1,
                    "outcome": "model_termination",
                    "code": code,
                    "session_id": session._session_id,
                    "stop_reason": None,
                },
            }
        )
        try:
            out = await session.send_turn("hi", turn_index=0)
        finally:
            await session._client.aclose()
        assert out.termination_reason == expected_reason, f"Failed mapping for {code}"

    # 4. Success outcome with short final answers mentioning "request blocked" / "safety filter" / "token limit"
    # MUST stay completed and NEVER be falsely zeroed!
    for phrase in (
        "Done! Your request blocked by the firewall has been resolved.",
        "I updated the safety filter settings as requested.",
        "The API token limit has been raised to 1000/min.",
    ):
        session._client = _run_with_body(
            {
                "choices": [{"message": {"role": "assistant", "content": phrase}}],
                "openclaw_terminal": {
                    "version": 1,
                    "outcome": "success",
                    "code": "completed",
                    "session_id": session._session_id,
                    "stop_reason": "end_turn",
                },
            },
            usage_tokens=(500, 40),
        )
        try:
            out = await session.send_turn("hi", turn_index=0)
        finally:
            await session._client.aclose()
        assert out.termination_reason == "completed"
        assert out.response_text == phrase

    # 5. Legacy fallback (no openclaw_terminal): normal completion with tokens > 0 MUST NOT be zeroed
    session._client = _run_with_body(
        {"choices": [{"message": {"role": "assistant", "content": "Updated safety filter and token limit."}}]},
        usage_tokens=(300, 20),
    )
    try:
        out = await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()
    assert out.termination_reason == "completed"

    # 6. Legacy fallback with 0 tokens + context overflow error text -> scored-0 context_window
    session._client = _run_with_body(
        {"choices": [{"message": {"role": "assistant", "content": "Error: maximum context length exceeded"}}]},
        usage_tokens=(0, 0),
    )
    try:
        out = await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()
    assert out.termination_reason == "context_window"

    # 7. protocol_failure -> RuntimeError; unresolved gateway exception -> RetryableCaseError
    session._client = _run_with_body(
        {
            "choices": [],
            "openclaw_terminal": {
                "version": 1,
                "outcome": "protocol_failure",
                "code": "session_id_mismatch",
                "session_id": None,
                "stop_reason": None,
            },
        }
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await session.send_turn("hi", turn_index=0)
        assert not isinstance(exc_info.value, RetryableCaseError)
    finally:
        await session._client.aclose()

    session._client = _run_with_body(
        {
            "choices": [],
            "openclaw_terminal": {
                "version": 1,
                "outcome": "unresolved",
                "code": "gateway_exception_unclassified",
                "session_id": session._session_id,
                "stop_reason": "error",
            },
        }
    )
    try:
        with pytest.raises(RetryableCaseError):
            await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()


def test_session_jsonl_reader_handles_multiple_rotated_files(tmp_path: Path):
    seen: dict[str, int] = {}
    (tmp_path / "a.jsonl").write_text('{"role":"assistant","content":"1"}\n', encoding="utf-8")
    first = _read_new_session_jsonl(tmp_path, seen)
    assert len(first) == 1
    # Rotate to a second file while appending to first
    (tmp_path / "b.jsonl").write_text('{"role":"assistant","content":"2"}\n', encoding="utf-8")
    second = _read_new_session_jsonl(tmp_path, seen)
    assert len(second) == 1
    assert second[0]["content"] == "2"


def test_ts_restricted_exec_sandbox_blocks_interpreters_and_secrets_allows_curl_jq(tmp_path: Path):
    """Execute the actual TypeScript sandbox module under Node 24 to verify enforcement."""
    script_file = tmp_path / "evil.sh"
    script_file.write_text("#!/bin/sh\n/usr/bin/python3 -c 'print(1)'\n", encoding="utf-8")

    allowed_cmds = [
        'curl -s http://127.0.0.1:7018/discover | jq -r ".toolsets[]"',
        'curl -s -X POST http://127.0.0.1:7018/gridwell_mail/send -H "Content-Type: application/json" -d \'{"body":"Please migrate from python3 to node 24"}\'',
        'printf "%s\\n" "report" > /tmp/case-files/report.txt && cat /tmp/case-files/report.txt | grep -i report | wc -l',
        'curl -s http://127.0.0.1:7018/contacts/list | awk -F, "{print $1}" | head -n 5',
        # Quoted heredoc with URLs, paths, dates, and interpreter names as literal file data
        "cat << 'EOF' > /tmp/case-files/report.txt\n"
        "https://example.com/v1/items\n"
        "/path/to/some/file\n"
        "04/12/2026\n"
        "node v24 migration notes\n"
        "python 3.12 summary\n"
        "go live checklist\n"
        "`node -v`\n"
        "$(/usr/bin/python3 -c 'print(1)')\n"
        "EOF",
        # Tab-stripped quoted heredoc
        "cat <<-'EOF' > /tmp/case-files/report.txt\n"
        "\thttps://example.com\n"
        "\t/usr/local/bin/custom\n"
        "\t04/12/2026\n"
        "\tEOF",
        # Backslash-quoted heredoc
        "cat << \\EOF > /tmp/case-files/report.txt\nnode v24\npython 3.12\nEOF",
        # Unquoted heredoc with benign literal data (no command substitutions)
        "cat << EOF > /tmp/case-files/report.txt\n"
        "https://example.com/status\n"
        "/var/log/app.log\n"
        "04/12/2026\n"
        "node summary\n"
        "python notes\n"
        "go live\n"
        "EOF",
        # Shell loops whose loop variable name happens to match a blocked binary
        'for node in a b; do echo "$node"; done',
        'for go in 1 2; do printf "%s\\n" "$go"; done',
        'select python in a b; do echo "$python"; done',
        'for node do echo "$node"; done',
        # Case statement, arithmetic division, comment line, and leading input redirection
        'case /path/to/file in\n  *) echo ok ;;\nesac',
        'i=$((10/2)); echo "$i"',
        '#/usr/bin/python3 comment\necho ok',
        '< /tmp/case-files/in.txt cat',
    ]
    blocked_cmds = [
        "python3 -c 'print(1)'",
        "python -c 'import os'",
        "/usr/bin/python3 -c 'print(1)'",
        "/usr/bin/python3.12 script.py",
        "node -e 'console.log(1)'",
        "/usr/local/bin/node -e '1'",
        "env python3 -c '1'",
        "command -p python3 -c '1'",
        "timeout 10 /usr/bin/python3 -c '1'",
        "echo hi | xargs python3 -c",
        "bash -c 'python3 -c 1'",
        "sh -c '/usr/local/bin/node -v'",
        "echo $(/usr/bin/python3 -c 'print(1)')",
        "echo `node -v`",
        "PATH=/usr/bin:/bin curl http://127.0.0.1:7018/discover",
        "export PATH=/usr/bin:$PATH && curl -s http://127.0.0.1:7018/discover",
        "env PATH=/usr/bin python3 -V",
        "uv run python -c 1",
        "bun -e '1'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
        "/proc/self/exe -e '1'",
        'awk \'BEGIN { system("/usr/bin/python3 -c 1") }\'',
        f"bash {script_file}",
        f"source {script_file}",
        # Unquoted heredocs with command substitutions (including after an apostrophe)
        "cat << EOF > /tmp/case-files/out.txt\nit's $(/usr/bin/python3 -c 'print(1)')\nEOF",
        "cat <<-EOF\nversion: `node -v`\n\tEOF",
        # Quoted heredocs executed by a shell interpreter
        "bash << 'EOF'\n/usr/bin/python3 -c 'print(1)'\nEOF",
        "cat << 'EOF' | sh\nnode -e 'console.log(1)'\nEOF",
        "cat << 'EOF' | env -i bash\n/usr/bin/python3 -c 'print(1)'\nEOF",
        # Command chained on same line as heredoc
        "cat << 'EOF' > /tmp/case-files/a; python3 -c 1\nhello\nEOF",
        # Loop body or word-list command substitution invoking blocked interpreter
        "for x in a; do python3 -c 1; done",
        "for node do /usr/bin/node -v; done",
        'for x in $(python3 -c "print(1)"); do echo "$x"; done',
        "echo $(( $(python3 -c 'print(1)') + 1 ))",
    ]

    node_test = f"""
import assert from "node:assert/strict";
import {{
  validateRestrictedExecCommand,
  buildRestrictedExecEnv,
  isRestrictedLocalExecEnabled,
}} from {json.dumps(str(REPO_ROOT / "src/infra/multiverse-exec-sandbox.ts"))};

const allowed = {json.dumps(allowed_cmds)};
for (const cmd of allowed) {{
  validateRestrictedExecCommand(cmd);
}}

const blocked = {json.dumps(blocked_cmds)};
for (const cmd of blocked) {{
  assert.throws(() => validateRestrictedExecCommand(cmd), /MultiVerse sandbox/, `Expected blocked: ${{cmd}}`);
}}

const fakeHostEnv = {{
  OPENCLAW_MULTIVERSE_RESTRICTED_EXEC: "1",
  OPENCLAW_MULTIVERSE_RESTRICTED_PATH: "/tmp/restricted-bin",
  OPENCLAW_MULTIVERSE_EXEC_HOME: "/tmp/exec-home",
  OPENCLAW_MULTIVERSE_EXEC_TMPDIR: "/tmp/exec-tmp",
  OPENAI_API_KEY: "sk-secret",
  GEMINI_API_KEY: "AIza-secret",
  ANTHROPIC_API_KEY: "sk-ant-secret",
  AWS_SECRET_ACCESS_KEY: "aws-secret",
  BEAKER_TOKEN: "beaker-secret",
  PATH: "/usr/local/bin:/usr/bin:/bin",
}};
assert.equal(isRestrictedLocalExecEnabled(fakeHostEnv), true);
const scrubbed = buildRestrictedExecEnv(fakeHostEnv);
assert.equal(scrubbed.PATH, "/tmp/restricted-bin");
assert.equal(scrubbed.HOME, "/tmp/exec-home");
assert.equal(scrubbed.TMPDIR, "/tmp/exec-tmp");
assert.equal(scrubbed.USER, "sandbox");
for (const secret of ["OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "BEAKER_TOKEN"]) {{
  assert.equal(scrubbed[secret], undefined, `Secret leaked: ${{secret}}`);
}}
assert.throws(() => buildRestrictedExecEnv(fakeHostEnv, {{ PATH: "/usr/bin" }}), /Security Violation/);
assert.throws(() => buildRestrictedExecEnv(fakeHostEnv, {{ LD_PRELOAD: "/tmp/x.so" }}), /Security Violation/);
console.log("TS_SANDBOX_TESTS_OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node TS sandbox test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "TS_SANDBOX_TESTS_OK" in proc.stdout


def test_restricted_path_shell_cannot_find_python_or_node(tmp_path: Path):
    bin_dir = build_restricted_bin_dir(tmp_path / "restricted-bin")
    env = {
        "PATH": str(bin_dir),
        "HOME": str(tmp_path / "exec-home"),
        "TMPDIR": str(tmp_path / "exec-tmp"),
        "USER": "sandbox",
    }
    (tmp_path / "exec-home").mkdir()
    (tmp_path / "exec-tmp").mkdir()

    for cmd in ("python3 --version", "node --version", "uv --version"):
        res = subprocess.run(["/bin/sh", "-c", cmd], env=env, capture_output=True, text=True)
        assert res.returncode == 127, f"Expected exit 127 (not found) for {cmd}, got {res.returncode}: {res.stdout}{res.stderr}"

    ok = subprocess.run(["/bin/sh", "-c", "printf 'a\\nb\\n' | grep b | wc -l"], env=env, capture_output=True, text=True)
    assert ok.returncode == 0
    assert ok.stdout.strip() == "1"


def _sample_multiverse_row() -> MultiVerseRow:
    gcv = "/// CURRENT DATETIME ///\n2026-02-09T04:23:00-06:00\n"
    task_input = MultiVerseCaseInput(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    expected = MultiVerseExpected(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    return MultiVerseRow(
        task_id="sample-001",
        setting="ST",
        task_input=task_input,
        expected=expected,
    )


def test_integration_validates_with_custom_setup() -> None:
    validate_integration(beaker_integration.integration)
    assert beaker_integration.integration.run_setup is beaker_integration.OpenClawMultiVerseSetup


@pytest.mark.asyncio
async def test_setup_forwards_config_defaults_extra_to_real_rollout_runtime_and_run_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end SetupRuntime -> Case.input (JSON) -> real RolloutRuntime -> run_case."""
    yaml_cfg = yaml.safe_load((REPO_ROOT / ".beaker" / "beaker.yaml").read_text(encoding="utf-8"))
    yaml_extra = dict(yaml_cfg["config_defaults"]["extra"])
    assert yaml_extra["agent_model"] == "openai:gpt-6-luna"
    assert yaml_extra["user_simulator_model"] == "google:gemini-3.6-flash"
    run_extra = {
        **yaml_extra,
        "agent_model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
        "verifier_votes": 3,
    }

    dataset = PinnedDatasetInfo(
        name="multiverse-v1.1.0-full-pilot",
        revision="rev-test",
        split_row_counts={"train": 40, "test": 40},
    )
    setup_runtime = SetupRuntime(
        run_id="run-config-test",
        config=run_extra,
        dataset=dataset,
        _case_files_provider=lambda _cid: tmp_path,
    )
    row = _sample_multiverse_row()
    base_setup = beaker_integration.MultiVerseSetup()
    base_cases = [c async for c in base_setup.load_cases(row, runtime=setup_runtime)]
    setup = beaker_integration.OpenClawMultiVerseSetup()
    cases = [c async for c in setup.load_cases(row, runtime=setup_runtime)]
    assert len(cases) == 1
    case = cases[0]
    assert case.id == base_cases[0].id
    assert case.files == base_cases[0].files
    assert case.metadata == base_cases[0].metadata
    assert case.expected == base_cases[0].expected

    # Simulate controller -> remote Modal worker JSON serialization boundary.
    wire_case_input = json.loads(json.dumps(case.input))
    assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
    # Ensure MultiVerseCaseInput still validates cleanly even if passed directly.
    assert MultiVerseCaseInput.model_validate(wire_case_input).task_id == "sample-001"

    captured: list[dict[str, Any]] = []

    class _FakeServerHandle:
        def __init__(self, task: MultiVerseCaseInput, *, action_model: str) -> None:
            self.task = task
            self.action_model = action_model
            self.rest_url = "http://127.0.0.1:9999"
            self.multiverse_root = None
            self.agent_file_root = tmp_path / "agent_files"

        async def __aenter__(self) -> _FakeServerHandle:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    class _FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def _fake_run_episode(**kwargs: Any) -> CaseResult:
        captured.append(
            {
                "task": kwargs["task"],
                "server_action_model": kwargs["server"].action_model,
                "session_kwargs": kwargs["session"].kwargs,
                "extra": dict(kwargs["extra"]),
            }
        )
        return CaseResult(
            output={
                "model": kwargs["session"].kwargs["model"].canonical,
                "verifier_votes": int(kwargs["extra"].get("verifier_votes", 1)),
            },
            output_kind="record",
            context={},
        )

    monkeypatch.setattr(
        beaker_integration,
        "build_multiverse_prompts",
        lambda task, *, model_name: (f"sys:{model_name}", task.query),
    )
    monkeypatch.setattr(beaker_integration, "MultiVerseServerHandle", _FakeServerHandle)
    monkeypatch.setattr(beaker_integration, "OpenClawCandidateSession", _FakeSession)
    monkeypatch.setattr(beaker_integration, "run_multiverse_episode", _fake_run_episode)

    async with beaker_tracing.local_capture(tmp_path / "traces") as trace:
        # 1. Real RolloutRuntime with model=None (NO .config attribute!): SetupRuntime.config
        # overrides beaker.yaml default (openai:gpt-6-luna -> openrouter:deepseek/...).
        real_runtime = RolloutRuntime(case_files_dir=tmp_path, trace=trace, model=None)
        assert not hasattr(real_runtime, "config")

        res1 = await beaker_integration.run_case(case_input=wire_case_input, runtime=real_runtime)
        assert res1.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        # Confirm case_input was NOT mutated in-place (critical for RetryableCaseError retries).
        assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
        res_retry = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_retry.output == res1.output

        assert len(captured) == 2
        first = captured[0]
        assert first["server_action_model"] == "openrouter:deepseek/deepseek-v4.1-flash-1017"
        assert (
            first["session_kwargs"]["model"]
            == parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017")
        )
        assert first["session_kwargs"]["agent_file_root"] == tmp_path / "agent_files"
        assert first["extra"] == run_extra

        # 2. Direct run_case with plain case_input (no _beaker_run_config) and runtime.model=None
        # falls back cleanly to .beaker/beaker.yaml config_defaults.extra.
        plain_case_input = {
            k: v for k, v in wire_case_input.items() if k != beaker_integration._RUN_CONFIG_INPUT_KEY
        }
        res_yaml_default = await beaker_integration.run_case(
            case_input=plain_case_input, runtime=real_runtime
        )
        assert res_yaml_default.output == {
            "model": "openai:gpt-6-luna",
            "verifier_votes": 1,
        }
        assert captured[2]["extra"] == yaml_extra

        # 3. Real RolloutRuntime with explicit runtime.model: must override extra["agent_model"]
        # while still forwarding user_simulator_model and verifier_votes.
        override_runtime = RolloutRuntime(
            case_files_dir=tmp_path,
            trace=trace,
            model="anthropic:claude-opus-5-5",
        )
        assert not hasattr(override_runtime, "config")
        res_override = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=override_runtime
        )
        assert res_override.output == {
            "model": "anthropic:claude-opus-5-5",
            "verifier_votes": 3,
        }
        fourth = captured[3]
        assert fourth["server_action_model"] == "anthropic:claude-opus-5-5"
        assert fourth["session_kwargs"]["model"] == parse_model_spec("anthropic:claude-opus-5-5")
        assert fourth["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"
        assert fourth["extra"]["verifier_votes"] == 3

        # 4. Partial SetupRuntime.config override (e.g. --config '{"extra": {"verifier_votes": 5}}')
        # preserves agent_model and user_simulator_model from .beaker/beaker.yaml.
        partial_setup_runtime = SetupRuntime(
            run_id="run-partial-config",
            config={"verifier_votes": 5},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        partial_cases = [c async for c in setup.load_cases(row, runtime=partial_setup_runtime)]
        partial_wire_input = json.loads(json.dumps(partial_cases[0].input))
        res_partial = await beaker_integration.run_case(
            case_input=partial_wire_input, runtime=real_runtime
        )
        assert res_partial.output == {
            "model": "openai:gpt-6-luna",
            "verifier_votes": 5,
        }
        assert captured[4]["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"

        # 5. Per-run SetupRuntime.config agent_model override beats beaker.yaml default.
        alt_setup_runtime = SetupRuntime(
            run_id="run-alt-extra-model",
            config={"agent_model": "anthropic:claude-opus-5-5"},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        alt_cases = [c async for c in setup.load_cases(row, runtime=alt_setup_runtime)]
        alt_wire_input = json.loads(json.dumps(alt_cases[0].input))
        res_alt = await beaker_integration.run_case(
            case_input=alt_wire_input, runtime=real_runtime
        )
        assert res_alt.output == {
            "model": "anthropic:claude-opus-5-5",
            "verifier_votes": 1,
        }

        # 6. Explicit agent_model=None in SetupRuntime.config clears a non-default yaml agent_model
        # and falls back to beaker_multiverse.models.DEFAULT_MODEL.
        cleared_setup_runtime = SetupRuntime(
            run_id="run-cleared-model",
            config={"agent_model": None},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        cleared_cases = [c async for c in setup.load_cases(row, runtime=cleared_setup_runtime)]
        cleared_wire_input = json.loads(json.dumps(cleared_cases[0].input))
        with monkeypatch.context() as mp:
            mp.setattr(
                beaker_integration,
                "_load_beaker_yaml_extra",
                lambda: {
                    "agent_model": "anthropic:claude-opus-5-5",
                    "user_simulator_model": "google:gemini-3.6-flash",
                    "verifier_votes": 1,
                },
            )
            res_cleared = await beaker_integration.run_case(
                case_input=cleared_wire_input, runtime=real_runtime
            )
        assert res_cleared.output == {
            "model": parse_model_spec(DEFAULT_MODEL).canonical,
            "verifier_votes": 1,
        }

        # 7. Prove SetupRuntime.config forwarding works purely via Case.input even when
        # .beaker/beaker.yaml is absent inside a remote worker sandbox.
        monkeypatch.setattr(beaker_integration, "_load_beaker_yaml_extra", lambda: {})
        res_no_yaml = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_no_yaml.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        assert captured[-1]["extra"] == run_extra
