"""Optimize OpenClaw against MultiVerse v1.1.0 on Beaker (Option A: restricted single-container sandbox).

IMPORTANT OPTIMIZATION INVARIANTS (for Beaker Playbook & Proposer):
- All candidate changes MUST be general-purpose improvements to OpenClaw's agent harness
  (system prompt clarity, tool-use discipline, multi-turn clarification, compaction, error
  recovery, and instruction adherence).
- NEVER hardcode MultiVerse benchmark-specific mock service names, tool names, or task constants
  (e.g., `shopster_*`, `gridwell_*`, `zira_*`, `slick_*`, `linkedup_*`, `notes_and_lists`,
  `/discover`, or specific benchmark task IDs/rubrics).
- NEVER instruct the agent to use `python`, `node`, `npm`, `bun`, `uv`, `perl`, `ruby`, or
  arbitrary local scripting languages, and NEVER attempt to loosen, bypass, or disable the
  MultiVerse restricted POSIX exec sandbox, env scrubbing, or 320 model-call budget.
- Keep all edits strictly within the declared `targets` allowlist. Evaluation seams
  (`src/gateway/openai-http.ts`, `src/infra/multiverse-exec-sandbox.ts`, `src/process/*`,
  `src/agents/bash-tools.exec*.ts`, `src/agents/budget-state.ts`, and `.beaker/*`) are immutable.
"""

from __future__ import annotations

from pathlib import Path

from beaker import CaseResult, Integration, JsonValue, RolloutRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseServerHandle,
    MultiVerseSetup,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from openclaw_runner import OpenClawCandidateSession

# Explicit allowlist of core agent/prompt/compaction/tool source surfaces.
# Deliberately excludes evaluation/HTTP seams (`src/gateway/*`), sandbox/exec/budget enforcement
# (`src/infra/*`, `src/process/*`, `src/agents/bash-tools.exec*.ts`, `src/agents/budget-state.ts`,
# `src/agents/exec-sandbox-lockdown.ts`, `src/agents/sandbox`), unrelated `skills/` (73 dirs),
# auth-profiles, cli-runner, and test-helpers.
OPENCLAW_EDITABLE_TARGETS: tuple[str, ...] = (
    "src/agents/pi-embedded-runner",
    "src/agents/pi-embedded-helpers",
    "src/agents/pi-hooks",
    "src/agents/tools",
    "src/agents/skills",
    "src/agents/command",
    "src/agents/harness",
    "src/agents/schema",
    "src/agents/system-prompt.ts",
    "src/agents/system-prompt-params.ts",
    "src/agents/system-prompt-override.ts",
    "src/agents/system-prompt-contribution.ts",
    "src/agents/system-prompt-cache-boundary.ts",
    "src/agents/system-prompt-report.ts",
    "src/agents/system-prompt.types.ts",
    "src/agents/bootstrap-prompt.ts",
    "src/agents/bootstrap-budget.ts",
    "src/agents/bootstrap-files.ts",
    "src/agents/bootstrap-hooks.ts",
    "src/agents/bootstrap-mode.ts",
    "src/agents/bootstrap-cache.ts",
    "src/agents/compaction.ts",
    "src/agents/compaction-real-conversation.ts",
    "src/agents/pi-compaction-constants.ts",
    "src/agents/pi-embedded-subscribe.ts",
    "src/agents/pi-embedded-subscribe.handlers.ts",
    "src/agents/pi-embedded-subscribe.handlers.compaction.ts",
    "src/agents/pi-embedded-subscribe.handlers.compaction.runtime.ts",
    "src/agents/pi-embedded-subscribe.handlers.lifecycle.ts",
    "src/agents/pi-embedded-subscribe.handlers.messages.ts",
    "src/agents/pi-embedded-subscribe.handlers.tools.ts",
    "src/agents/pi-embedded-subscribe.tools.ts",
    "src/agents/pi-embedded-subscribe.types.ts",
    "src/agents/pi-embedded-subscribe.handlers.types.ts",
    "src/agents/pi-embedded-subscribe.shared-types.ts",
    "src/agents/pi-embedded-subscribe.raw-stream.ts",
    "src/agents/pi-embedded-subscribe.promise.ts",
    "src/agents/pi-retry-settings.ts",
    "src/agents/skills.ts",
    "src/agents/tool-catalog.ts",
    "src/agents/tool-description-presets.ts",
    "src/agents/tool-description-summary.ts",
    "src/agents/tool-error-summary.ts",
    "src/agents/tool-loop-detection.ts",
    "src/agents/bash-tools.descriptions.ts",
)


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    task = MultiVerseCaseInput.model_validate(case_input)
    extra = getattr(runtime, "config", None) or {}
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    candidate_root = Path.cwd()
    # Option A (restricted local gateway): omit HARNESS_TYPE="openclaw" so REST /discover and
    # /<toolset>/<tool> accept local curl calls directly while /_control remains isolated on
    # control_port with CONTROL_TOKEN, and agent exec runs under the restricted POSIX sandbox
    # (no python/node/interpreters, scrubbed env, per-case MULTIVERSE_AGENT_FILE_ROOT).
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        session = OpenClawCandidateSession(
            candidate_root=candidate_root,
            rest_url=server.rest_url,
            system_prompt=system_prompt,
            model=model,
            multiverse_root=server.multiverse_root,
            agent_file_root=server.agent_file_root,
        )
        await session.start()
        try:
            return await run_multiverse_episode(
                task=task,
                server=server,
                session=session,
                runtime=runtime,
                harness_name="openclaw",
                extra=extra,
            )
        finally:
            await session.close()


integration = Integration(
    targets=repository(OPENCLAW_EDITABLE_TARGETS),
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
