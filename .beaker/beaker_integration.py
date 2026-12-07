"""Optimize OpenClaw against MultiVerse v1.1.0 on Beaker (Option 1: native Node gateway)."""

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


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    task = MultiVerseCaseInput.model_validate(case_input)
    extra = getattr(runtime, "config", None) or {}
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    candidate_root = Path.cwd()
    # Option 1 (native gateway): omit HARNESS_TYPE="openclaw" so REST /discover and /<toolset>/<tool>
    # accept local curl calls directly while /_control remains isolated on control_port with CONTROL_TOKEN.
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        session = OpenClawCandidateSession(
            candidate_root=candidate_root,
            rest_url=server.rest_url,
            system_prompt=system_prompt,
            model=model,
            multiverse_root=server.multiverse_root,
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
    targets=repository(("src/agents", "src/gateway/openai-http.ts", "skills")),
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
