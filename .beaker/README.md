# OpenClaw — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes `src` and `skills` (based on MultiVerse's pinned `v2026.4.20` + 20 runtime patches) on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) core.

Runs OpenClaw's Node gateway natively inside the Modal VM (**Option 1**, no nested Docker) with MultiVerse's generated `SKILL.md` (`discover -> inspect -> call` over `curl` against the per-case local REST server, with `/_control` isolated on a separate token-gated port).

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id openclaw-multiverse --agent openclaw-multiverse --dataset <dataset@revision>
```

## Model Switching

All three models default to `openai:gpt-6-luna` and can be changed in the Beaker UI / launch config with zero code changes:
- **Agent rollout model**: `runtime.model` or `extra.agent_model`
- **Verifier (`scorer_model`)**: `scorer_model`
- **User simulator (`MT` / `MTIF`)**: `extra.user_simulator_model`
