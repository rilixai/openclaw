# OpenClaw — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes OpenClaw's core agent/prompt/compaction/tool surfaces (based on MultiVerse's pinned `v2026.4.20` + upstream runtime patches) on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) core.

Runs OpenClaw's Node gateway natively inside the Modal VM (**Option A: restricted single-container POSIX sandbox** matching upstream `forced-sandbox-no-python-node` capability parity) with MultiVerse's generated `SKILL.md` (`discover -> inspect -> call` over `curl` against the per-case local REST server, aligned to the per-case `MULTIVERSE_AGENT_FILE_ROOT`, with `/_control` isolated on a separate token-gated port).

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id openclaw-multiverse --agent openclaw-multiverse --dataset <dataset@revision>
```

Pass `.beaker/OPTIMIZATION_INSTRUCTIONS.md` via `--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` (or in the Web UI **Experiment instructions** box) on every optimization run.

## Model Defaults & Switching

- **Agent rollout model**: `openai:gpt-6-luna` (override per-run via Beaker UI Models picker / `runtime.model` or `extra.agent_model`; supports OpenAI, Anthropic, Google, OpenRouter via native proxy endpoints)
- **User simulator (`MT` / `MTIF`)**: `google:gemini-3.6-flash` (override via `extra.user_simulator_model`, native Gemini `generateContent` at `temperature=1.0`)
- **Verifier (`scorer_model`)**: `google:gemini-3.1-pro-preview` (configured in `.beaker/beaker.yaml`, `temperature=1.0`)
