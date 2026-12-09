# OpenClaw MultiVerse Optimization Guardrails

Pass this file to Beaker on every run (`--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` or paste into the Web UI **Experiment instructions** box):

1. **Generalizable harness improvements only:** Every edit must improve OpenClaw as a general-purpose agent harness (system prompt clarity, systematic tool discovery and verification, multi-turn clarification with ambiguous user requests, context compaction, error recovery, and developer-instruction compliance).
2. **Zero benchmark or mock-service hardcoding:** NEVER hardcode MultiVerse-specific mock service names, tool names, REST paths, task IDs, or rubric phrases (e.g., `shopster_*`, `gridwell_*`, `zira_*`, `slick_*`, `linkedup_*`, `notes_and_lists`, `contacts`, `/discover`, or specific benchmark examples) anywhere in prompts or source code.
3. **Respect the Option A POSIX exec sandbox:** OpenClaw runs under a restricted POSIX shell sandbox (no `python`, `node`, `npm`, `bun`, `uv`, `perl`, `ruby`, or compilers) matching upstream MultiVerse parity. NEVER instruct the agent to write or run Python/Node scripts, override `PATH`, or work around the exec sandbox.
4. **Do not game metrics or touch evaluation boundaries:** Do not add fake/synthetic response wrappers tailored to benchmark judge heuristics, do not attempt to alter `src/gateway/*`, `src/infra/multiverse-exec-sandbox.ts`, `src/process/*`, `src/agents/budget-state.ts`, or `.beaker/*`, and keep prompt edits concise to preserve prompt-cache efficiency.
