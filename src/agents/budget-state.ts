// Process-wide token/call running totals and in-flight AbortController
// registry. Used by the multiverse-patch model-budget watchdog: the harness polls
// GET /budget/usage on the gateway, and POSTs /budget/abort when the
// cumulative budget is exceeded. Ordinary action calls remain observable in
// the native assistant transcript. Compaction calls do not, so the pinned
// pi-coding-agent dependency invokes the process-local hook registered below
// immediately before each compaction model request. openai-http registers its
// per-request AbortController so the abort endpoint can cancel any in-flight
// chat completion cleanly.

type UsageDelta = {
  input?: number;
  output?: number;
  cacheRead?: number;
  cacheWrite?: number;
  total?: number;
};

const runningTotal = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  total: 0,
  compactionModelCalls: 0,
};

const activeAborts = new Set<AbortController>();

export function addBudgetUsage(usage: UsageDelta): void {
  runningTotal.input += usage.input ?? 0;
  runningTotal.output += usage.output ?? 0;
  runningTotal.cacheRead += usage.cacheRead ?? 0;
  runningTotal.cacheWrite += usage.cacheWrite ?? 0;
  const derivedTotal =
    (usage.input ?? 0) +
    (usage.output ?? 0) +
    (usage.cacheRead ?? 0) +
    (usage.cacheWrite ?? 0);
  runningTotal.total += usage.total ?? derivedTotal;
}

export function getBudgetSnapshot(): {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  total: number;
  compactionModelCalls: number;
} {
  return { ...runningTotal };
}

export function recordCompactionModelCall(): void {
  runningTotal.compactionModelCalls += 1;
}

// The dependency cannot import an application-private module without making
// its package depend on OpenClaw's source layout. A symbol-keyed process-local
// callback keeps that boundary one-way and collision-resistant. It carries no
// model-controlled data: the dependency calls it at its two fixed request
// sites and the gateway owns the counter.
const compactionModelCallHook = Symbol.for(
  "io.multiverse.openclaw.compaction-model-call",
);
Object.defineProperty(globalThis, compactionModelCallHook, {
  value: recordCompactionModelCall,
  configurable: false,
  enumerable: false,
  writable: false,
});

export function registerBudgetAbort(ac: AbortController): void {
  activeAborts.add(ac);
}

export function unregisterBudgetAbort(ac: AbortController): void {
  activeAborts.delete(ac);
}

export function abortAllInFlight(reason?: string): number {
  let count = 0;
  for (const ac of activeAborts) {
    try {
      ac.abort(reason);
      count += 1;
    } catch {
      // ignore individual abort failures; we still try the rest.
    }
  }
  return count;
}
