import { resolveFailoverStatus } from "../failover-error.js";
import type { FailoverReason } from "../pi-embedded-helpers/types.js";
import type { EmbeddedAgentTerminalSignal } from "./types.js";

const SUCCESS_STOP_REASONS = new Set(["completed", "end_turn", "stop", "tool_calls", "tooluse"]);
const EMPTY_RESPONSE_STOP_REASONS = new Set(["completed", "end_turn", "stop"]);
const OUTPUT_LENGTH_STOP_REASONS = new Set([
  "length",
  "max_tokens",
  "maxtokens",
  "max_output_tokens",
]);
const CONTENT_FILTER_STOP_REASONS = new Set([
  "content-filter",
  "content_filter",
  "refusal",
  "safety",
  "sensitive",
]);
const SAFE_DIAGNOSTIC_TOKEN = /^[A-Za-z0-9_.:/@+|-]{1,160}$/u;

function boundedDiagnosticToken(value: unknown): string {
  return typeof value === "string" && SAFE_DIAGNOSTIC_TOKEN.test(value) ? value : "invalid";
}

export function incompleteAssistantTurnTerminal(params: {
  stopReason?: string;
  responseText: string;
  yieldDetected: boolean;
  replayInvalid: boolean;
  livenessState: string;
  provider: string;
  model: string;
}): EmbeddedAgentTerminalSignal {
  const stopReason = params.stopReason?.trim();
  const normalized = stopReason?.toLowerCase();
  if (CONTENT_FILTER_STOP_REASONS.has(normalized ?? "")) {
    return { kind: "model_termination", reason: "content_filter" };
  }
  if (OUTPUT_LENGTH_STOP_REASONS.has(normalized ?? "")) {
    return { kind: "model_termination", reason: "output_length" };
  }
  if (
    stopReason &&
    EMPTY_RESPONSE_STOP_REASONS.has(normalized ?? "") &&
    params.responseText.trim() === ""
  ) {
    return { kind: "success", stopReason };
  }
  console.error(
    `[multiverse] incomplete_assistant_turn ${JSON.stringify({
      stopReason: boundedDiagnosticToken(params.stopReason),
      yieldDetected: params.yieldDetected === true,
      replayInvalid: params.replayInvalid === true,
      livenessState: boundedDiagnosticToken(params.livenessState),
      provider: boundedDiagnosticToken(params.provider),
      model: boundedDiagnosticToken(params.model),
    })}`,
  );
  return { kind: "model_termination", reason: "incomplete_assistant_turn" };
}

export function providerFailureTerminal(params: {
  reason: FailoverReason | null | undefined;
  provider: string;
  model: string;
  status?: number;
  code?: string;
  unresolvedCode: string;
}): EmbeddedAgentTerminalSignal {
  if (!params.reason) {
    console.error(
      `[multiverse] provider_failure_unclassified ${JSON.stringify({
        code: boundedDiagnosticToken(params.unresolvedCode),
        reason: boundedDiagnosticToken(params.reason ?? "missing"),
        provider: boundedDiagnosticToken(params.provider),
        model: boundedDiagnosticToken(params.model),
        status: Number.isInteger(params.status) ? params.status : null,
      })}`,
    );
    return { kind: "unresolved", code: params.unresolvedCode };
  }
  return {
    kind: "provider_failure",
    reason: params.reason,
    provider: params.provider,
    model: params.model,
    status: params.status ?? resolveFailoverStatus(params.reason),
    ...(params.code ? { code: params.code } : {}),
  };
}

export function terminalFromFinalState(params: {
  stopReason?: string;
}): EmbeddedAgentTerminalSignal {
  const stopReason = params.stopReason?.trim();
  const normalized = stopReason?.toLowerCase();
  if (OUTPUT_LENGTH_STOP_REASONS.has(normalized ?? "")) {
    return { kind: "model_termination", reason: "output_length" };
  }
  if (CONTENT_FILTER_STOP_REASONS.has(normalized ?? "")) {
    return { kind: "model_termination", reason: "content_filter" };
  }
  if (stopReason && SUCCESS_STOP_REASONS.has(normalized ?? "")) {
    return { kind: "success", stopReason };
  }
  return {
    kind: "unresolved",
    code: normalized ? "unsupported_stop_reason" : "missing_stop_reason",
  };
}
