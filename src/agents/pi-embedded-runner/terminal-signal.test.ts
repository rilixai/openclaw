import { describe, expect, it } from "vitest";
import {
  incompleteAssistantTurnTerminal,
  terminalFromFinalState,
} from "./terminal-signal.js";

describe("terminalFromFinalState", () => {
  it("accepts a structured successful stop independently of UI warning payloads", () => {
    expect(terminalFromFinalState({ stopReason: "end_turn" })).toEqual({
      kind: "success",
      stopReason: "end_turn",
    });
  });

  it("keeps output length and content filtering unscored", () => {
    expect(terminalFromFinalState({ stopReason: "max_tokens" })).toEqual({
      kind: "model_termination",
      reason: "output_length",
    });
    expect(terminalFromFinalState({ stopReason: "safety" })).toEqual({
      kind: "model_termination",
      reason: "content_filter",
    });
    expect(terminalFromFinalState({ stopReason: "refusal" })).toEqual({
      kind: "model_termination",
      reason: "content_filter",
    });
    expect(terminalFromFinalState({ stopReason: "sensitive" })).toEqual({
      kind: "model_termination",
      reason: "content_filter",
    });
  });

  it("fails closed on an unsupported stop reason", () => {
    expect(terminalFromFinalState({ stopReason: "future_reason" })).toEqual({
      kind: "unresolved",
      code: "unsupported_stop_reason",
    });
  });
});

const INCOMPLETE_TURN_BASE_PARAMS = {
  responseText: "",
  yieldDetected: false,
  replayInvalid: false,
  livenessState: "abandoned",
  provider: "anthropic",
  model: "claude-fable-5",
};

describe("incompleteAssistantTurnTerminal", () => {
  it("accepts only an empty response with a normal final stop", () => {
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: "stop",
      }),
    ).toEqual({ kind: "success", stopReason: "stop" });
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: "stop",
        responseText: "visible answer",
      }),
    ).toEqual({ kind: "model_termination", reason: "incomplete_assistant_turn" });
  });

  it("recovers a zero-payload refusal or sensitive stop as content_filter", () => {
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: "refusal",
      }),
    ).toEqual({ kind: "model_termination", reason: "content_filter" });
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: "sensitive",
      }),
    ).toEqual({ kind: "model_termination", reason: "content_filter" });
  });

  it.each(["length", "max_tokens"] as const)(
    "recovers a zero-payload %s stop as output_length",
    (stopReason) => {
      expect(
        incompleteAssistantTurnTerminal({
          ...INCOMPLETE_TURN_BASE_PARAMS,
          stopReason,
        }),
      ).toEqual({ kind: "model_termination", reason: "output_length" });
    },
  );

  it("falls back to the generic label for an unrecognized or absent stop reason", () => {
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: "future_reason",
      }),
    ).toEqual({ kind: "model_termination", reason: "incomplete_assistant_turn" });
    expect(
      incompleteAssistantTurnTerminal({
        ...INCOMPLETE_TURN_BASE_PARAMS,
        stopReason: undefined,
      }),
    ).toEqual({ kind: "model_termination", reason: "incomplete_assistant_turn" });
  });
});
