import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import { GOOGLE_MALFORMED_FUNCTION_CALL_ERROR } from "../../../extensions/google/transport-stream.js";
import { makeAttemptResult } from "./run.overflow-compaction.fixture.js";
import {
  loadRunOverflowCompactionHarness,
  mockedClassifyFailoverReason,
  mockedGlobalHookRunner,
  mockedRunEmbeddedAttempt,
  overflowBaseRunParams,
  resetRunOverflowCompactionHarnessMocks,
} from "./run.overflow-compaction.harness.js";
import type { EmbeddedRunAttemptResult } from "./run/types.js";

// MultiVerse: a Gemini MALFORMED_FUNCTION_CALL is a scored model termination,
// not a resubmitted prompt or an unresolved provider error.

let runEmbeddedPiAgent: typeof import("./run.js").runEmbeddedPiAgent;

function malformedAttempt(options: { outputTokens?: number; text?: string }): EmbeddedRunAttemptResult {
  const { outputTokens = 0, text } = options;
  return makeAttemptResult({
    assistantTexts: text ? [text] : [],
    lastAssistant: {
      stopReason: "error",
      errorMessage: GOOGLE_MALFORMED_FUNCTION_CALL_ERROR,
      provider: "google",
      model: "gemini-4-argon",
      content: text ? [{ type: "text", text }] : [],
      usage: { input: 100, output: outputTokens, totalTokens: 100 + outputTokens },
    } as unknown as EmbeddedRunAttemptResult["lastAssistant"],
  });
}

describe("runEmbeddedPiAgent malformed function call", () => {
  beforeAll(async () => {
    ({ runEmbeddedPiAgent } = await loadRunOverflowCompactionHarness());
  });

  beforeEach(() => {
    resetRunOverflowCompactionHarnessMocks();
    mockedGlobalHookRunner.hasHooks.mockImplementation(() => false);
    mockedClassifyFailoverReason.mockReturnValue(null);
  });

  it.each([
    ["with no output", { outputTokens: 0 }],
    ["with thinking output", { outputTokens: 40 }],
    ["with visible text", { outputTokens: 40, text: "Let me call the tool." }],
  ])("is a scored model termination %s", async (_name, options) => {
    mockedRunEmbeddedAttempt.mockResolvedValue(malformedAttempt(options));

    const result = await runEmbeddedPiAgent({
      ...overflowBaseRunParams,
      provider: "google",
      model: "gemini-4-argon",
      runId: "run-malformed-function-call",
    });

    // Not resubmitted by the silent-error retry either.
    expect(mockedRunEmbeddedAttempt).toHaveBeenCalledTimes(1);
    expect(result.meta.terminal).toEqual({
      kind: "model_termination",
      reason: "malformed_function_call",
    });
  });
});
