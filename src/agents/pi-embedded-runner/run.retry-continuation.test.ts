import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import { makeAssistantMessageFixture } from "../test-helpers/assistant-message-fixtures.js";
import { makeAttemptResult } from "./run.overflow-compaction.fixture.js";
import {
  loadRunOverflowCompactionHarness,
  MockedFailoverError,
  mockedClassifyFailoverReason,
  mockedFormatAssistantErrorText,
  mockedGlobalHookRunner,
  mockedIsFailoverAssistantError,
  mockedIsRateLimitAssistantError,
  mockedRunEmbeddedAttempt,
  overflowBaseRunParams,
  resetRunOverflowCompactionHarnessMocks,
} from "./run.overflow-compaction.harness.js";

let runEmbeddedPiAgent: typeof import("./run.js").runEmbeddedPiAgent;

describe("runEmbeddedPiAgent after native retry exhaustion", () => {
  beforeAll(async () => {
    ({ runEmbeddedPiAgent } = await loadRunOverflowCompactionHarness());
  });

  beforeEach(() => {
    resetRunOverflowCompactionHarnessMocks();
    mockedGlobalHookRunner.hasHooks.mockReturnValue(false);
  });

  it.each([
    { stage: "prompt", reason: "rate_limit", status: 429 },
    { stage: "prompt", reason: "overloaded", status: 503 },
    { stage: "assistant", reason: "rate_limit", status: 429 },
    { stage: "assistant", reason: "overloaded", status: 503 },
  ] as const)(
    "surfaces $stage HTTP $status without appending the original task again",
    async ({ stage, reason, status }) => {
      const errorText = `Google Generative AI API error (${status}): ${reason}`;
      mockedClassifyFailoverReason.mockReturnValue(reason);
      mockedFormatAssistantErrorText.mockReturnValue(errorText);
      mockedIsFailoverAssistantError.mockReturnValue(stage === "assistant");
      mockedIsRateLimitAssistantError.mockReturnValue(
        stage === "assistant" && reason === "rate_limit",
      );
      mockedRunEmbeddedAttempt.mockResolvedValue(
        makeAttemptResult({
          assistantTexts: [],
          promptError: stage === "prompt" ? new Error(errorText) : null,
          lastAssistant: makeAssistantMessageFixture({
            api: "google-generative-ai",
            provider: "google",
            model: "gemini-3.8-flash",
            stopReason: "error",
            errorMessage: errorText,
            content: [],
          }),
          replayMetadata: { hadPotentialSideEffects: true, replaySafe: false },
        }),
      );

      const run = runEmbeddedPiAgent({
        ...overflowBaseRunParams,
        provider: "google",
        model: "gemini-3.8-flash",
        runId: `native-retry-exhausted-${stage}-${status}`,
      });
      if (stage === "prompt") {
        await expect(run).rejects.toBeInstanceOf(MockedFailoverError);
      } else {
        const result = await run;
        expect(result.payloads?.some((payload) => payload.isError)).toBe(true);
      }
      expect(mockedRunEmbeddedAttempt).toHaveBeenCalledTimes(1);
    },
  );
});
