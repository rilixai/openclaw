import { describe, expect, it } from "vitest";
import { handleRetryLimitExhaustion } from "./retry-limit.js";

describe("retry-limit terminal outcome", () => {
  it("stays a harness failure instead of inheriting an earlier provider error", () => {
    const result = handleRetryLimitExhaustion({
      message: "retry guard reached",
      decision: { action: "return_error_payload" },
      provider: "google",
      model: "gemini",
      durationMs: 10,
      agentMeta: {
        sessionId: "session",
        provider: "google",
        model: "gemini",
      },
      livenessState: "blocked",
    });

    expect(result.meta.terminal).toEqual({
      kind: "harness_failure",
      code: "retry_limit",
    });
  });
});
