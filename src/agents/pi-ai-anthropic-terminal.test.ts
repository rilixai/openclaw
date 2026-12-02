import type { Model } from "@mariozechner/pi-ai";
import { streamAnthropic } from "@mariozechner/pi-ai/anthropic";
import { runAgentLoop } from "@mariozechner/pi-agent-core";
import { describe, expect, it, vi } from "vitest";

function anthropicClient(stopReason: "refusal" | "sensitive") {
  async function* events() {
    yield {
      type: "message_start",
      message: {
        id: "msg_test",
        usage: {
          input_tokens: 1,
          output_tokens: 0,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      },
    };
    yield {
      type: "message_delta",
      delta: { stop_reason: stopReason },
      usage: { output_tokens: 0 },
    };
  }

  return {
    messages: {
      stream: vi.fn(() => ({
        withResponse: async () => ({
          data: events(),
          response: { status: 200, headers: new Headers() },
        }),
      })),
    },
  };
}

describe("patched Anthropic terminal stop reasons", () => {
  it.each(["refusal", "sensitive"] as const)(
    "preserves %s and ends the agent after one model attempt",
    async (stopReason) => {
      const model: Model<"anthropic-messages"> = {
        id: "claude-test",
        name: "Claude Test",
        api: "anthropic-messages",
        provider: "anthropic",
        baseUrl: "https://api.anthropic.com",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 1_000,
        maxTokens: 100,
      };
      const client = anthropicClient(stopReason);
      let attempts = 0;
      const messages = await runAgentLoop(
        [{ role: "user", content: "test", timestamp: 1 }],
        { systemPrompt: "", messages: [] },
        {
          model,
          convertToLlm: (items) => items as never,
        },
        async () => {},
        undefined,
        (_model, context) => {
          attempts += 1;
          return streamAnthropic(model, context, { client: client as never });
        },
      );

      expect(attempts).toBe(1);
      expect(client.messages.stream).toHaveBeenCalledTimes(1);
      expect(messages.at(-1)).toMatchObject({ role: "assistant", stopReason });
    },
  );
});
