import type { Context, Model } from "@mariozechner/pi-ai";
import { convertMessages as convertOpenAIMessages } from "@mariozechner/pi-ai/openai-completions";
import { describe, expect, it } from "vitest";
import {
  assignInternalToolCallId,
  collectUsedToolCallIds,
} from "../../node_modules/@mariozechner/pi-ai/dist/utils/tool-call-ids.js";

function openRouterModel(): Model<"openai-completions"> {
  return {
    id: "moonshotai/kimi-k3",
    name: "Kimi K3",
    api: "openai-completions",
    provider: "openrouter",
    baseUrl: "https://openrouter.ai/api/v1",
    reasoning: true,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 1_000,
    maxTokens: 100,
  };
}

function toolCallContext(model: Model, internalCallId: string, providerCallId?: string): Context {
  return {
    messages: [
      {
        role: "assistant",
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [
          {
            type: "toolCall",
            id: internalCallId,
            ...(providerCallId ? { providerCallId } : {}),
            name: "exec",
            arguments: { command: "true" },
          },
        ],
        usage: {
          input: 1,
          output: 1,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 2,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "toolUse",
        timestamp: 1,
      },
      {
        role: "toolResult",
        toolCallId: internalCallId,
        toolName: "exec",
        content: [{ type: "text", text: "ok" }],
        isError: false,
        timestamp: 2,
      },
    ],
  };
}

describe("provider tool-call IDs", () => {
  it("retains issued IDs after compaction removes their messages", () => {
    const issued = collectUsedToolCallIds([]);
    const first = assignInternalToolCallId("call_compacted_498469", issued);
    expect(first).toMatchObject({ providerCallId: "call_compacted_498469" });
    expect(first.id).toMatch(/^multiverse_call_[0-9a-f-]+$/u);

    const compacted = collectUsedToolCallIds([]);
    const duplicate = assignInternalToolCallId("call_compacted_498469", compacted);
    expect(duplicate).toMatchObject({ providerCallId: "call_compacted_498469" });
    expect(duplicate.id).toMatch(/^multiverse_call_[0-9a-f-]+$/u);
    expect(duplicate.id).not.toBe(first.id);
  });

  it("keeps provider IDs separate from internal trace IDs", () => {
    const priorContext = toolCallContext(openRouterModel(), "call_156983");
    const used = collectUsedToolCallIds(priorContext.messages);

    const fresh = assignInternalToolCallId("fresh_call", used);
    expect(fresh).toMatchObject({ providerCallId: "fresh_call" });
    expect(fresh.id).toMatch(/^multiverse_call_[0-9a-f-]+$/u);

    const duplicate = assignInternalToolCallId("call_156983", used);
    expect(duplicate).toMatchObject({ providerCallId: "call_156983" });
    expect(duplicate.id).toMatch(/^multiverse_call_[0-9a-f-]+$/u);
    expect(duplicate.id).not.toBe(duplicate.providerCallId);
  });

  it("round-trips an OpenRouter provider ID for both call and result", () => {
    const model = openRouterModel();
    const messages = convertOpenAIMessages(
      model,
      toolCallContext(model, "multiverse_call_123_1", "exec:0"),
      {} as never,
    );

    expect(messages[0]).toMatchObject({
      role: "assistant",
      tool_calls: [{ id: "exec:0" }],
    });
    expect(messages[1]).toMatchObject({ role: "tool", tool_call_id: "exec:0" });
  });

  it("does not replay provider metadata into a different model", () => {
    const source = openRouterModel();
    const target = { ...source, id: "different-model" };
    const messages = convertOpenAIMessages(
      target,
      toolCallContext(source, "multiverse_call_123_1", "exec:0"),
      {} as never,
    );

    expect(messages[0]).toMatchObject({
      role: "assistant",
      tool_calls: [{ id: "multiverse_call_123_1" }],
    });
    expect(messages[1]).toMatchObject({ role: "tool", tool_call_id: "multiverse_call_123_1" });
  });
});
