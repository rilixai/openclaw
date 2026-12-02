import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { Model } from "@mariozechner/pi-ai";
import { compact, type CompactionPreparation } from "@mariozechner/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getBudgetSnapshot } from "../budget-state.js";

const fetchMock = vi.fn();

const message: AgentMessage = {
  role: "user",
  content: "Summarize this turn.",
  timestamp: 1,
};

function makePreparation(
  overrides: Partial<CompactionPreparation> = {},
): CompactionPreparation {
  return {
    firstKeptEntryId: "kept-entry",
    messagesToSummarize: [message],
    turnPrefixMessages: [message],
    isSplitTurn: true,
    tokensBefore: 100,
    fileOps: {
      read: new Set(),
      written: new Set(),
      edited: new Set(),
    },
    settings: {
      enabled: true,
      reserveTokens: 1000,
      keepRecentTokens: 100,
    },
    ...overrides,
  };
}

async function compactionCallDelta(
  preparation: CompactionPreparation,
): Promise<number> {
  const before = getBudgetSnapshot().compactionModelCalls;
  await compact(preparation, makeModel(true), "test-key");
  return getBudgetSnapshot().compactionModelCalls - before;
}

function makeModel(reasoning: boolean): Model<"openai-completions"> {
  return {
    id: "openai/gpt-oss-120b",
    name: "GPT-OSS 120B",
    api: "openai-completions",
    provider: "openrouter",
    baseUrl: "https://openrouter.ai/api/v1",
    reasoning,
    input: ["text"],
    contextWindow: 131_072,
    maxTokens: 8192,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
}

// The launcher's per-run policy: the summarizer reads the configured level and
// temperature from it, never a default.
const summaryPolicy = JSON.stringify({
  version: 1,
  models: {
    "gpt-oss-120b": {
      provider: "openrouter",
      wireId: "openai/gpt-oss-120b",
      thinkingLevel: "medium",
      requestTemperature: 0.4,
    },
  },
});

describe("pinned compaction reasoning contract", () => {
  let launcherPolicy: string | undefined;
  beforeEach(() => {
    launcherPolicy = process.env.MULTIVERSE_MODEL_POLICY;
    process.env.MULTIVERSE_MODEL_POLICY = summaryPolicy;
    fetchMock.mockReset();
    fetchMock.mockImplementation(async () => {
      const chunks = [
        {
          id: "test",
          object: "chat.completion.chunk",
          created: 1,
          model: "openai/gpt-oss-120b",
          choices: [
            {
              index: 0,
              delta: { role: "assistant", content: "summary" },
              finish_reason: null,
            },
          ],
        },
        {
          id: "test",
          object: "chat.completion.chunk",
          created: 1,
          model: "openai/gpt-oss-120b",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        },
      ];
      const body = `${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join("")}data: [DONE]\n\n`;
      return new Response(body, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    });
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    process.env.MULTIVERSE_MODEL_POLICY = launcherPolicy;
  });

  it("runs both summaries at the configured level and temperature", async () => {
    const calls = await compactionCallDelta(makePreparation());

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(calls).toBe(2);
    const payloads = fetchMock.mock.calls.map((call) =>
      JSON.parse(String((call[1] as RequestInit).body)),
    );
    expect(payloads.map((payload) => payload.reasoning)).toEqual([
      { effort: "medium" },
      { effort: "medium" },
    ]);
    expect(payloads.map((payload) => payload.temperature)).toEqual([0.4, 0.4]);
  });

  it("refuses a reasoning model without a configured level", async () => {
    process.env.MULTIVERSE_MODEL_POLICY = JSON.stringify({ version: 1, models: {} });
    await expect(compact(makePreparation(), makeModel(true), "test-key")).rejects.toThrow(
      /no configured thinking level/,
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not enable reasoning for a non-reasoning model", async () => {
    await compact(makePreparation(), makeModel(false), "test-key");

    expect(fetchMock).toHaveBeenCalledTimes(2);
    for (const call of fetchMock.mock.calls) {
      const payload = JSON.parse(String((call[1] as RequestInit).body));
      expect(payload).not.toHaveProperty("reasoning");
    }
  });

  it("counts one request for a non-split compaction", async () => {
    const calls = await compactionCallDelta(
      makePreparation({ isSplitTurn: false, turnPrefixMessages: [] }),
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(calls).toBe(1);
  });

  it("counts one request for a split turn without prior history", async () => {
    const calls = await compactionCallDelta(
      makePreparation({ messagesToSummarize: [] }),
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(calls).toBe(1);
  });

  it("counts every request when a compaction is attempted again", async () => {
    const before = getBudgetSnapshot().compactionModelCalls;
    await compact(makePreparation(), makeModel(true), "test-key");
    await compact(makePreparation(), makeModel(true), "test-key");

    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(getBudgetSnapshot().compactionModelCalls - before).toBe(4);
  });
});
