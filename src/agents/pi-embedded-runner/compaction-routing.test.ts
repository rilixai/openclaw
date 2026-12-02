import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { Model } from "@mariozechner/pi-ai";
import {
  compact,
  generateSummary,
  type CompactionPreparation,
  type ExtensionAPI,
} from "@mariozechner/pi-coding-agent";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { OpenClawConfig } from "../../config/types.openclaw.js";
import { getCompactionSafeguardRuntime } from "../pi-hooks/compaction-safeguard-runtime.js";
import compactionSafeguardExtension from "../pi-hooks/compaction-safeguard.js";
import { buildEmbeddedExtensionFactories } from "./extensions.js";
import { __testing, resolveCompactionModel } from "./extra-params.js";

const provider = { only: ["alibaba"], quantizations: ["fp8"], ignore: ["DekaLLM"] };
const model: Model<"openai-completions"> = {
  id: "z-ai/glm-5.2",
  name: "GLM 5.2",
  api: "openai-completions",
  provider: "openrouter",
  baseUrl: "http://multiverse-openrouter-proxy:8080/api/v1",
  reasoning: true,
  input: ["text"],
  contextWindow: 1048576,
  maxTokens: 8192,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
const cfg: OpenClawConfig = {
  agents: {
    defaults: { params: { provider }, compaction: { mode: "safeguard", recentTurnsPreserve: 0 } },
  },
};
const message: AgentMessage = {
  role: "user",
  content: "Remember cobalt orchard, 731 units.",
  timestamp: 1,
};
const fetchMock = vi.fn();

function preparation(): CompactionPreparation {
  return {
    firstKeptEntryId: "kept",
    messagesToSummarize: [message],
    turnPrefixMessages: [message],
    isSplitTurn: true,
    tokensBefore: 100,
    fileOps: { read: new Set(), written: new Set(), edited: new Set() },
    settings: { enabled: true, reserveTokens: 1000, keepRecentTokens: 100 },
  };
}

function completion(text: string | null, finish = "stop") {
  const chunks = [
    {
      id: "test",
      model: model.id,
      choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
    },
    { id: "test", model: model.id, choices: [{ index: 0, delta: {}, finish_reason: finish }] },
  ];
  return new Response(
    chunks.map((chunk) => "data: " + JSON.stringify(chunk) + "\n\n").join("") + "data: [DONE]\n\n",
    {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    },
  );
}

function requestBodies() {
  return fetchMock.mock.calls.map((call) => JSON.parse(String((call[1] as RequestInit).body)));
}

// The launcher's per-run policy declares each summarized model's configured
// level; the summarizer assumes none.
const summaryPolicy = JSON.stringify({
  version: 1,
  models: {
    "glm-5.2": { provider: "openrouter", wireId: "z-ai/glm-5.2", thinkingLevel: "high" },
    "selected-model": { provider: "openrouter", thinkingLevel: "high" },
  },
});
let launcherPolicy: string | undefined;

beforeEach(() => {
  launcherPolicy = process.env.MULTIVERSE_MODEL_POLICY;
  process.env.MULTIVERSE_MODEL_POLICY = summaryPolicy;
  fetchMock.mockReset();
  fetchMock.mockImplementation(async () => completion("Project cobalt orchard; 731 units."));
  vi.stubGlobal("fetch", fetchMock);
  __testing.setProviderRuntimeDepsForTest({
    prepareProviderExtraParams: ({ context }) => context.extraParams,
  });
});
afterEach(() => {
  vi.unstubAllGlobals();
  __testing.resetProviderRuntimeDepsForTest();
  process.env.MULTIVERSE_MODEL_POLICY = launcherPolicy;
});

it("routes both native history and split-turn summaries without changing other request fields", async () => {
  const params = { model, cfg, provider: model.provider, modelId: model.id };
  await compact(preparation(), resolveCompactionModel(params), "test-key");
  const routedBodies = requestBodies();
  expect(routedBodies).toHaveLength(2);
  expect(routedBodies.map((body) => body.provider)).toEqual([provider, provider]);
  fetchMock.mockClear();
  await compact(preparation(), model, "test-key");
  const ordinaryBodies = requestBodies();
  expect(routedBodies.map(({ provider: _routing, ...body }) => body)).toEqual(ordinaryBodies);
  expect(routedBodies.map((body) => body.max_completion_tokens)).toEqual([800, 500]);
  expect(routedBodies.map((body) => body.reasoning)).toEqual([
    { effort: "high" },
    { effort: "high" },
  ]);
  expect(model.compat).toBeUndefined();
});

it.each(["same", "new-model", "non-openrouter"])(
  "keeps the actual safeguard selected model and routing: %s",
  async (selection) => {
    const sessionManager = {
      getCwd: () => "/stub",
      getSessionDir: () => "/stub",
      getSessionId: () => "routing-test",
      getSessionFile: () => undefined,
      getLeafId: () => null,
      getLeafEntry: () => undefined,
      getEntry: () => undefined,
      getLabel: () => undefined,
      getBranch: () => [],
      getHeader: () => null,
      getEntries: () => [],
      getTree: () => [],
      getSessionName: () => undefined,
    } as Parameters<typeof buildEmbeddedExtensionFactories>[0]["sessionManager"];
    buildEmbeddedExtensionFactories({
      sessionManager,
      cfg,
      model,
      provider: model.provider,
      modelId: model.id,
    });
    expect(getCompactionSafeguardRuntime(sessionManager)?.model?.compat?.openRouterRouting).toEqual(
      provider,
    );
    let handler: ((event: unknown, ctx: unknown) => Promise<unknown>) | undefined;
    compactionSafeguardExtension({
      on: (name: string, callback: typeof handler) => {
        if (name === "session_before_compact") handler = callback;
      },
    } as unknown as ExtensionAPI);
    expect(handler).toBeDefined();
    const selectedModel =
      selection === "same"
        ? model
        : {
            ...model,
            id: "selected-model",
            contextWindow: 32000,
            provider: selection === "non-openrouter" ? "custom" : "openrouter",
            headers: { "x-selected-auth": "selected-header" },
          };
    const result = await handler!(
      { preparation: preparation(), customInstructions: "", signal: new AbortController().signal },
      {
        model: resolveCompactionModel({
          model: selectedModel,
          cfg,
          provider: selectedModel.provider,
          modelId: selectedModel.id,
        }),
        sessionManager,
        modelRegistry: { getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "test-key" }) },
      },
    );
    expect(result).toHaveProperty("compaction.summary");
    const bodies = requestBodies();
    expect(bodies).toHaveLength(2);
    expect(bodies.map((body) => body.model)).toEqual([selectedModel.id, selectedModel.id]);
    expect(bodies.map((body) => body.provider)).toEqual(
      selection === "non-openrouter" ? [undefined, undefined] : [provider, provider],
    );
    expect(bodies.map((body) => body.max_completion_tokens)).toEqual([800, 800]);
  },
);

it("uses ordinary global, model, and agent routing precedence without mutation", () => {
  const globalRouting = { only: ["global"] };
  const modelRouting = { only: ["model"] };
  const agentRouting = { only: ["agent"] };
  const config: OpenClawConfig = {
    agents: {
      defaults: {
        params: { provider: globalRouting },
        models: { ["openrouter/" + model.id]: { params: { provider: modelRouting } } },
      },
      list: [{ id: "custom", params: { provider: agentRouting } }],
    },
  };
  const before = JSON.stringify({ model, config });
  const params = { model, cfg: config, provider: model.provider, modelId: model.id };
  expect(resolveCompactionModel(params).compat?.openRouterRouting).toEqual(modelRouting);
  expect(
    resolveCompactionModel({ ...params, agentId: "custom" }).compat?.openRouterRouting,
  ).toEqual(agentRouting);
  expect(JSON.stringify({ model, config })).toBe(before);
});

it.each([undefined, null, "invalid", []].map((routing) => [routing]))(
  "leaves absent or invalid routing unchanged: %j",
  (routing) => {
    const config = { agents: { defaults: { params: { provider: routing } } } } as OpenClawConfig;
    expect(
      resolveCompactionModel({ model, cfg: config, provider: model.provider, modelId: model.id }),
    ).toBe(model);
  },
);

it("leaves non-OpenRouter models unchanged", () => {
  expect(resolveCompactionModel({ model, cfg, provider: "anthropic", modelId: model.id })).toBe(
    model,
  );
});

it.each([
  [null, "stop", ""],
  ["partial summary", "length", "partial summary"],
])("preserves native summary acceptance for %j / %s", async (text, finish, expected) => {
  fetchMock.mockImplementation(async () => completion(text, finish!));
  const routed = resolveCompactionModel({
    model,
    cfg,
    provider: model.provider,
    modelId: model.id,
  });
  expect(await generateSummary([message], routed, 1000, "test-key")).toBe(expected);
  expect(fetchMock).toHaveBeenCalledTimes(1);
});
