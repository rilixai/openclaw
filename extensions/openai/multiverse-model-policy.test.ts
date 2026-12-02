import type { ProviderRuntimeModel } from "openclaw/plugin-sdk/plugin-entry";
import { describe, expect, it, vi } from "vitest";
import { createProviderDynamicModelContext as createContext } from "../test-support/provider-model-test-helpers.js";

function createTemplateModel(id: string): ProviderRuntimeModel {
  return {
    id,
    name: id,
    provider: "openai",
    api: "openai-responses",
    baseUrl: "https://api.openai.com/v1",
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 400_000,
    contextTokens: 400_000,
    maxTokens: 128_000,
  } as ProviderRuntimeModel;
}

describe("OpenAI MultiVerse gateway contract", () => {
  it("preserves every declared field and separate context caps", async () => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          "gpt-contract-test": {
            provider: "openai",
            gatewayTemplate: "gpt-5.2",
            api: "openai-responses",
            baseUrl: "https://openai.example.test/v1",
            input: ["text"],
            contextTokens: 91_000,
            contextWindow: 92_000,
            maxTokens: 7_000,
            reasoning: false,
            cost: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4 },
          },
        },
      }),
    );
    vi.resetModules();
    try {
      const { resolveOpenAIGpt54ForwardCompatModel } = await import("./openai-provider.js");
      const model = resolveOpenAIGpt54ForwardCompatModel(
        createContext({
          provider: "openai",
          modelId: "gpt-contract-test",
          models: [createTemplateModel("gpt-5.2")],
        }),
      );
      expect(model).toMatchObject({
        id: "gpt-contract-test",
        api: "openai-responses",
        baseUrl: "https://openai.example.test/v1",
        input: ["text"],
        contextTokens: 91_000,
        contextWindow: 92_000,
        maxTokens: 7_000,
        reasoning: false,
        cost: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4 },
      });
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });
  it.each([
    ["catalog-known", "gpt-5.4"],
    ["configured unknown", "policy-only-model"],
  ])("applies limits to a %s row while preserving its route and metadata", async (_, id) => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          [id]: { provider: "openai", contextWindow: 92000, contextTokens: 91000, maxTokens: 7000 },
        },
      }),
    );
    vi.resetModules();
    try {
      const { buildOpenAIProvider } = await import("./openai-provider.js");
      const provider = buildOpenAIProvider();
      const model = { ...createTemplateModel(id), baseUrl: "https://regional.example.test/v1" };
      const original = structuredClone(model);
      const resolved = provider.normalizeResolvedModel?.({
        provider: "openai",
        modelId: id,
        model,
      });
      expect(resolved).toEqual({
        ...original,
        contextWindow: 92000,
        contextTokens: 91000,
        maxTokens: 7000,
      });
      expect(model).toEqual(original);
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });

  it.each([
    ["unregistered", {}],
    [
      "another provider",
      { "gpt-5.4": { provider: "openai-codex", contextWindow: 92000, maxTokens: 7000 } },
    ],
    ["limits absent", { "gpt-5.4": { provider: "openai", supportsSampling: false } }],
  ])("keeps catalog limits when %s", async (_, models) => {
    vi.stubEnv("MULTIVERSE_MODEL_POLICY", JSON.stringify({ version: 1, models }));
    vi.resetModules();
    try {
      const { buildOpenAIProvider } = await import("./openai-provider.js");
      const provider = buildOpenAIProvider();
      const model = createTemplateModel("gpt-5.4");
      expect(
        provider.normalizeResolvedModel?.({ provider: "openai", modelId: model.id, model }),
      ).toEqual(model);
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });

  it("leaves a different provider hook untouched even for a matching model id", async () => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          "gpt-5.4": { provider: "openai", contextWindow: 92000, maxTokens: 7000 },
        },
      }),
    );
    vi.resetModules();
    try {
      const { buildOpenAIProvider } = await import("./openai-provider.js");
      const provider = buildOpenAIProvider();
      const model = { ...createTemplateModel("gpt-5.4"), provider: "openai-codex" };
      expect(
        provider.normalizeResolvedModel?.({ provider: "openai-codex", modelId: model.id, model }),
      ).toBeUndefined();
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });

  it("uses the declared context window as the OpenAI context-token fallback", async () => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          "gpt-5.4": { provider: "openai", contextWindow: 1050000 },
        },
      }),
    );
    vi.resetModules();
    try {
      const { buildOpenAIProvider } = await import("./openai-provider.js");
      const model = createTemplateModel("gpt-5.4");
      expect(
        buildOpenAIProvider().normalizeResolvedModel?.({
          provider: "openai",
          modelId: model.id,
          model,
        }),
      ).toEqual({ ...model, contextWindow: 1050000, contextTokens: 1050000 });
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });
});
