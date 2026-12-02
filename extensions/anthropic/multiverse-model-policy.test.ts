import type { ProviderRuntimeModel } from "openclaw/plugin-sdk/plugin-entry";
import { describe, expect, it, vi } from "vitest";
import { createProviderDynamicModelContext as createContext } from "../test-support/provider-model-test-helpers.js";

function createTemplateModel(id: string): ProviderRuntimeModel {
  return {
    id,
    name: id,
    provider: "anthropic",
    api: "anthropic-messages",
    baseUrl: "https://api.anthropic.com",
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 200_000,
    maxTokens: 64_000,
  } as ProviderRuntimeModel;
}

describe("Anthropic MultiVerse gateway contract", () => {
  it("applies every declared provider contract field", async () => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          "claude-contract-test": {
            provider: "anthropic",
            gatewayTemplate: "claude-sonnet-4-5",
            api: "anthropic-messages",
            baseUrl: "https://anthropic.example.test/v1",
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
      const { resolveAnthropicForwardCompatModel } = await import("./register.runtime.js");
      const model = resolveAnthropicForwardCompatModel(
        createContext({
          provider: "anthropic",
          modelId: "claude-contract-test",
          models: [createTemplateModel("claude-sonnet-4-5")],
        }),
      );
      expect(model).toMatchObject({
        id: "claude-contract-test",
        api: "anthropic-messages",
        baseUrl: "https://anthropic.example.test",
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
    ["catalog-known", "claude-sonnet-4-6"],
    ["configured unknown", "policy-only-model"],
  ])("applies limits to a %s row while preserving its route and metadata", async (_, id) => {
    vi.stubEnv(
      "MULTIVERSE_MODEL_POLICY",
      JSON.stringify({
        version: 1,
        models: {
          [id]: {
            provider: "anthropic",
            contextWindow: 92000,
            contextTokens: 91000,
            maxTokens: 7000,
          },
        },
      }),
    );
    vi.resetModules();
    try {
      const { buildAnthropicProvider } = await import("./register.runtime.js");
      const provider = buildAnthropicProvider();
      const model = { ...createTemplateModel(id), baseUrl: "https://regional.example.test/v1" };
      const original = structuredClone(model);
      const resolved = provider.normalizeResolvedModel?.({
        provider: "anthropic",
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
      { "claude-sonnet-4-6": { provider: "claude-cli", contextWindow: 92000, maxTokens: 7000 } },
    ],
    ["limits absent", { "claude-sonnet-4-6": { provider: "anthropic", supportsSampling: false } }],
  ])("keeps catalog limits when %s", async (_, models) => {
    vi.stubEnv("MULTIVERSE_MODEL_POLICY", JSON.stringify({ version: 1, models }));
    vi.resetModules();
    try {
      const { buildAnthropicProvider } = await import("./register.runtime.js");
      const provider = buildAnthropicProvider();
      const model = createTemplateModel("claude-sonnet-4-6");
      expect(
        provider.normalizeResolvedModel?.({ provider: "anthropic", modelId: model.id, model }),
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
          "claude-sonnet-4-6": { provider: "anthropic", contextWindow: 92000, maxTokens: 7000 },
        },
      }),
    );
    vi.resetModules();
    try {
      const { buildAnthropicProvider } = await import("./register.runtime.js");
      const provider = buildAnthropicProvider();
      const model = { ...createTemplateModel("claude-sonnet-4-6"), provider: "claude-cli" };
      expect(
        provider.normalizeResolvedModel?.({ provider: "claude-cli", modelId: model.id, model }),
      ).toBeUndefined();
    } finally {
      vi.unstubAllEnvs();
      vi.resetModules();
    }
  });
});
