import { describe, expect, it, vi } from "vitest";
import type { OpenClawConfig } from "../config/types.openclaw.js";
import { planOpenClawModelsJsonWithDeps } from "./models-config.plan.js";
import type { ProviderConfig } from "./models-config.providers.js";

vi.mock("../plugins/provider-runtime.js", () => ({
  applyProviderNativeStreamingUsageCompatWithPlugin: () => undefined,
  normalizeProviderConfigWithPlugin: () => undefined,
  resolveProviderConfigApiKeyWithPlugin: () => undefined,
  resolveProviderSyntheticAuthWithPlugin: () => undefined,
}));

function provider(baseUrl: string): ProviderConfig {
  return {
    baseUrl,
    api: "openai-completions",
    models: [],
  };
}

async function plannedProviders(params: {
  cfg: OpenClawConfig;
  existingParsed?: unknown;
  implicitProviders?: Record<string, ProviderConfig>;
  sourceConfigForSecrets?: OpenClawConfig;
}) {
  const plan = await planOpenClawModelsJsonWithDeps(
    {
      cfg: params.cfg,
      sourceConfigForSecrets: params.sourceConfigForSecrets,
      agentDir: "/tmp/openclaw-no-vertex-plan",
      env: {},
      existingRaw: "",
      existingParsed: params.existingParsed ?? null,
    },
    {
      resolveImplicitProviders: async () => params.implicitProviders ?? {},
    },
  );
  expect(plan.action).toBe("write");
  if (plan.action !== "write") {
    throw new Error(`expected models.json write plan, got ${plan.action}`);
  }
  return JSON.parse(plan.contents).providers as Record<string, ProviderConfig>;
}

describe("models-config Vertex provider filter", () => {
  it("removes explicit and implicit Vertex providers after planning", async () => {
    const providers = await plannedProviders({
      cfg: {
        models: {
          mode: "replace",
          providers: {
            openai: provider("https://api.openai.com/v1"),
            "google-vertex": provider("https://google.example.com"),
            "google-vertex-compatible": provider("https://compatible.example.com"),
          },
        },
      },
      implicitProviders: {
        "anthropic-vertex": provider("https://anthropic.example.com"),
      },
    });

    expect(Object.keys(providers).toSorted()).toEqual(["google-vertex-compatible", "openai"]);
  });

  it("removes Vertex providers preserved from a stale merge-mode file", async () => {
    const providers = await plannedProviders({
      cfg: {
        models: {
          mode: "merge",
          providers: {},
        },
      },
      existingParsed: {
        providers: {
          "google-vertex": {
            ...provider("https://stale-google.example.com"),
            apiKey: "stale-google-secret",
          },
          "anthropic-vertex": {
            ...provider("https://stale-anthropic.example.com"),
            apiKey: "stale-anthropic-secret",
          },
          "anthropic-vertex-compatible": provider("https://compatible.example.com"),
        },
      },
      sourceConfigForSecrets: {
        models: {
          providers: {
            "google-vertex": {
              ...provider("https://stale-google.example.com"),
              apiKey: {
                source: "env",
                provider: "default",
                id: "GOOGLE_VERTEX_SECRET",
              },
            },
            "anthropic-vertex": {
              ...provider("https://stale-anthropic.example.com"),
              apiKey: {
                source: "env",
                provider: "default",
                id: "ANTHROPIC_VERTEX_SECRET",
              },
            },
          },
        },
      },
    });

    expect(Object.keys(providers)).toEqual(["anthropic-vertex-compatible"]);
    expect(JSON.stringify(providers)).not.toContain("stale-google-secret");
    expect(JSON.stringify(providers)).not.toContain("stale-anthropic-secret");
    expect(JSON.stringify(providers)).not.toContain("GOOGLE_VERTEX_SECRET");
    expect(JSON.stringify(providers)).not.toContain("ANTHROPIC_VERTEX_SECRET");
  });
});
