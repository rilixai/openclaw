import type { Model } from "@mariozechner/pi-ai";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

const ensureCustomApiRegistered = vi.fn();
const resolveProviderStreamFn = vi.fn();
const createTransportAwareStreamFnForModel = vi.fn();

vi.mock("./custom-api-registry.js", () => ({
  ensureCustomApiRegistered,
}));

vi.mock("./provider-transport-stream.js", () => ({
  createTransportAwareStreamFnForModel,
}));

vi.mock("../plugins/provider-runtime.js", () => ({
  resolveProviderStreamFn,
}));

let registerProviderStreamForModel: typeof import("./provider-stream.js").registerProviderStreamForModel;

function buildModel(provider: string): Model<"openai-completions"> {
  return {
    id: "test-model",
    name: "Test Model",
    api: "openai-completions",
    provider,
    baseUrl: "https://provider.example.com/v1",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 8192,
    maxTokens: 4096,
  };
}

describe("registerProviderStreamForModel", () => {
  beforeAll(async () => {
    ({ registerProviderStreamForModel } = await import("./provider-stream.js"));
  });

  beforeEach(() => {
    ensureCustomApiRegistered.mockReset();
    resolveProviderStreamFn.mockReset();
    createTransportAwareStreamFnForModel.mockReset();
  });

  it.each(["google-vertex", "anthropic-vertex"])(
    "rejects Vertex provider %s before central stream dispatch",
    (provider) => {
      expect(() => registerProviderStreamForModel({ model: buildModel(provider) })).toThrow(
        "Vertex AI routing is unsupported",
      );
      expect(resolveProviderStreamFn).not.toHaveBeenCalled();
      expect(createTransportAwareStreamFnForModel).not.toHaveBeenCalled();
      expect(ensureCustomApiRegistered).not.toHaveBeenCalled();
    },
  );

  it("matches Vertex provider ids exactly", () => {
    const model = buildModel("google-vertex-compatible");

    expect(registerProviderStreamForModel({ model })).toBeUndefined();
    expect(resolveProviderStreamFn).toHaveBeenCalledWith(
      expect.objectContaining({
        provider: "google-vertex-compatible",
      }),
    );
    expect(createTransportAwareStreamFnForModel).toHaveBeenCalledWith(model, expect.any(Object));
  });
});
