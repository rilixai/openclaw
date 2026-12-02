import { describe, expect, it, vi } from "vitest";
import { resolveModelFromRegistry } from "./media-tool-shared.js";

describe("resolveModelFromRegistry", () => {
  it.each(["google-vertex", "anthropic-vertex"])(
    "rejects Vertex provider %s before registry lookup",
    (provider) => {
      const find = vi.fn();

      expect(() =>
        resolveModelFromRegistry({
          modelRegistry: { find },
          provider,
          modelId: "vertex-model",
        }),
      ).toThrow("Vertex AI routing is unsupported");
      expect(find).not.toHaveBeenCalled();
    },
  );

  it("matches Vertex provider ids exactly", () => {
    const foundModel = {
      provider: "google-vertex-compatible",
      id: "compatible-model",
    };
    const find = vi.fn(() => foundModel);

    expect(
      resolveModelFromRegistry({
        modelRegistry: { find },
        provider: "google-vertex-compatible",
        modelId: "compatible-model",
      }),
    ).toBe(foundModel);
    expect(find).toHaveBeenCalledWith("google-vertex-compatible", "compatible-model");
  });

  it("normalizes provider and model refs before registry lookup", () => {
    const foundModel = { provider: "ollama", id: "qwen3.5:397b-cloud" };
    const find = vi.fn(() => foundModel);

    const result = resolveModelFromRegistry({
      modelRegistry: { find },
      provider: " OLLAMA ",
      modelId: " qwen3.5:397b-cloud ",
    });

    expect(find).toHaveBeenCalledWith("ollama", "qwen3.5:397b-cloud");
    expect(result).toBe(foundModel);
  });

  it("reports the normalized ref when the registry lookup misses", () => {
    const find = vi.fn(() => null);

    expect(() =>
      resolveModelFromRegistry({
        modelRegistry: { find },
        provider: " OLLAMA ",
        modelId: " qwen3.5:397b-cloud ",
      }),
    ).toThrow("Unknown model: ollama/qwen3.5:397b-cloud");
  });
});
