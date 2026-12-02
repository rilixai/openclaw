import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { registerProviderPlugin } from "../../test/helpers/plugins/provider-registration.js";
import anthropicVertexPlugin from "./index.js";

describe("anthropic-vertex placeholder plugin", () => {
  it("is neither a provider, enabled by default, nor provider-discoverable", () => {
    const manifest = JSON.parse(
      readFileSync(new URL("./openclaw.plugin.json", import.meta.url), "utf8"),
    ) as Record<string, unknown>;

    expect(manifest.enabledByDefault).toBe(false);
    expect(manifest).not.toHaveProperty("providers");
    expect(manifest).not.toHaveProperty("providerDiscoveryEntry");
    expect(manifest).not.toHaveProperty("nonSecretAuthMarkers");
  });

  it("registers no provider surface", async () => {
    const registered = await registerProviderPlugin({
      plugin: anthropicVertexPlugin,
      id: "anthropic-vertex",
      name: "Anthropic Vertex Placeholder",
    });

    expect(registered.providers).toEqual([]);
  });
});
