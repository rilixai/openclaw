import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

const PROVIDER_ID = "anthropic-vertex";

export default definePluginEntry({
  id: PROVIDER_ID,
  name: "Anthropic Vertex Provider",
  description: "Placeholder plugin that registers no Anthropic Vertex provider",
  register() {
    // Vertex providers are intentionally unavailable in this runtime.
  },
});
