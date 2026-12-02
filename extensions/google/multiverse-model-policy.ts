// MultiVerse: re-export of the single policy reader that lives in the plugin
// SDK (src/plugin-sdk/provider-stream-shared.ts). Kept as a module so the
// Google extension's imports read naturally; there is exactly one loader and
// one launcher-supplied policy.
export {
  multiverseModelPolicy,
  multiverseModelPolicyEntries,
} from "openclaw/plugin-sdk/provider-stream-shared";
export type { MultiverseModelPolicy } from "openclaw/plugin-sdk/provider-stream-shared";
