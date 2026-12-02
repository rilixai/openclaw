import type { SettingsManager } from "@mariozechner/pi-coding-agent";
import { z } from "zod";

const retrySettingsSchema = z
  .object({
    enabled: z.literal(true),
    maxRetries: z.number().int().nonnegative(),
    baseDelayMs: z.number().int().positive().max(2_147_483_647),
    maxBackoffMs: z.number().int().positive().max(2_147_483_647),
  })
  .strict()
  .refine((settings) => settings.maxBackoffMs >= settings.baseDelayMs);

export function applyPiRetrySettings(settingsManager: SettingsManager): void {
  const raw = process.env.MULTIVERSE_OPENCLAW_RETRY_SETTINGS;
  if (raw === undefined) {
    return;
  }
  // Configure Pi's per-generation retry, never the outer task loop. Keep the
  // provider Retry-After ceiling (maxDelayMs) independent of the sleep cap.
  const parsed = retrySettingsSchema.safeParse(JSON.parse(raw));
  if (!parsed.success) {
    throw new Error("Invalid MULTIVERSE_OPENCLAW_RETRY_SETTINGS");
  }
  settingsManager.applyOverrides({ retry: parsed.data });
}
