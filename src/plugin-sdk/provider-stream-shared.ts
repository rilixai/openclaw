import type { StreamFn } from "@mariozechner/pi-agent-core";
import { streamSimple } from "@mariozechner/pi-ai";
import { streamWithPayloadPatch } from "../agents/pi-embedded-runner/stream-payload-utils.js";
import { visitObjectContentBlocks } from "../shared/message-content-blocks.js";
import { normalizeLowercaseStringOrEmpty } from "../shared/string-coerce.js";
import type { ProviderRuntimeModel, ProviderWrapStreamFnContext } from "./plugin-entry.js";

export type ProviderStreamWrapperFactory =
  | ((streamFn: StreamFn | undefined) => StreamFn | undefined)
  | null
  | undefined
  | false;

export function composeProviderStreamWrappers(
  baseStreamFn: StreamFn | undefined,
  ...wrappers: ProviderStreamWrapperFactory[]
): StreamFn | undefined {
  return wrappers.reduce(
    (streamFn, wrapper) => (wrapper ? wrapper(streamFn) : streamFn),
    baseStreamFn,
  );
}

export function defaultToolStreamExtraParams(
  extraParams?: Record<string, unknown>,
): Record<string, unknown> {
  if (extraParams?.tool_stream !== undefined) {
    return extraParams;
  }
  return {
    ...extraParams,
    tool_stream: true,
  };
}

const HTML_ENTITY_RE = /&(?:amp|lt|gt|quot|apos|#39|#x[0-9a-f]+|#\d+);/i;

function decodeHtmlEntities(value: string): string {
  return value
    .replace(/&amp;/gi, "&")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/&apos;/gi, "'")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => String.fromCodePoint(Number.parseInt(hex, 16)))
    .replace(/&#(\d+);/gi, (_, dec) => String.fromCodePoint(Number.parseInt(dec, 10)));
}

export function decodeHtmlEntitiesInObject(value: unknown): unknown {
  if (typeof value === "string") {
    return HTML_ENTITY_RE.test(value) ? decodeHtmlEntities(value) : value;
  }
  if (Array.isArray(value)) {
    return value.map(decodeHtmlEntitiesInObject);
  }
  if (value && typeof value === "object") {
    const result: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      result[key] = decodeHtmlEntitiesInObject(entry);
    }
    return result;
  }
  return value;
}

function decodeToolCallArgumentsHtmlEntitiesInMessage(message: unknown): void {
  visitObjectContentBlocks(message, (block) => {
    const typedBlock = block as { type?: unknown; arguments?: unknown };
    if (typedBlock.type !== "toolCall" || !typedBlock.arguments) {
      return;
    }
    if (typeof typedBlock.arguments === "object") {
      typedBlock.arguments = decodeHtmlEntitiesInObject(typedBlock.arguments);
    }
  });
}

export function wrapStreamMessageObjects(
  stream: ReturnType<typeof streamSimple>,
  transformMessage: (message: unknown) => void,
): ReturnType<typeof streamSimple> {
  const originalResult = stream.result.bind(stream);
  stream.result = async () => {
    const message = await originalResult();
    transformMessage(message);
    return message;
  };

  const originalAsyncIterator = stream[Symbol.asyncIterator].bind(stream);
  (stream as { [Symbol.asyncIterator]: typeof originalAsyncIterator })[Symbol.asyncIterator] =
    function () {
      const iterator = originalAsyncIterator();
      return {
        async next() {
          const result = await iterator.next();
          if (!result.done && result.value && typeof result.value === "object") {
            const event = result.value as { partial?: unknown; message?: unknown };
            transformMessage(event.partial);
            transformMessage(event.message);
          }
          return result;
        },
        async return(value?: unknown) {
          return iterator.return?.(value) ?? { done: true as const, value: undefined };
        },
        async throw(error?: unknown) {
          return iterator.throw?.(error) ?? { done: true as const, value: undefined };
        },
      };
    };
  return stream;
}

export function createHtmlEntityToolCallArgumentDecodingWrapper(
  baseStreamFn: StreamFn | undefined,
): StreamFn {
  const underlying = baseStreamFn ?? streamSimple;
  return (model, context, options) => {
    const maybeStream = underlying(model, context, options);
    if (maybeStream && typeof maybeStream === "object" && "then" in maybeStream) {
      return Promise.resolve(maybeStream).then((stream) =>
        wrapStreamMessageObjects(stream, decodeToolCallArgumentsHtmlEntitiesInMessage),
      );
    }
    return wrapStreamMessageObjects(maybeStream, decodeToolCallArgumentsHtmlEntitiesInMessage);
  };
}

export function createPayloadPatchStreamWrapper(
  baseStreamFn: StreamFn | undefined,
  patchPayload: (params: {
    payload: Record<string, unknown>;
    model: Parameters<StreamFn>[0];
  }) => void,
): StreamFn {
  const underlying = baseStreamFn ?? streamSimple;
  return (model, context, options) =>
    streamWithPayloadPatch(underlying, model, context, options, (payload) =>
      patchPayload({ payload, model }),
    );
}

export type GoogleThinkingLevel = "MINIMAL" | "LOW" | "MEDIUM" | "HIGH";
export type GoogleThinkingInputLevel =
  | "off"
  | "minimal"
  | "low"
  | "medium"
  | "adaptive"
  | "high"
  | "max"
  | "xhigh";

// Gemini 2.5 Pro only works in thinking mode and rejects thinkingBudget=0 with
// "Budget 0 is invalid. This model only works in thinking mode."
export function isGoogleThinkingRequiredModel(modelId: string): boolean {
  return normalizeLowercaseStringOrEmpty(modelId).includes("gemini-2.5-pro");
}

export function isGoogleGemini3ProModel(modelId: string): boolean {
  const normalized = normalizeLowercaseStringOrEmpty(modelId);
  return /(?:^|\/)gemini-(?:3(?:\.\d+)?-pro|pro-latest)(?:-|$)/.test(normalized);
}

// Model policy is supplied by the repository launcher for each run.
export type MultiverseModelPolicy = {
  provider?: string;
  supportsSampling?: boolean;
  thinkingEfforts?: string[];
  adaptiveThinking?: "supported" | "required";
  gatewayTemplate?: string;
  api?: string;
  baseUrl?: string;
  input?: Array<"text" | "image">;
  contextTokens?: number;
  contextWindow?: number;
  maxTokens?: number;
  reasoning?: boolean;
  cost?: { input: number; output: number; cacheRead: number; cacheWrite: number };
  preserveThinking?: boolean;
  thinkingLevel?: string;
  requestTemperature?: number;
  thinkingBudgetTokens?: number;
  requestMaxTokens?: number;
  effortWithBudget?: boolean;
};

// Plugins catch ordinary import errors and continue loading. A missing policy
// must stop startup, rather than silently disable request shaping.
function multiversePolicyError(): never {
  console.error("Missing or invalid MULTIVERSE_MODEL_POLICY; use the repository launcher");
  process.exit(78);
}

const MV_MODEL_POLICY: Record<string, MultiverseModelPolicy> = (() => {
  const input = process.env["MULTIVERSE_MODEL_POLICY"];
  if (!input) return multiversePolicyError();
  try {
    const parsed = JSON.parse(input);
    if (parsed?.version !== 1 || !parsed.models || typeof parsed.models !== "object" || Array.isArray(parsed.models)) {
      return multiversePolicyError();
    }
    return parsed.models;
  } catch {
    return multiversePolicyError();
  }
})();

/** Policy for a model id, accepting bare or `provider/`-qualified ids. */
export function multiverseModelPolicy(
  modelId: string | undefined,
): MultiverseModelPolicy | undefined {
  const key = String(modelId ?? "")
    .trim()
    .toLowerCase()
    .split("/")
    .pop();
  return key ? MV_MODEL_POLICY[key] : undefined;
}

/** Apply declared limits and reasoning after catalog/dynamic resolution, without replacing routes. */
export function applyMultiverseModelLimits(model: ProviderRuntimeModel): ProviderRuntimeModel {
  const policy = multiverseModelPolicy(model.id);
  const provider = normalizeLowercaseStringOrEmpty(model.provider);
  if (!policy || policy.provider !== provider) {
    return model;
  }
  const contextTokens =
    policy.contextTokens ?? (provider === "openai" ? policy.contextWindow : undefined);
  return {
    ...model,
    ...(policy.contextWindow === undefined ? {} : { contextWindow: policy.contextWindow }),
    ...(contextTokens === undefined ? {} : { contextTokens }),
    ...(policy.maxTokens === undefined ? {} : { maxTokens: policy.maxTokens }),
    // The registration, not the catalog, says whether the model thinks. A
    // non-thinking one then gets no thinking configuration on the wire.
    ...(typeof policy.reasoning === "boolean" ? { reasoning: policy.reasoning } : {}),
  };
}

/** Every described model, for attestation tests that must not restate ids. */
export function multiverseModelPolicyEntries(): Array<[string, MultiverseModelPolicy]> {
  return Object.entries(MV_MODEL_POLICY);
}

/**
 * Whether the registration for `provider/modelId` declares `effort`: on its
 * ladder, or as its configured level (validated against the declared or
 * provider-default ladder at launch).
 */
export function multiverseDeclaresThinkingEffort(
  provider: string | undefined,
  modelId: string | undefined,
  effort: string | undefined,
): boolean {
  const policy = multiverseModelPolicy(modelId);
  return Boolean(
    effort &&
      policy?.provider === normalizeLowercaseStringOrEmpty(provider) &&
      (policy.thinkingEfforts?.includes(effort) || policy.thinkingLevel === effort),
  );
}

const SAMPLING_KEYS = ["temperature", "top_p", "top_k"] as const;
const GOOGLE_SAMPLING_KEYS = ["temperature", "topP", "topK"] as const;

/**
 * Registry request policy applied to every provider's final payload.
 *
 * - Effort: the runtime maps a thinking level onto a provider effort through
 *   id lists (and collapses "max" into "xhigh"), so a declared rung those
 *   lists predate is silently lowered. When the selected level is on the
 *   registry ladder, the outgoing effort field carries exactly that level.
 * - Sampling: a registration with supportsSampling=false never receives
 *   temperature/top_p/top_k, whichever provider transport built the request.
 * - Anthropic forbids sampling parameters alongside extended or adaptive
 *   thinking, so an Anthropic request with thinking on carries none.
 */
export function applyMultiverseRequestPolicy(
  payload: Record<string, unknown>,
  params: { provider: string; modelId: string; thinkingLevel?: string },
): void {
  const level = params.thinkingLevel;
  if (multiverseDeclaresThinkingEffort(params.provider, params.modelId, level)) {
    const outputConfig = payload.output_config as Record<string, unknown> | undefined;
    if (outputConfig && typeof outputConfig === "object" && "effort" in outputConfig) {
      outputConfig.effort = level;
    }
    const reasoning = payload.reasoning as Record<string, unknown> | undefined;
    if (reasoning && typeof reasoning === "object" && "effort" in reasoning) {
      reasoning.effort = level;
    }
    if (typeof payload.reasoning_effort === "string") {
      payload.reasoning_effort = level;
    }
  }
  const policy = multiverseModelPolicy(params.modelId);
  // A manual-budget Claude registration declares its thinking budget (and
  // output cap) instead of a level; the runtime's level-to-budget table must
  // not replace it. An effort accompanies the budget only when declared.
  const manual = payload.thinking as Record<string, unknown> | undefined;
  if (
    policy?.provider === normalizeLowercaseStringOrEmpty(params.provider) &&
    typeof policy.thinkingBudgetTokens === "number" &&
    manual &&
    typeof manual === "object" &&
    manual.type === "enabled"
  ) {
    manual.budget_tokens = policy.thinkingBudgetTokens;
    if (typeof policy.requestMaxTokens === "number") {
      payload.max_tokens = policy.requestMaxTokens;
    }
    if (policy.effortWithBudget && level) {
      payload.output_config = {
        ...(payload.output_config as Record<string, unknown> | undefined),
        effort: level,
      };
    }
  }
  const noSampling =
    policy?.provider === normalizeLowercaseStringOrEmpty(params.provider) &&
    policy.supportsSampling === false;
  const thinking = payload.thinking as { type?: unknown } | undefined;
  const anthropicThinking =
    !!thinking && typeof thinking === "object" && thinking.type !== "disabled";
  if (noSampling || anthropicThinking) {
    for (const key of SAMPLING_KEYS) {
      delete payload[key];
    }
  }
  const generationConfig = payload.generationConfig as Record<string, unknown> | undefined;
  if (noSampling && generationConfig && typeof generationConfig === "object") {
    for (const key of GOOGLE_SAMPLING_KEYS) {
      delete generationConfig[key];
    }
  }
}

// The vendored summarizer (pi-coding-agent compaction.js) calls the model
// outside every stream wrapper; it applies this same request policy through
// the hook (onPayload), so summaries follow the registration like turns do.
(globalThis as Record<symbol, unknown>)[Symbol.for("io.multiverse.openclaw.request-policy")] =
  applyMultiverseRequestPolicy;

export function createMultiverseRequestPolicyWrapper(
  baseStreamFn: StreamFn | undefined,
  params: { provider: string; modelId: string; thinkingLevel?: string },
): StreamFn | undefined {
  if (!baseStreamFn) {
    return baseStreamFn;
  }
  return (model, context, options) =>
    streamWithPayloadPatch(baseStreamFn, model, context, options, (payload) =>
      applyMultiverseRequestPolicy(payload, params),
    );
}

function multiverseThinkingEfforts(modelId: string | undefined): string[] | undefined {
  // Only a Google entry describes a Gemini thinking-level ladder; Claude and
  // OpenAI entries carry effort ladders too.
  const policy = multiverseModelPolicy(modelId);
  return policy?.provider === "google" ? policy.thinkingEfforts : undefined;
}

export function isGoogleGemini3FlashModel(modelId: string): boolean {
  const normalized = normalizeLowercaseStringOrEmpty(modelId);
  // A registered model whose policy declares an effort ladder is a
  // thinking-level model even when its id postdates the pattern below.
  if (multiverseThinkingEfforts(normalized)) {
    return true;
  }
  return /(?:^|\/)gemini-(?:3(?:\.\d+)?-flash|flash(?:-lite)?-latest)(?:-|$)/.test(normalized);
}

export function isGoogleGemini3ThinkingLevelModel(modelId: string): boolean {
  return isGoogleGemini3ProModel(modelId) || isGoogleGemini3FlashModel(modelId);
}

// A registered ladder is exact: a level on it is sent as itself, "off" sends
// no level at all, and anything else fails the request -- never a remap to a
// neighbouring rung (the launcher already refuses an out-of-ladder selection).
function resolveDeclaredGoogleThinkingLevel(
  modelId: string,
  ladder: string[],
  params: { thinkingLevel?: GoogleThinkingInputLevel; thinkingBudget?: number },
): GoogleThinkingLevel | undefined {
  let level: string | undefined = params.thinkingLevel;
  if (level === undefined && typeof params.thinkingBudget === "number") {
    level =
      params.thinkingBudget <= 0
        ? "off"
        : params.thinkingBudget <= 2048
          ? "low"
          : params.thinkingBudget <= 8192
            ? "medium"
            : "high";
  }
  if (level === undefined || level === "off") {
    return undefined;
  }
  if (level === "adaptive") {
    level = "medium";
  }
  if (!ladder.includes(level)) {
    throw new Error(
      `MultiVerse: thinking level "${level}" is outside the registered ladder` +
        ` [${ladder.join(", ")}] for ${modelId}`,
    );
  }
  return level.toUpperCase() as GoogleThinkingLevel;
}

export function resolveGoogleGemini3ThinkingLevel(params: {
  modelId?: string;
  thinkingLevel?: GoogleThinkingInputLevel;
  thinkingBudget?: number;
}): GoogleThinkingLevel | undefined {
  if (typeof params.modelId !== "string") {
    return undefined;
  }
  const declared = multiverseThinkingEfforts(params.modelId);
  if (declared) {
    return resolveDeclaredGoogleThinkingLevel(params.modelId, declared, params);
  }
  if (isGoogleGemini3ProModel(params.modelId)) {
    switch (params.thinkingLevel) {
      case "off":
      case "minimal":
      case "low":
        return "LOW";
      case "medium":
      case "adaptive":
      case "high":
      case "max":
      case "xhigh":
        return "HIGH";
    }
    if (typeof params.thinkingBudget === "number") {
      return params.thinkingBudget <= 2048 ? "LOW" : "HIGH";
    }
    return undefined;
  }
  if (!isGoogleGemini3FlashModel(params.modelId)) {
    return undefined;
  }
  switch (params.thinkingLevel) {
    case "off":
    case "minimal":
      return "MINIMAL";
    case "low":
      return "LOW";
    case "medium":
    case "adaptive":
      return "MEDIUM";
    case "high":
    case "max":
    case "xhigh":
      return "HIGH";
  }
  if (typeof params.thinkingBudget !== "number") {
    return undefined;
  }
  if (params.thinkingBudget <= 0) {
    return "MINIMAL";
  }
  if (params.thinkingBudget <= 2048) {
    return "LOW";
  }
  if (params.thinkingBudget <= 8192) {
    return "MEDIUM";
  }
  return "HIGH";
}

export function stripInvalidGoogleThinkingBudget(params: {
  thinkingConfig: Record<string, unknown>;
  modelId?: string;
}): boolean {
  if (
    params.thinkingConfig.thinkingBudget !== 0 ||
    typeof params.modelId !== "string" ||
    !isGoogleThinkingRequiredModel(params.modelId)
  ) {
    return false;
  }
  delete params.thinkingConfig.thinkingBudget;
  return true;
}

function isGemma4Model(modelId: string): boolean {
  return normalizeLowercaseStringOrEmpty(modelId).startsWith("gemma-4");
}

function mapThinkLevelToGemma4ThinkingLevel(
  thinkingLevel?: GoogleThinkingInputLevel,
): "MINIMAL" | "HIGH" | undefined {
  switch (thinkingLevel) {
    case "off":
      return undefined;
    case "minimal":
    case "low":
      return "MINIMAL";
    case "medium":
    case "adaptive":
    case "high":
    case "max":
    case "xhigh":
      return "HIGH";
    default:
      return undefined;
  }
}

function normalizeGemma4ThinkingLevel(value: unknown): "MINIMAL" | "HIGH" | undefined {
  if (typeof value !== "string") {
    return undefined;
  }
  switch (value.trim().toUpperCase()) {
    case "MINIMAL":
    case "LOW":
      return "MINIMAL";
    case "MEDIUM":
    case "HIGH":
      return "HIGH";
    default:
      return undefined;
  }
}

export function sanitizeGoogleThinkingPayload(params: {
  payload: unknown;
  modelId?: string;
  thinkingLevel?: GoogleThinkingInputLevel;
}): void {
  if (!params.payload || typeof params.payload !== "object") {
    return;
  }
  const payloadObj = params.payload as Record<string, unknown>;
  sanitizeGoogleThinkingConfigContainer({
    container: payloadObj.config,
    modelId: params.modelId,
    thinkingLevel: params.thinkingLevel,
  });
  sanitizeGoogleThinkingConfigContainer({
    container: payloadObj.generationConfig,
    modelId: params.modelId,
    thinkingLevel: params.thinkingLevel,
  });
}

function sanitizeGoogleThinkingConfigContainer(params: {
  container: unknown;
  modelId?: string;
  thinkingLevel?: GoogleThinkingInputLevel;
}): void {
  if (!params.container || typeof params.container !== "object") {
    return;
  }
  const configObj = params.container as Record<string, unknown>;
  const thinkingConfig = configObj.thinkingConfig;
  if (!thinkingConfig || typeof thinkingConfig !== "object") {
    return;
  }
  const thinkingConfigObj = thinkingConfig as Record<string, unknown>;

  if (typeof params.modelId === "string" && isGemma4Model(params.modelId)) {
    const normalizedThinkingLevel = normalizeGemma4ThinkingLevel(thinkingConfigObj.thinkingLevel);
    const explicitMappedLevel = mapThinkLevelToGemma4ThinkingLevel(params.thinkingLevel);
    const disabledViaBudget =
      typeof thinkingConfigObj.thinkingBudget === "number" && thinkingConfigObj.thinkingBudget <= 0;
    const hadThinkingBudget = thinkingConfigObj.thinkingBudget !== undefined;
    delete thinkingConfigObj.thinkingBudget;

    if (
      params.thinkingLevel === "off" ||
      (disabledViaBudget && explicitMappedLevel === undefined && !normalizedThinkingLevel)
    ) {
      delete thinkingConfigObj.thinkingLevel;
      if (Object.keys(thinkingConfigObj).length === 0) {
        delete configObj.thinkingConfig;
      }
      return;
    }

    const mappedLevel =
      explicitMappedLevel ?? normalizedThinkingLevel ?? (hadThinkingBudget ? "MINIMAL" : undefined);

    if (mappedLevel) {
      thinkingConfigObj.thinkingLevel = mappedLevel;
    }
    return;
  }

  const thinkingBudget = thinkingConfigObj.thinkingBudget;

  if (typeof params.modelId === "string" && isGoogleGemini3ThinkingLevelModel(params.modelId)) {
    const mappedLevel = resolveGoogleGemini3ThinkingLevel({
      modelId: params.modelId,
      thinkingLevel: params.thinkingLevel,
      thinkingBudget: typeof thinkingBudget === "number" ? thinkingBudget : undefined,
    });
    delete thinkingConfigObj.thinkingBudget;
    if (mappedLevel) {
      thinkingConfigObj.thinkingLevel = mappedLevel;
    }
    if (Object.keys(thinkingConfigObj).length === 0) {
      delete configObj.thinkingConfig;
    }
    return;
  }

  if (
    stripInvalidGoogleThinkingBudget({ thinkingConfig: thinkingConfigObj, modelId: params.modelId })
  ) {
    if (Object.keys(thinkingConfigObj).length === 0) {
      delete configObj.thinkingConfig;
    }
    return;
  }

  if (typeof thinkingBudget !== "number" || thinkingBudget >= 0) {
    return;
  }

  // pi-ai can emit thinkingBudget=-1 for some Google model IDs; a negative budget
  // is invalid for Google-compatible backends and can lead to malformed handling.
  delete thinkingConfigObj.thinkingBudget;
  if (Object.keys(thinkingConfigObj).length === 0) {
    delete configObj.thinkingConfig;
  }
}

export function createGoogleThinkingPayloadWrapper(
  baseStreamFn: StreamFn | undefined,
  thinkingLevel?: GoogleThinkingInputLevel,
): StreamFn {
  return createPayloadPatchStreamWrapper(baseStreamFn, ({ payload, model }) => {
    if (model.api === "google-generative-ai") {
      sanitizeGoogleThinkingPayload({
        payload,
        modelId: model.id,
        thinkingLevel,
      });
    }
  });
}

export function createGoogleThinkingStreamWrapper(
  ctx: ProviderWrapStreamFnContext,
): NonNullable<ProviderWrapStreamFnContext["streamFn"]> {
  return createGoogleThinkingPayloadWrapper(ctx.streamFn, ctx.thinkingLevel);
}

export {
  applyAnthropicPayloadPolicyToParams,
  resolveAnthropicPayloadPolicy,
} from "../agents/anthropic-payload-policy.js";
export {
  buildCopilotDynamicHeaders,
  hasCopilotVisionInput,
} from "../agents/copilot-dynamic-headers.js";
export { applyAnthropicEphemeralCacheControlMarkers } from "../agents/pi-embedded-runner/anthropic-cache-control-payload.js";
export {
  createBedrockNoCacheWrapper,
  isAnthropicBedrockModel,
} from "../agents/pi-embedded-runner/bedrock-stream-wrappers.js";
export {
  createMoonshotThinkingWrapper,
  resolveMoonshotThinkingType,
} from "../agents/pi-embedded-runner/moonshot-thinking-stream-wrappers.js";
export { streamWithPayloadPatch };
export {
  createToolStreamWrapper,
  createZaiToolStreamWrapper,
} from "../agents/pi-embedded-runner/zai-stream-wrappers.js";
