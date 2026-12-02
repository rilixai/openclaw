import type { StreamFn } from "@mariozechner/pi-agent-core";
import {
  createAssistantMessageEventStream,
  type AssistantMessage,
  type Context,
  type Model,
} from "@mariozechner/pi-ai";
import {
  AuthStorage,
  createAgentSession,
  createExtensionRuntime,
  ModelRegistry,
  SessionManager,
  SettingsManager,
  type AgentSession,
  type AgentSessionEvent,
  type ResourceLoader,
} from "@mariozechner/pi-coding-agent";
import { Type } from "@sinclair/typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import { applyPiRetrySettings } from "./pi-retry-settings.js";

const retryEnv = "MULTIVERSE_OPENCLAW_RETRY_SETTINGS";
const retrySettings = {
  enabled: true,
  maxRetries: 9,
  baseDelayMs: 1_000,
  maxBackoffMs: 30_000,
};
const model: Model<"google-generative-ai"> = {
  api: "google-generative-ai",
  provider: "google",
  id: "gemini-3.8-flash",
  name: "Gemini retry fixture",
  baseUrl: "https://example.invalid",
  reasoning: false,
  input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 1_048_576,
  maxTokens: 65_536,
};

function assistant(
  content: AssistantMessage["content"],
  stopReason: AssistantMessage["stopReason"],
): AssistantMessage {
  return {
    role: "assistant",
    content,
    stopReason,
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    timestamp: 1,
  };
}

function resourceLoader(): ResourceLoader {
  const extensions = { extensions: [], errors: [], runtime: createExtensionRuntime() };
  return {
    getExtensions: () => extensions,
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => "Complete the requested mutation once.",
    getAppendSystemPrompt: () => [],
    extendResources: () => {},
    reload: async () => {},
  };
}

const sessions: AgentSession[] = [];

async function retryFixture(errorsBeforeSuccess: number) {
  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false },
    retry: { maxDelayMs: 60_000 },
  });
  applyPiRetrySettings(settingsManager);
  const authStorage = AuthStorage.inMemory({ google: { type: "api_key", key: "test-key" } });
  const sessionManager = SessionManager.inMemory(process.cwd());
  const mutate = vi.fn(async () => ({
    content: [{ type: "text" as const, text: "mutation committed" }],
    details: { committed: true },
  }));
  const { session } = await createAgentSession({
    cwd: process.cwd(),
    agentDir: process.cwd(),
    authStorage,
    modelRegistry: ModelRegistry.inMemory(authStorage),
    settingsManager,
    sessionManager,
    model,
    tools: [],
    customTools: [
      {
        name: "record_mutation",
        label: "Record mutation",
        description: "Commit the requested state change.",
        parameters: Type.Object({}),
        execute: mutate,
      },
    ],
    resourceLoader: resourceLoader(),
  });
  sessions.push(session);
  const contexts: Context[] = [];
  const transportRetryLimits: Array<number | undefined> = [];
  let errors = 0;
  const stream = vi.fn<StreamFn>((_model, context, options) => {
    contexts.push({ ...context, messages: structuredClone(context.messages) });
    transportRetryLimits.push(options?.maxRetryDelayMs);
    const hasMutation = context.messages.some((message) => message.role === "toolResult");
    let message: AssistantMessage;
    if (!hasMutation) {
      message = assistant(
        [{ type: "toolCall", id: "mutation-1", name: "record_mutation", arguments: {} }],
        "toolUse",
      );
    } else if (errors < errorsBeforeSuccess) {
      errors += 1;
      message = {
        ...assistant([], "error"),
        errorMessage: "Google Generative AI API error (429): quota exceeded",
      };
    } else {
      message = assistant([{ type: "text", text: "Mutation completed." }], "stop");
    }
    const events = createAssistantMessageEventStream();
    if (message.stopReason === "error") {
      events.push({ type: "error", reason: "error", error: message });
    } else if (message.stopReason === "stop" || message.stopReason === "toolUse") {
      events.push({ type: "done", reason: message.stopReason, message });
    } else {
      throw new Error(`Unexpected fixture stop reason: ${message.stopReason}`);
    }
    events.end();
    return events;
  });
  session.agent.streamFn = stream;
  const events: AgentSessionEvent[] = [];
  session.subscribe((event) => events.push(event));
  return {
    session,
    sessionManager,
    mutate,
    stream,
    contexts,
    transportRetryLimits,
    events,
    resetProviderFailures: () => {
      errors = 0;
    },
  };
}

afterEach(async () => {
  for (const session of sessions.splice(0)) {
    await session.abort();
    session.dispose();
  }
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

describe("applyPiRetrySettings", () => {
  it("leaves native settings unchanged when the trusted override is absent", () => {
    vi.stubEnv(retryEnv, undefined);
    const manager = SettingsManager.inMemory({ retry: { maxRetries: 2, baseDelayMs: 250 } });
    const before = manager.getRetrySettings();
    applyPiRetrySettings(manager);
    expect(manager.getRetrySettings()).toEqual(before);
  });

  it("applies the native retry budget without changing the provider retry-after limit", () => {
    vi.stubEnv(retryEnv, JSON.stringify(retrySettings));
    const manager = SettingsManager.inMemory({ retry: { maxDelayMs: 60_000 } });
    applyPiRetrySettings(manager);
    expect(manager.getRetrySettings()).toMatchObject({ ...retrySettings, maxDelayMs: 60_000 });
  });

  it.each(["not json", "null", "[]", '{"enabled":"yes"}', '{"maxRetries":-1}'])(
    "rejects malformed trusted settings: %s",
    (value) => {
      vi.stubEnv(retryEnv, value);
      expect(() => applyPiRetrySettings(SettingsManager.inMemory())).toThrow();
    },
  );
});

describe("Pi native retry continuation", () => {
  it("keeps prompt pending through five 429 errors and resumes after the existing mutation", async () => {
    vi.stubEnv(retryEnv, JSON.stringify(retrySettings));
    vi.useFakeTimers();
    const fixture = await retryFixture(5);
    let resolved = false;
    const prompt = fixture.session.prompt("Record the mutation once.").then(() => {
      resolved = true;
    });
    await vi.advanceTimersByTimeAsync(1_000);
    expect(resolved, JSON.stringify(fixture.session.messages)).toBe(false);
    await vi.runAllTimersAsync();
    await prompt;

    expect(fixture.mutate).toHaveBeenCalledTimes(1);
    expect(fixture.stream).toHaveBeenCalledTimes(7);
    expect(fixture.session.messages.at(-1)).toMatchObject({ stopReason: "stop" });
    expect(
      fixture.sessionManager
        .getEntries()
        .filter((entry) => entry.type === "message" && entry.message.role === "user"),
    ).toHaveLength(1);
    for (const context of fixture.contexts.slice(1)) {
      expect(context.messages.filter((message) => message.role === "user")).toHaveLength(1);
      expect(context.messages.filter((message) => message.role === "toolResult")).toHaveLength(1);
    }
    expect(fixture.transportRetryLimits.every((limit) => limit === 60_000)).toBe(true);
  });

  it("exhausts ten provider attempts without adding another user prompt or repeating the mutation", async () => {
    vi.stubEnv(retryEnv, JSON.stringify(retrySettings));
    vi.useFakeTimers();
    const fixture = await retryFixture(Number.POSITIVE_INFINITY);
    const prompt = fixture.session.prompt("Record the mutation once.");
    await vi.runAllTimersAsync();
    await prompt;

    expect(fixture.mutate).toHaveBeenCalledTimes(1);
    expect(fixture.stream).toHaveBeenCalledTimes(11);
    expect(fixture.session.messages.filter((message) => message.role === "user")).toHaveLength(1);
    expect(fixture.session.messages.at(-1)).toMatchObject({ stopReason: "error" });
    expect(fixture.events).toContainEqual(
      expect.objectContaining({
        type: "auto_retry_end",
        success: false,
        attempt: 9,
      }),
    );
    expect(
      fixture.events
        .filter((event) => event.type === "auto_retry_start")
        .map((event) => event.delayMs),
    ).toEqual([1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000, 30_000, 30_000]);
  });

  it("resets retries after success and accepts a genuine second user prompt once", async () => {
    vi.stubEnv(retryEnv, JSON.stringify(retrySettings));
    vi.useFakeTimers();
    const fixture = await retryFixture(5);
    const firstPrompt = fixture.session.prompt("Record the mutation once.");
    await vi.runAllTimersAsync();
    await firstPrompt;
    fixture.resetProviderFailures();

    const secondPrompt = fixture.session.prompt("Confirm the existing mutation is complete.");
    await vi.runAllTimersAsync();
    await secondPrompt;

    expect(fixture.mutate).toHaveBeenCalledTimes(1);
    expect(fixture.stream).toHaveBeenCalledTimes(13);
    expect(fixture.session.messages.filter((message) => message.role === "user")).toHaveLength(2);
    expect(fixture.session.messages.at(-1)).toMatchObject({ stopReason: "stop" });
    expect(
      fixture.events
        .filter((event) => event.type === "auto_retry_start")
        .map((event) => event.attempt),
    ).toEqual([1, 2, 3, 4, 5, 1, 2, 3, 4, 5]);
  });

  it("aborts during backoff without continuing the model or repeating the mutation", async () => {
    vi.stubEnv(retryEnv, JSON.stringify(retrySettings));
    vi.useFakeTimers();
    const fixture = await retryFixture(Number.POSITIVE_INFINITY);
    const retryStarted = new Promise<void>((resolve) => {
      fixture.session.subscribe((event) => {
        if (event.type === "auto_retry_start") resolve();
      });
    });
    const prompt = fixture.session.prompt("Record the mutation once.");
    await retryStarted;
    await fixture.session.abort();
    await prompt;
    await vi.runAllTimersAsync();
    expect(fixture.mutate).toHaveBeenCalledTimes(1);
    expect(fixture.stream).toHaveBeenCalledTimes(2);
    expect(fixture.session.isRetrying).toBe(false);
    expect(fixture.events).toContainEqual(
      expect.objectContaining({
        type: "auto_retry_end",
        success: false,
        finalError: "Retry cancelled",
      }),
    );
  });
});
