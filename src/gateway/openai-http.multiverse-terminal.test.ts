import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  EXEC_GATE_CONTROL_KEY_FILE_ENV,
  EXEC_GATE_CONTROL_URL_ENV,
  EXEC_RUN_ID_ENV,
  EXEC_SAMPLE_ID_ENV,
  EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV,
  EXEC_SANDBOX_CLEANUP_URL_ENV,
  acquireForcedSandboxLease,
  resetForcedSandboxLeaseQueueForTest,
} from "../agents/exec-sandbox-lockdown.js";
import { resolveNonErrorAgentResponseText, resolveMultiVerseTerminal } from "./openai-http.js";

const SESSION_ID = "12345678-1234-4123-8123-123456789abc";

describe("MultiVerse OpenClaw terminal envelope", () => {
  beforeEach(resetForcedSandboxLeaseQueueForTest);
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    resetForcedSandboxLeaseQueueForTest();
  });

  it("keeps a recovered successful turn scoreable when it also has a UI warning", () => {
    const result = {
      payloads: [{ text: "Done." }, { text: "Write failed.", isError: true }],
      meta: {
        agentMeta: { sessionId: SESSION_ID },
        terminal: { kind: "success", stopReason: "end_turn" },
      },
    };

    expect(resolveMultiVerseTerminal(result, SESSION_ID)).toEqual({
      version: 1,
      outcome: "success",
      code: "completed",
      session_id: SESSION_ID,
      stop_reason: "end_turn",
    });
  });

  it("still rejects an explicit hard terminal failure", () => {
    const result = {
      payloads: [{ text: "internal warning", isError: true }],
      meta: {
        agentMeta: { sessionId: SESSION_ID },
        terminal: { kind: "harness_failure", code: "retry_limit" },
      },
    };

    expect(resolveMultiVerseTerminal(result, SESSION_ID)).toMatchObject({
      outcome: "protocol_failure",
      code: "retry_limit",
    });
  });

  it("preserves structured non-success terminals when the request is aborted", () => {
    const meta = (terminal: object) => ({
      agentMeta: { sessionId: SESSION_ID },
      aborted: true,
      terminal,
    });

    expect(
      resolveMultiVerseTerminal(
        {
          meta: meta({
            kind: "provider_failure",
            reason: "timeout",
            provider: "openrouter",
            model: "deepseek/deepseek-v4-flash",
            status: 408,
          }),
        },
        SESSION_ID,
      ),
    ).toMatchObject({
      outcome: "provider_failure",
      code: "timeout",
      disposition: "transient_infra",
      http_status: 408,
    });
    expect(
      resolveMultiVerseTerminal(
        { meta: meta({ kind: "model_termination", reason: "content_filter" }) },
        SESSION_ID,
      ),
    ).toMatchObject({ outcome: "model_termination", code: "content_filter" });
    expect(
      resolveMultiVerseTerminal(
        { meta: meta({ kind: "model_termination", reason: "malformed_function_call" }) },
        SESSION_ID,
      ),
    ).toMatchObject({ outcome: "model_termination", code: "malformed_function_call" });
    expect(
      resolveMultiVerseTerminal(
        { meta: meta({ kind: "harness_failure", code: "retry_limit" }) },
        SESSION_ID,
      ),
    ).toMatchObject({ outcome: "protocol_failure", code: "retry_limit" });
    expect(
      resolveMultiVerseTerminal(
        { meta: meta({ kind: "unresolved", code: "future_terminal" }) },
        SESSION_ID,
      ),
    ).toMatchObject({ outcome: "unresolved", code: "future_terminal" });
  });

  it("keeps an abort without a valid terminal fail-closed", () => {
    const base = {
      agentMeta: { sessionId: SESSION_ID },
      aborted: true,
    };

    for (const terminal of [undefined, { kind: "future_terminal" }]) {
      expect(
        resolveMultiVerseTerminal({ meta: { ...base, terminal } }, SESSION_ID),
      ).toMatchObject({
        outcome: "unresolved",
        code: "request_aborted_unclassified",
      });
    }
  });

  it("never accepts a late internal abort as a successful turn", () => {
    const result = {
      payloads: [{ text: "partial answer" }],
      meta: {
        agentMeta: { sessionId: SESSION_ID },
        aborted: true,
        terminal: { kind: "success", stopReason: "end_turn" },
      },
    };

    expect(resolveMultiVerseTerminal(result, SESSION_ID)).toEqual({
      version: 1,
      outcome: "unresolved",
      code: "request_aborted_unclassified",
      session_id: SESSION_ID,
      stop_reason: null,
    });
  });

  it("makes an unproven forced-sandbox cleanup failure terminal", async () => {
    const directory = mkdtempSync(join(tmpdir(), "openclaw-sandbox-lockdown-"));
    try {
      const gateKey = join(directory, "gate.key");
      const cleanupKey = join(directory, "cleanup.key");
      writeFileSync(gateKey, Buffer.alloc(32, 1));
      writeFileSync(cleanupKey, Buffer.alloc(32, 2));
      vi.stubEnv(EXEC_RUN_ID_ENV, "run-1");
      vi.stubEnv(EXEC_SAMPLE_ID_ENV, "sample-1");
      vi.stubEnv(EXEC_GATE_CONTROL_URL_ENV, "http://127.0.0.1:8000/_control");
      vi.stubEnv(EXEC_GATE_CONTROL_KEY_FILE_ENV, gateKey);
      vi.stubEnv(EXEC_SANDBOX_CLEANUP_URL_ENV, "http://127.0.0.1:8001/_control");
      vi.stubEnv(EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV, cleanupKey);
      const fetchMock = vi
        .fn()
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({
              state: "open",
              lease_id: "1".repeat(32),
              request_token: "2".repeat(64),
              gate_instance_id: "3".repeat(32),
            }),
            { status: 200 },
          ),
        )
        .mockRejectedValue(new Error("control plane unavailable"));
      vi.stubGlobal("fetch", fetchMock);

      const lease = await acquireForcedSandboxLease({
        toolCallId: "call-1",
        sessionId: "session-1",
      });
      await expect(lease.closeAndCleanup()).rejects.toThrow(
        "forced-sandbox close and cleanup did not complete",
      );

      expect(fetchMock).toHaveBeenCalledTimes(5);
      expect(
        resolveMultiVerseTerminal(
          {
            payloads: [{ text: "The task is complete." }],
            meta: {
              agentMeta: { sessionId: SESSION_ID },
              terminal: { kind: "success", stopReason: "end_turn" },
            },
          },
          SESSION_ID,
        ),
      ).toEqual({
        version: 1,
        outcome: "success",
        code: "completed",
        session_id: SESSION_ID,
        stop_reason: "end_turn",
        boundary_failure_code: "forced_sandbox_cleanup_unproven",
      });
    } finally {
      rmSync(directory, { recursive: true, force: true });
    }
  });

  it("returns only the terminal assistant text after intermediate tool-use narration", () => {
    const intermediate = "Document updated. Now I need to contact billing.";
    const terminal = "I updated the document and contacted billing.";
    const result = {
      payloads: [{ text: intermediate }, { text: terminal }],
      meta: {
        agentMeta: { sessionId: SESSION_ID },
        finalAssistantVisibleText: terminal,
        terminal: { kind: "success", stopReason: "end_turn" },
      },
    };

    expect(resolveNonErrorAgentResponseText(result)).toBe(terminal);
    // Response projection must not consume or rewrite the persisted narration
    // that the native-trace reader reconciles independently.
    expect(result.payloads).toEqual([{ text: intermediate }, { text: terminal }]);
  });

  it("filters error payloads and returns empty text for an explicit empty terminal", () => {
    expect(
      resolveNonErrorAgentResponseText({
        payloads: [{ text: "Done." }, { text: "Write failed.", isError: true }],
      }),
    ).toBe("Done.");

    expect(
      resolveNonErrorAgentResponseText({
        payloads: [{ text: "Intermediate narration." }],
        meta: { finalAssistantVisibleText: undefined },
      }),
    ).toBe("");
  });
});
