import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  acquireForcedSandboxLease,
  EXEC_GATE_CONTROL_KEY_FILE_ENV,
  EXEC_GATE_CONTROL_URL_ENV,
  EXEC_RUN_ID_ENV,
  EXEC_SAMPLE_ID_ENV,
  EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV,
  EXEC_SANDBOX_CLEANUP_URL_ENV,
  resetForcedSandboxLeaseQueueForTest,
} from "./exec-sandbox-lockdown.js";

const LEASE_ID = "1".repeat(32);
const GATE_INSTANCE_ID = "2".repeat(32);
const REQUEST_TOKEN = "3".repeat(64);

describe("forced sandbox lease cleanup", () => {
  let tempDir: string;

  beforeEach(() => {
    tempDir = mkdtempSync(join(tmpdir(), "openclaw-drain-"));
    const gateKey = join(tempDir, "gate-key");
    const cleanupKey = join(tempDir, "cleanup-key");
    writeFileSync(gateKey, Buffer.alloc(32, 1));
    writeFileSync(cleanupKey, Buffer.alloc(32, 2));
    process.env[EXEC_GATE_CONTROL_URL_ENV] = "http://127.0.0.1:10001/_control";
    process.env[EXEC_GATE_CONTROL_KEY_FILE_ENV] = gateKey;
    process.env[EXEC_SANDBOX_CLEANUP_URL_ENV] = "http://127.0.0.1:10002/_control";
    process.env[EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV] = cleanupKey;
    process.env[EXEC_RUN_ID_ENV] = "run-1";
    process.env[EXEC_SAMPLE_ID_ENV] = "sample-1";
    resetForcedSandboxLeaseQueueForTest();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    for (const name of [
      EXEC_GATE_CONTROL_URL_ENV,
      EXEC_GATE_CONTROL_KEY_FILE_ENV,
      EXEC_SANDBOX_CLEANUP_URL_ENV,
      EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV,
      EXEC_RUN_ID_ENV,
      EXEC_SAMPLE_ID_ENV,
    ]) {
      delete process.env[name];
    }
    rmSync(tempDir, { recursive: true, force: true });
  });

  it("drains an admitted request before sweeping its process", async () => {
    const paths: string[] = [];
    let drainChecks = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: URL | RequestInfo) => {
        const path = new URL(String(input)).pathname;
        paths.push(path);
        let status = 200;
        let body: Record<string, unknown>;
        if (path.endsWith("/lease/open")) {
          body = {
            state: "open",
            lease_id: LEASE_ID,
            request_token: REQUEST_TOKEN,
            gate_instance_id: GATE_INSTANCE_ID,
          };
        } else if (path.endsWith("/lease/close")) {
          body = {
            state: "cleanup_pending",
            lease_id: LEASE_ID,
            gate_instance_id: GATE_INSTANCE_ID,
          };
        } else if (path.endsWith("/lease/drain-status")) {
          drainChecks += 1;
          body = {
            state: "cleanup_pending",
            lease_id: LEASE_ID,
            gate_instance_id: GATE_INSTANCE_ID,
            drained: drainChecks > 1,
          };
        } else if (path.endsWith("/processes/sweep")) {
          body = { status: "clean", remaining_user_processes: 0 };
        } else if (path.endsWith("/lease/cleanup-complete")) {
          body = { state: "idle", gate_instance_id: GATE_INSTANCE_ID };
        } else {
          status = 404;
          body = {};
        }
        return new Response(JSON.stringify(body), { status });
      }),
    );

    const lease = await acquireForcedSandboxLease({
      toolCallId: "call-1",
      sessionId: "session-1",
    });
    await lease.drainBeforeKill();
    expect(paths).toEqual([
      "/_control/lease/open",
      "/_control/lease/close",
      "/_control/lease/drain-status",
      "/_control/lease/drain-status",
    ]);

    await lease.closeAndCleanup();
    expect(paths.slice(-2)).toEqual([
      "/_control/processes/sweep",
      "/_control/lease/cleanup-complete",
    ]);
  });

  it("retries cleanup while the gate still counts a request", async () => {
    let cleanupCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: URL | RequestInfo) => {
        const path = new URL(String(input)).pathname;
        let status = 200;
        let body: Record<string, unknown>;
        if (path.endsWith("/lease/open")) {
          body = {
            state: "open",
            lease_id: LEASE_ID,
            request_token: REQUEST_TOKEN,
            gate_instance_id: GATE_INSTANCE_ID,
          };
        } else if (path.endsWith("/lease/close")) {
          body = {
            state: "cleanup_pending",
            lease_id: LEASE_ID,
            gate_instance_id: GATE_INSTANCE_ID,
          };
        } else if (path.endsWith("/lease/drain-status")) {
          body = {
            state: "cleanup_pending",
            lease_id: LEASE_ID,
            gate_instance_id: GATE_INSTANCE_ID,
            drained: true,
          };
        } else if (path.endsWith("/processes/sweep")) {
          body = { status: "clean", remaining_user_processes: 0 };
        } else if (path.endsWith("/lease/cleanup-complete")) {
          cleanupCalls += 1;
          if (cleanupCalls === 1) {
            status = 409;
            body = { state: "cleanup_pending", gate_instance_id: GATE_INSTANCE_ID };
          } else {
            body = { state: "idle", gate_instance_id: GATE_INSTANCE_ID };
          }
        } else {
          status = 404;
          body = {};
        }
        return new Response(JSON.stringify(body), { status });
      }),
    );

    const lease = await acquireForcedSandboxLease({
      toolCallId: "call-1",
      sessionId: "session-1",
    });
    await lease.closeAndCleanup();
    expect(cleanupCalls).toBe(2);
  });
});
