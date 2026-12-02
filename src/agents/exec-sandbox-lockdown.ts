import { readFileSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";

export const EXEC_FORCE_SANDBOX_ENV = "OPENCLAW_EXEC_FORCE_SANDBOX";
export const EXEC_FORCE_SANDBOX_TIMEOUT_CAP_SEC = 120;
export const EXEC_GATE_DRAIN_DEADLINE_MS = 370_000;
// Before the supervisor kills a timed-out command, give it a moment to write
// the output of a tool call that finished during the drain.
const EXEC_GATE_DRAINED_OUTPUT_GRACE_MS = 2_000;
// The gate answers cleanup-complete with 409 while any request on the lease is
// still counted, including a host control read it has not classified yet.
const EXEC_GATE_CLEANUP_RETRY_MS = 5_000;
export const EXEC_GATE_CONTROL_URL_ENV = "OPENCLAW_EXEC_MULTIVERSE_GATE_CONTROL_URL";
export const EXEC_GATE_CONTROL_KEY_FILE_ENV = "OPENCLAW_EXEC_MULTIVERSE_GATE_CONTROL_KEY_FILE";
export const EXEC_SANDBOX_CLEANUP_URL_ENV = "OPENCLAW_EXEC_SANDBOX_CLEANUP_URL";
export const EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV = "OPENCLAW_EXEC_SANDBOX_CLEANUP_KEY_FILE";
export const EXEC_RUN_ID_ENV = "OPENCLAW_EXEC_MULTIVERSE_RUN_ID";
export const EXEC_SAMPLE_ID_ENV = "OPENCLAW_EXEC_MULTIVERSE_SAMPLE_ID";
export const LEASE_ID_ENV = "MULTIVERSE_OPENCLAW_LEASE_ID";
export const LEASE_TOKEN_ENV = "MULTIVERSE_OPENCLAW_LEASE_TOKEN";

const CONTROL_SECRET_HEADER = "X-MultiVerse-Gate-Control-Secret";
const CLEANUP_SECRET_HEADER = "X-MultiVerse-Sandbox-Cleanup-Secret";
const SAFE_TOOL_CALL_ID = /^[A-Za-z0-9._:|-]{1,256}$/u;
const SAFE_CONTEXT_ID = /^[A-Za-z0-9._:/|-]{1,256}$/u;
const SAFE_LEASE_ID = /^[0-9a-f]{32}$/u;
const SAFE_LEASE_TOKEN = /^[0-9a-f]{64}$/u;
const SAFE_GATE_REJECTION_CODES = new Set([
  "cleanup_in_flight",
  "cleanup_mismatch",
  "evidence_capacity_exhausted",
  "evidence_not_admissible",
  "gate_not_idle",
  "invalid_close_state",
  "lease_identity_mismatch",
  "native_call_id_reused",
  "seal_not_idle",
]);
const SAFE_GATE_STATES = new Set(["idle", "open", "cleanup_pending", "sealed"]);
const SAFE_GATE_EVIDENCE_STATES = new Set([
  "complete",
  "attempt_incomplete",
  "evidence_overflow",
  "model_attempt_limit_exceeded",
]);
const CONTROL_TIMEOUT_MS = 10_000;
const FORCED_SANDBOX_CLEANUP_FAILURE_CODE = "forced_sandbox_cleanup_unproven";

export type ForcedSandboxLease = {
  env: Record<string, string>;
  drainBeforeKill: () => Promise<void>;
  closeAndCleanup: () => Promise<void>;
};

let leaseQueueTail: Promise<void> = Promise.resolve();
let expectedGateInstanceId: string | undefined;
let forcedSandboxBoundaryFailureCode: string | undefined;

export function getForcedSandboxBoundaryFailureCode(): string | undefined {
  return forcedSandboxBoundaryFailureCode;
}

/**
 * MultiVerse runs the OpenClaw gateway beside a separate, credential-free SSH
 * sandbox. When this opt-in gate is enabled, exec routing must never be
 * influenced by model arguments, chat directives, or stale session state.
 */
export function isExecSandboxForced(): boolean {
  return process.env[EXEC_FORCE_SANDBOX_ENV] === "1";
}

/** Forced-sandbox evals are unattended, so every command has a hard cap. */
export function capExecTimeoutForForcedSandbox(params: {
  timeoutSec: number | null;
  forceSandbox: boolean;
}): number | null {
  if (!params.forceSandbox) {
    return params.timeoutSec;
  }
  if (
    typeof params.timeoutSec !== "number" ||
    !Number.isFinite(params.timeoutSec) ||
    params.timeoutSec <= 0
  ) {
    return EXEC_FORCE_SANDBOX_TIMEOUT_CAP_SEC;
  }
  return Math.min(params.timeoutSec, EXEC_FORCE_SANDBOX_TIMEOUT_CAP_SEC);
}

function requiredSafeEnvironment(name: string, pattern: RegExp): string {
  const value = process.env[name];
  if (!value || !pattern.test(value)) {
    throw new Error(`forced-sandbox environment ${name} is missing or invalid`);
  }
  return value;
}

function readControlSecret(fileEnvironmentName: string): string {
  const file = process.env[fileEnvironmentName];
  if (!file) {
    throw new Error(`forced-sandbox environment ${fileEnvironmentName} is missing`);
  }
  const key = readFileSync(file);
  if (key.length !== 32) {
    throw new Error(`forced-sandbox key ${fileEnvironmentName} must contain exactly 32 bytes`);
  }
  return key.toString("hex");
}

function controlBaseUrl(environmentName: string): URL {
  const raw = process.env[environmentName];
  if (!raw) {
    throw new Error(`forced-sandbox environment ${environmentName} is missing`);
  }
  const url = new URL(raw);
  if (
    url.protocol !== "http:" ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== "/_control"
  ) {
    throw new Error(`forced-sandbox environment ${environmentName} is not a safe control URL`);
  }
  return url;
}

async function postJson(params: {
  url: URL;
  path: string;
  headerName: string;
  secret: string;
  body: Record<string, string>;
}): Promise<{ status: number; body: Record<string, unknown> }> {
  const url = new URL(params.url.toString());
  url.pathname = `${params.url.pathname}${params.path}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), CONTROL_TIMEOUT_MS);
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        [params.headerName]: params.secret,
      },
      body: JSON.stringify(params.body),
      redirect: "error",
      signal: controller.signal,
    });
    const text = await response.text();
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch {
      throw new Error(`forced-sandbox control ${params.path} returned non-JSON`);
    }
    if (!body || typeof body !== "object" || Array.isArray(body)) {
      throw new Error(`forced-sandbox control ${params.path} returned an invalid object`);
    }
    return { status: response.status, body: body as Record<string, unknown> };
  } finally {
    clearTimeout(timer);
  }
}

async function postGateControl(params: {
  baseUrl: URL;
  secret: string;
  path: string;
  body: Record<string, string>;
  expectedState: string;
}): Promise<Record<string, unknown>> {
  const result = await postJson({
    url: params.baseUrl,
    path: params.path,
    headerName: CONTROL_SECRET_HEADER,
    secret: params.secret,
    body: params.body,
  });
  if (result.status !== 200 || result.body.state !== params.expectedState) {
    const reasonCode =
      typeof result.body.reason_code === "string" &&
      SAFE_GATE_REJECTION_CODES.has(result.body.reason_code)
        ? result.body.reason_code
        : "invalid";
    const state =
      typeof result.body.state === "string" && SAFE_GATE_STATES.has(result.body.state)
        ? result.body.state
        : "invalid";
    const gateInstanceId =
      typeof result.body.gate_instance_id === "string" &&
      SAFE_LEASE_ID.test(result.body.gate_instance_id)
        ? result.body.gate_instance_id
        : "invalid";
    const evidenceStatus =
      typeof result.body.projection_evidence_status === "string" &&
      SAFE_GATE_EVIDENCE_STATES.has(result.body.projection_evidence_status)
        ? result.body.projection_evidence_status
        : "invalid";
    throw new Error(
      `forced-sandbox gate ${params.path} failed with status ${result.status}` +
        ` reason ${reasonCode} state ${state} gate ${gateInstanceId}` +
        ` evidence ${evidenceStatus}`,
    );
  }
  return result.body;
}

async function waitForGateDrain(params: {
  baseUrl: URL;
  secret: string;
  leaseId: string;
  gateInstanceId: string;
}): Promise<void> {
  // MultiVerse admits requests with a 5s body-read timeout, a 360s upstream
  // timeout (the shared tool-call timeout), and a 5s terminal grace period.
  // Once a request is admitted, the gateway must allow that same bounded window
  // to drain instead of turning a healthy slow call into a security-hardening
  // regression at 10 seconds.
  const deadline = Date.now() + EXEC_GATE_DRAIN_DEADLINE_MS;
  while (true) {
    const result = await postJson({
      url: params.baseUrl,
      path: "/lease/drain-status",
      headerName: CONTROL_SECRET_HEADER,
      secret: params.secret,
      body: { lease_id: params.leaseId },
    });
    if (
      result.status === 200 &&
      result.body.state === "cleanup_pending" &&
      result.body.drained === true &&
      result.body.gate_instance_id === params.gateInstanceId
    ) {
      return;
    }
    if (result.status !== 200 || Date.now() >= deadline) {
      throw new Error(
        `forced-sandbox gate drain failed with status ${result.status} state ${String(result.body.state)}`,
      );
    }
    await sleep(50);
  }
}

async function completeGateCleanup(params: {
  baseUrl: URL;
  secret: string;
  leaseId: string;
  gateInstanceId: string;
}): Promise<void> {
  const deadline = Date.now() + EXEC_GATE_CLEANUP_RETRY_MS;
  let result = await postCleanupComplete(params);
  while (
    result.status === 409 &&
    result.body.state === "cleanup_pending" &&
    Date.now() < deadline
  ) {
    await sleep(50);
    result = await postCleanupComplete(params);
  }
  if (
    result.status !== 200 ||
    result.body.state !== "idle" ||
    result.body.gate_instance_id !== params.gateInstanceId
  ) {
    throw new Error(
      `forced-sandbox gate cleanup failed with status ${result.status} state ${String(result.body.state)}`,
    );
  }
}

function postCleanupComplete(params: { baseUrl: URL; secret: string; leaseId: string }) {
  return postJson({
    url: params.baseUrl,
    path: "/lease/cleanup-complete",
    headerName: CONTROL_SECRET_HEADER,
    secret: params.secret,
    body: { lease_id: params.leaseId },
  });
}

async function acquireLeaseMutex(): Promise<() => void> {
  const previous = leaseQueueTail;
  let release!: () => void;
  leaseQueueTail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await previous;
  return release;
}

/**
 * Open one exact native-call lease and return only its short-lived sandbox
 * credentials. The caller must invoke closeAndCleanup in a finally block.
 */
export async function acquireForcedSandboxLease(params: {
  toolCallId: string;
  sessionId: string | undefined;
  signal?: AbortSignal;
}): Promise<ForcedSandboxLease> {
  if (!SAFE_TOOL_CALL_ID.test(params.toolCallId)) {
    throw new Error("forced-sandbox tool call id is not safe for request correlation");
  }
  if (!params.sessionId || !SAFE_CONTEXT_ID.test(params.sessionId)) {
    throw new Error("forced-sandbox session id is missing or invalid");
  }
  const runId = requiredSafeEnvironment(EXEC_RUN_ID_ENV, SAFE_CONTEXT_ID);
  const sampleId = requiredSafeEnvironment(EXEC_SAMPLE_ID_ENV, SAFE_CONTEXT_ID);
  const gateBaseUrl = controlBaseUrl(EXEC_GATE_CONTROL_URL_ENV);
  const gateSecret = readControlSecret(EXEC_GATE_CONTROL_KEY_FILE_ENV);
  const cleanupBaseUrl = controlBaseUrl(EXEC_SANDBOX_CLEANUP_URL_ENV);
  const cleanupSecret = readControlSecret(EXEC_SANDBOX_CLEANUP_KEY_FILE_ENV);
  const releaseMutex = await acquireLeaseMutex();
  if (params.signal?.aborted) {
    releaseMutex();
    throw new Error("forced-sandbox exec was aborted before lease open");
  }
  let leaseId = "";
  try {
    const opened = await postGateControl({
      baseUrl: gateBaseUrl,
      secret: gateSecret,
      path: "/lease/open",
      body: {
        run_id: runId,
        sample_id: sampleId,
        session_id: params.sessionId,
        // The native call is the smallest exact turn-level authorization unit.
        turn_id: params.toolCallId,
        native_call_id: params.toolCallId,
      },
      expectedState: "open",
    });
    leaseId = typeof opened.lease_id === "string" ? opened.lease_id : "";
    const requestToken = typeof opened.request_token === "string" ? opened.request_token : "";
    const gateInstanceId =
      typeof opened.gate_instance_id === "string" ? opened.gate_instance_id : "";
    if (
      !SAFE_LEASE_ID.test(leaseId) ||
      !SAFE_LEASE_TOKEN.test(requestToken) ||
      !SAFE_LEASE_ID.test(gateInstanceId)
    ) {
      throw new Error("forced-sandbox gate returned invalid lease credentials");
    }
    if (expectedGateInstanceId && expectedGateInstanceId !== gateInstanceId) {
      throw new Error("forced-sandbox gate instance changed during the sample");
    }
    expectedGateInstanceId = gateInstanceId;

    let drainPromise: Promise<void> | undefined;
    let cleanupPromise: Promise<void> | undefined;
    const revokeAndDrain = (): Promise<void> => {
      drainPromise ??= (async () => {
        try {
          // Revoke first: descendants lose permission to start new requests,
          // while an already admitted request retains its bounded drain path.
          const closedState = await postGateControl({
            baseUrl: gateBaseUrl,
            secret: gateSecret,
            path: "/lease/close",
            body: { lease_id: leaseId },
            expectedState: "cleanup_pending",
          });
          if (closedState.lease_id !== leaseId || closedState.gate_instance_id !== gateInstanceId) {
            throw new Error("forced-sandbox close returned the wrong lease identity");
          }
        } catch (closeError) {
          try {
            // A lost close response is ambiguous. An idempotent trusted
            // revocation proves admission is closed before cleanup.
            const revokedState = await postGateControl({
              baseUrl: gateBaseUrl,
              secret: gateSecret,
              path: "/lease/revoke-active",
              body: {},
              expectedState: "cleanup_pending",
            });
            if (
              revokedState.lease_id !== leaseId ||
              revokedState.gate_instance_id !== gateInstanceId
            ) {
              throw new Error("forced-sandbox revocation returned the wrong lease identity", {
                cause: closeError,
              });
            }
          } catch (fallbackError) {
            throw new AggregateError(
              [closeError, fallbackError],
              "forced-sandbox lease revocation failed",
            );
          }
        }
        await waitForGateDrain({
          baseUrl: gateBaseUrl,
          secret: gateSecret,
          leaseId,
          gateInstanceId,
        });
      })();
      return drainPromise;
    };

    return {
      env: {
        [LEASE_ID_ENV]: leaseId,
        [LEASE_TOKEN_ENV]: requestToken,
      },
      drainBeforeKill: async () => {
        await revokeAndDrain();
        await sleep(EXEC_GATE_DRAINED_OUTPUT_GRACE_MS);
      },
      closeAndCleanup: async () => {
        cleanupPromise ??= (async () => {
          let drainError: unknown;
          try {
            await revokeAndDrain();
          } catch (error) {
            drainError = error;
          }

          let sweepError: unknown;
          try {
            // Sweep even when the control plane is unavailable. This removes
            // the only process that could still possess the old token.
            const cleanup = await postJson({
              url: cleanupBaseUrl,
              path: "/processes/sweep",
              headerName: CLEANUP_SECRET_HEADER,
              secret: cleanupSecret,
              body: { lease_id: leaseId },
            });
            if (
              cleanup.status !== 200 ||
              cleanup.body.status !== "clean" ||
              cleanup.body.remaining_user_processes !== 0
            ) {
              throw new Error(
                `forced-sandbox process cleanup failed with status ${cleanup.status}`,
              );
            }
          } catch (error) {
            sweepError = error;
          }

          let finalizeError: unknown;
          try {
            await completeGateCleanup({
              baseUrl: gateBaseUrl,
              secret: gateSecret,
              leaseId,
              gateInstanceId,
            });
          } catch (error) {
            finalizeError = error;
          }
          if (drainError || sweepError || finalizeError) {
            throw new AggregateError(
              [drainError, sweepError, finalizeError].filter((error) => error !== undefined),
              "forced-sandbox close and cleanup did not complete",
            );
          }
        })()
          .catch((error) => {
            forcedSandboxBoundaryFailureCode ??= FORCED_SANDBOX_CLEANUP_FAILURE_CODE;
            throw error;
          })
          .finally(releaseMutex);
        return cleanupPromise;
      },
    };
  } catch (error) {
    // If lease/open succeeded but response validation failed, best-effort
    // revocation leaves the gate fail closed. Never claim cleanup complete.
    if (SAFE_LEASE_ID.test(leaseId)) {
      try {
        await postGateControl({
          baseUrl: gateBaseUrl,
          secret: gateSecret,
          path: "/lease/close",
          body: { lease_id: leaseId },
          expectedState: "cleanup_pending",
        });
      } catch {
        // Preserve the original setup failure.
      }
    }
    releaseMutex();
    throw error;
  }
}

export function resetForcedSandboxLeaseQueueForTest(): void {
  leaseQueueTail = Promise.resolve();
  expectedGateInstanceId = undefined;
  forcedSandboxBoundaryFailureCode = undefined;
}
