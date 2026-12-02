// HTTP routes for the multiverse-patch token-budget watchdog. Mirrors the
// OpenCode session-info/abort pattern: the harness polls GET /budget/usage
// and POSTs /budget/abort to cancel any in-flight chat completion when
// cumulative tokens exceed the per-sample budget.
//
// These routes are intentionally simple — no auth, no scopes. The OpenClaw
// gateway in this image binds to localhost via `--network host`; tightening
// can come later if we ever expose the gateway off-loopback.

import type { IncomingMessage, ServerResponse } from "node:http";
import {
  abortAllInFlight,
  getBudgetSnapshot,
} from "../agents/budget-state.js";
import { sendJson, sendMethodNotAllowed } from "./http-common.js";

export function isBudgetUsagePath(pathname: string): boolean {
  return pathname === "/budget/usage";
}

export function isBudgetAbortPath(pathname: string): boolean {
  return pathname === "/budget/abort";
}

export function handleBudgetUsageRequest(
  req: IncomingMessage,
  res: ServerResponse,
): boolean {
  if (req.method !== "GET") {
    sendMethodNotAllowed(res, "GET");
    return true;
  }
  sendJson(res, 200, getBudgetSnapshot());
  return true;
}

export function handleBudgetAbortRequest(
  req: IncomingMessage,
  res: ServerResponse,
): boolean {
  if (req.method !== "POST") {
    sendMethodNotAllowed(res, "POST");
    return true;
  }
  const aborted = abortAllInFlight("token-budget");
  sendJson(res, 200, { aborted });
  return true;
}
