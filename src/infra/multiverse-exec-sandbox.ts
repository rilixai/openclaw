import { readFileSync, statSync } from "node:fs";
import path from "node:path";

export const RESTRICTED_LOCAL_EXEC_ENV = "OPENCLAW_MULTIVERSE_RESTRICTED_EXEC";
export const RESTRICTED_LOCAL_PATH_ENV = "OPENCLAW_MULTIVERSE_RESTRICTED_PATH";
export const RESTRICTED_LOCAL_HOME_ENV = "OPENCLAW_MULTIVERSE_EXEC_HOME";
export const RESTRICTED_LOCAL_TMPDIR_ENV = "OPENCLAW_MULTIVERSE_EXEC_TMPDIR";

const BLOCKED_INTERPRETER_RE =
  /^(?:python(?:\d+(?:\.\d+)*)?|pypy\d*|node|nodejs|npm|npx|pnpm|yarn|bun|bunx|deno|uv|uvx|pip(?:\d+(?:\.\d+)*)?|perl\d*|ruby\d*|irb|php\d*|lua(?:jit)?\d*|gcc|g\+\+|cc|c\+\+|clang(?:\+\+)?|rustc|cargo|go|java|javac|gdb|strace|ltrace|tclsh|wish|rscript)$/iu;

const ALLOWED_POSIX_EXECUTABLES = new Set([
  "awk",
  "base64",
  "basename",
  "bash",
  "bc",
  "cat",
  "comm",
  "cp",
  "curl",
  "cut",
  "dash",
  "date",
  "dd",
  "diff",
  "dirname",
  "echo",
  "egrep",
  "env",
  "expr",
  "false",
  "fgrep",
  "file",
  "find",
  "fmt",
  "fold",
  "gawk",
  "grep",
  "gunzip",
  "gzip",
  "head",
  "id",
  "join",
  "jq",
  "ln",
  "ls",
  "md5sum",
  "mkdir",
  "mktemp",
  "mv",
  "nc",
  "nl",
  "od",
  "paste",
  "printf",
  "pwd",
  "readlink",
  "realpath",
  "rev",
  "rm",
  "sed",
  "seq",
  "sh",
  "sha256sum",
  "sleep",
  "sort",
  "split",
  "stat",
  "strings",
  "tail",
  "tar",
  "tee",
  "test",
  "timeout",
  "touch",
  "tr",
  "true",
  "uname",
  "uniq",
  "wc",
  "xargs",
  "yes",
  "zcat",
  "[",
]);

const SHELL_KEYWORDS = new Set([
  "if",
  "then",
  "elif",
  "else",
  "fi",
  "for",
  "select",
  "in",
  "do",
  "done",
  "while",
  "until",
  "case",
  "esac",
  "time",
  "!",
  "{",
  "}",
]);

const WRAPPER_PREFIXES = new Set(["command", "builtin", "exec", "nohup", "nice", "sudo"]);

const FORBIDDEN_REQUESTED_ENV_KEYS = new Set([
  "PATH",
  "HOME",
  "TMPDIR",
  "USER",
  "LOGNAME",
  "BASH_ENV",
  "ENV",
  "IFS",
  "SHELLOPTS",
  "BASHOPTS",
  "PS4",
  "CDPATH",
]);

const FORBIDDEN_REQUESTED_ENV_PREFIXES = [
  "LD_",
  "PYTHON",
  "NODE",
  "NPM_",
  "OPENCLAW_",
  "MULTIVERSE_",
  "BEAKER_",
  "OPENAI_",
  "ANTHROPIC_",
  "GEMINI_",
  "GOOGLE_",
  "OPENROUTER_",
  "AWS_",
  "GITHUB_",
  "MODAL_",
];

const SANDBOX_BLOCK_MESSAGE =
  "Command blocked by MultiVerse sandbox: interpreter execution (python/node/etc.), " +
  "non-allowlisted host binaries, and PATH overrides are disabled; use POSIX shell utilities " +
  "(curl, jq, awk, sed, grep).";

export function isRestrictedLocalExecEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return env[RESTRICTED_LOCAL_EXEC_ENV]?.trim() === "1";
}

function normalizeExecutableBase(token: string): string {
  const unquoted = token.replace(/^['"]|['"]$/gu, "");
  const base = unquoted.split(/[\\/]/u).at(-1) ?? "";
  return base.toLowerCase().replace(/\.exe$/u, "");
}

function isPathLike(token: string): boolean {
  return token.includes("/") || token.includes("\\");
}

type PendingHeredoc = {
  delimiter: string;
  stripTabs: boolean;
  quoted: boolean;
  originLine: string;
  lines: string[];
};

function parseHeredocOperator(
  line: string,
  startIdx: number,
): { delimiter: string; stripTabs: boolean; quoted: boolean; endIdx: number } | null {
  let p = startIdx + 2;
  let stripTabs = false;
  if (line[p] === "-") {
    stripTabs = true;
    p += 1;
  }
  while (p < line.length && (line[p] === " " || line[p] === "\t")) {
    p += 1;
  }
  let delimiter = "";
  let quoted = false;
  let delimSingle = false;
  let delimDouble = false;
  let delimEsc = false;
  while (p < line.length) {
    const c = line[p]!;
    if (delimEsc) {
      delimiter += c;
      delimEsc = false;
      p += 1;
      continue;
    }
    if (delimSingle) {
      if (c === "'") {
        delimSingle = false;
      } else {
        delimiter += c;
      }
      p += 1;
      continue;
    }
    if (delimDouble) {
      if (c === "\\") {
        delimEsc = true;
        quoted = true;
      } else if (c === '"') {
        delimDouble = false;
      } else {
        delimiter += c;
      }
      p += 1;
      continue;
    }
    if (c === "'") {
      delimSingle = true;
      quoted = true;
      p += 1;
      continue;
    }
    if (c === '"') {
      delimDouble = true;
      quoted = true;
      p += 1;
      continue;
    }
    if (c === "\\") {
      delimEsc = true;
      quoted = true;
      p += 1;
      continue;
    }
    if (/[\s;&|()<>#\r]/u.test(c)) {
      break;
    }
    delimiter += c;
    p += 1;
  }
  if (!delimiter) {
    return null;
  }
  return { delimiter, stripTabs, quoted, endIdx: p };
}

function lineInvokesShellInterpreter(line: string): boolean {
  for (const segment of splitShellSegments(line)) {
    const tokens = tokenizeSegment(segment);
    let idx = 0;
    while (idx < tokens.length) {
      const tok = tokens[idx]!;
      const lower = tok.toLowerCase();
      if (lower === "for" || lower === "select") {
        idx += 2;
        if (tokens[idx]?.toLowerCase() === "in") {
          break;
        }
        if (tokens[idx]?.toLowerCase() === "do") {
          idx += 1;
          continue;
        }
        break;
      }
      if (lower === "case") {
        idx += 2;
        if (tokens[idx]?.toLowerCase() === "in") {
          idx += 1;
        }
        continue;
      }
      if (SHELL_KEYWORDS.has(lower) || /^[A-Za-z_][A-Za-z0-9_]*=/.test(tok)) {
        idx += 1;
        continue;
      }
      const base = normalizeExecutableBase(tok);
      if (base === "sh" || base === "bash" || base === "dash") {
        return true;
      }
      if (base === "env" || WRAPPER_PREFIXES.has(base)) {
        idx += 1;
        while (idx < tokens.length) {
          const arg = tokens[idx]!;
          if (arg === "--") {
            idx += 1;
            break;
          }
          if (base === "env" && (arg === "-u" || arg === "--unset" || arg === "-C" || arg === "--chdir" || arg === "-S")) {
            idx += 2;
            continue;
          }
          if (arg.startsWith("-") || /^[A-Za-z_][A-Za-z0-9_]*=/.test(arg)) {
            idx += 1;
            continue;
          }
          break;
        }
        continue;
      }
      if (base === "timeout") {
        idx += 1;
        while (idx < tokens.length && (tokens[idx]?.startsWith("-") ?? false)) {
          if (tokens[idx] === "-s" || tokens[idx] === "-k") {
            idx += 2;
          } else {
            idx += 1;
          }
        }
        idx += 1; // skip duration
        continue;
      }
      break;
    }
  }
  return false;
}

function stripHeredocs(command: string): {
  shellCode: string;
  unquotedBodies: string[];
  shellBodies: string[];
} {
  const lines = command.split("\n");
  const shellLines: string[] = [];
  const unquotedBodies: string[] = [];
  const shellBodies: string[] = [];
  const pending: PendingHeredoc[] = [];
  let active: PendingHeredoc | null = null;

  let inSingle = false;
  let inDouble = false;

  const finishActive = (doc: PendingHeredoc) => {
    const body = doc.lines.join("\n");
    if (lineInvokesShellInterpreter(doc.originLine)) {
      shellBodies.push(body);
    } else if (!doc.quoted) {
      unquotedBodies.push(body);
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (active !== null) {
      const candidate = active.stripTabs ? line.replace(/^\t+/u, "") : line;
      if (candidate === active.delimiter) {
        finishActive(active);
        active = pending.shift() ?? null;
      } else {
        active.lines.push(line);
      }
      continue;
    }

    shellLines.push(line);

    let escaped = false;
    let atWordStart = true;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i]!;
      if (escaped) {
        escaped = false;
        atWordStart = false;
        continue;
      }
      if (!inSingle && ch === "\\") {
        escaped = true;
        atWordStart = false;
        continue;
      }
      if (inSingle) {
        if (ch === "'") {
          inSingle = false;
        }
        continue;
      }
      if (inDouble) {
        if (ch === '"') {
          inDouble = false;
        }
        continue;
      }
      if (atWordStart && ch === "#") {
        break;
      }
      if (ch === "'") {
        inSingle = true;
        atWordStart = false;
        continue;
      }
      if (ch === '"') {
        inDouble = true;
        atWordStart = false;
        continue;
      }
      if (ch === "<" && line[i + 1] === "<" && line[i + 2] !== "<") {
        const parsed = parseHeredocOperator(line, i);
        if (parsed) {
          pending.push({
            delimiter: parsed.delimiter,
            stripTabs: parsed.stripTabs,
            quoted: parsed.quoted,
            originLine: line,
            lines: [],
          });
          i = parsed.endIdx - 1;
          atWordStart = false;
          continue;
        }
      }
      atWordStart = /[\s;|&(){}]/u.test(ch);
    }

    if (pending.length > 0) {
      active = pending.shift() ?? null;
    }
  }

  if (active !== null) {
    finishActive(active);
  }

  return {
    shellCode: shellLines.join("\n"),
    unquotedBodies,
    shellBodies,
  };
}

function splitShellSegments(command: string): string[] {
  const segments: string[] = [];
  let buf = "";
  let inSingle = false;
  let inDouble = false;
  let escaped = false;
  let atWordStart = true;

  const flush = () => {
    const trimmed = buf.trim();
    if (trimmed) {
      segments.push(trimmed);
    }
    buf = "";
    atWordStart = true;
  };

  for (let i = 0; i < command.length; i += 1) {
    const ch = command[i];
    if (escaped) {
      buf += ch;
      escaped = false;
      atWordStart = false;
      continue;
    }
    if (!inSingle && ch === "\\") {
      buf += ch;
      escaped = true;
      atWordStart = false;
      continue;
    }
    if (inSingle) {
      buf += ch;
      if (ch === "'") {
        inSingle = false;
      }
      continue;
    }
    if (inDouble) {
      buf += ch;
      if (ch === '"') {
        inDouble = false;
      }
      continue;
    }
    if (atWordStart && ch === "#") {
      while (i < command.length && command[i] !== "\n" && command[i] !== "\r") {
        i += 1;
      }
      flush();
      continue;
    }
    if (ch === "'") {
      inSingle = true;
      buf += ch;
      atWordStart = false;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
      buf += ch;
      atWordStart = false;
      continue;
    }
    if (ch === "$" && command[i + 1] === "(" && command[i + 2] === "(") {
      // Keep arithmetic expansions `$(( ... ))` intact in the current segment so expressions like
      // `$((10/2))` are not split into fake path-like commands (nested `$(...)` is still checked).
      let depth = 2;
      buf += "$((";
      i += 2;
      while (i + 1 < command.length && depth > 0) {
        i += 1;
        const c = command[i]!;
        buf += c;
        if (c === "(") {
          depth += 1;
        } else if (c === ")") {
          depth -= 1;
        }
      }
      atWordStart = false;
      continue;
    }
    if (ch === "\n" || ch === "\r" || ch === ";" || ch === "|" || ch === "&" || ch === "(" || ch === ")") {
      flush();
      continue;
    }
    buf += ch;
    atWordStart = /[\s{}]/u.test(ch);
  }
  flush();
  return segments;
}

function tokenizeSegment(segment: string): string[] {
  const tokens: string[] = [];
  let buf = "";
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  const flush = () => {
    if (buf.length > 0) {
      tokens.push(buf);
      buf = "";
    }
  };

  for (let i = 0; i < segment.length; i += 1) {
    const ch = segment[i];
    if (escaped) {
      buf += ch;
      escaped = false;
      continue;
    }
    if (!inSingle && ch === "\\") {
      escaped = true;
      continue;
    }
    if (inSingle) {
      if (ch === "'") {
        inSingle = false;
      } else {
        buf += ch;
      }
      continue;
    }
    if (inDouble) {
      if (ch === '"') {
        inDouble = false;
      } else {
        buf += ch;
      }
      continue;
    }
    if (ch === "'") {
      inSingle = true;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
      continue;
    }
    if (/\s/u.test(ch)) {
      flush();
      continue;
    }
    buf += ch;
  }
  flush();
  return tokens;
}

function extractCommandSubstitutions(
  command: string,
  options?: { ignoreQuotes?: boolean },
): string[] {
  const ignoreQuotes = options?.ignoreQuotes === true;
  const nested: string[] = [];
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  for (let i = 0; i < command.length; i += 1) {
    const ch = command[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (!inSingle && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!ignoreQuotes) {
      if (!inDouble && ch === "'") {
        inSingle = !inSingle;
        continue;
      }
      if (!inSingle && ch === '"') {
        inDouble = !inDouble;
        continue;
      }
      if (inSingle) {
        continue;
      }
    }
    if (ch === "$" && command[i + 1] === "(") {
      if (command[i + 2] === "(") {
        // Arithmetic expansion `$(( ... ))`: advance past `$((` and keep scanning inside for any
        // nested command substitutions `$(...)` or backticks.
        i += 2;
        continue;
      }
      let depth = 1;
      let j = i + 2;
      let subSingle = false;
      let subDouble = false;
      let subEsc = false;
      while (j < command.length && depth > 0) {
        const c = command[j];
        if (subEsc) {
          subEsc = false;
        } else if (!subSingle && c === "\\") {
          subEsc = true;
        } else if (!subDouble && c === "'") {
          subSingle = !subSingle;
        } else if (!subSingle && c === '"') {
          subDouble = !subDouble;
        } else if (!subSingle && !subDouble) {
          if (c === "(") {
            depth += 1;
          } else if (c === ")") {
            depth -= 1;
          }
        }
        j += 1;
      }
      nested.push(command.slice(i + 2, Math.max(i + 2, j - 1)));
      i = j - 1;
      continue;
    }
    if (ch === "`") {
      let j = i + 1;
      let subEsc = false;
      while (j < command.length) {
        const c = command[j];
        if (subEsc) {
          subEsc = false;
        } else if (c === "\\") {
          subEsc = true;
        } else if (c === "`") {
          break;
        }
        j += 1;
      }
      nested.push(command.slice(i + 1, j));
      i = j;
    }
  }
  return nested;
}

function validateExecutableToken(
  token: string,
  restArgs: string[],
  depth: number,
  cwd?: string,
): void {
  const trimmed = token.trim();
  if (!trimmed) {
    return;
  }
  const lower = trimmed.toLowerCase();
  if (lower.startsWith("/proc/") || lower.includes("/proc/")) {
    throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked path: ${trimmed})`);
  }
  const base = normalizeExecutableBase(trimmed);
  if (BLOCKED_INTERPRETER_RE.test(base)) {
    throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked executable: ${trimmed})`);
  }
  if (isPathLike(trimmed)) {
    if (!ALLOWED_POSIX_EXECUTABLES.has(base)) {
      throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked path executable: ${trimmed})`);
    }
  }

  // Handle wrappers that delegate execution to another command token.
  if (base === "env") {
    let idx = 0;
    while (idx < restArgs.length) {
      const arg = restArgs[idx] ?? "";
      if (arg === "--") {
        idx += 1;
        break;
      }
      if (arg === "-u" || arg === "--unset" || arg === "-C" || arg === "--chdir" || arg === "-S") {
        idx += 2;
        continue;
      }
      if (arg.startsWith("-")) {
        idx += 1;
        continue;
      }
      if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(arg)) {
        const key = arg.split("=", 1)[0]?.toUpperCase() ?? "";
        if (key === "PATH" || key === "LD_PRELOAD" || key === "LD_LIBRARY_PATH") {
          throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked env assignment: ${key})`);
        }
        idx += 1;
        continue;
      }
      break;
    }
    if (idx < restArgs.length) {
      validateExecutableToken(restArgs[idx]!, restArgs.slice(idx + 1), depth + 1, cwd);
    }
    return;
  }

  if (WRAPPER_PREFIXES.has(base)) {
    let idx = 0;
    while (idx < restArgs.length && (restArgs[idx]?.startsWith("-") ?? false)) {
      if (restArgs[idx] === "--") {
        idx += 1;
        break;
      }
      idx += 1;
    }
    if (idx < restArgs.length) {
      validateExecutableToken(restArgs[idx]!, restArgs.slice(idx + 1), depth + 1, cwd);
    }
    return;
  }

  if (base === "timeout") {
    let idx = 0;
    while (idx < restArgs.length && (restArgs[idx]?.startsWith("-") ?? false)) {
      if (restArgs[idx] === "-s" || restArgs[idx] === "-k") {
        idx += 2;
      } else {
        idx += 1;
      }
    }
    // Skip duration argument
    idx += 1;
    if (idx < restArgs.length) {
      validateExecutableToken(restArgs[idx]!, restArgs.slice(idx + 1), depth + 1, cwd);
    }
    return;
  }

  if (base === "xargs") {
    let idx = 0;
    while (idx < restArgs.length && (restArgs[idx]?.startsWith("-") ?? false)) {
      const flag = restArgs[idx]!;
      if (flag === "-I" || flag === "-n" || flag === "-P" || flag === "-L" || flag === "-d" || flag === "-E") {
        idx += 2;
      } else {
        idx += 1;
      }
    }
    if (idx < restArgs.length) {
      validateExecutableToken(restArgs[idx]!, restArgs.slice(idx + 1), depth + 1, cwd);
    }
    return;
  }

  if (base === "find") {
    for (let i = 0; i < restArgs.length; i += 1) {
      if (restArgs[i] === "-exec" || restArgs[i] === "-execdir") {
        const next = restArgs[i + 1];
        if (next) {
          validateExecutableToken(next, restArgs.slice(i + 2), depth + 1, cwd);
        }
      }
    }
    return;
  }

  if (base === "eval" && restArgs.length > 0 && depth < 6) {
    validateRestrictedExecCommandInternal(restArgs.join(" "), depth + 1, cwd);
    return;
  }

  if ((base === "awk" || base === "gawk") && depth < 6) {
    const joined = restArgs.join(" ");
    if (/\bsystem\s*\(/iu.test(joined)) {
      const sysMatches = joined.matchAll(/\bsystem\s*\(\s*(['"])([\s\S]*?)\1\s*\)/giu);
      for (const m of sysMatches) {
        if (m[2]) {
          validateRestrictedExecCommandInternal(m[2], depth + 1, cwd);
        }
      }
      if (/(?:python|node|perl|ruby|bun|uv|\/usr\/bin\/|\/usr\/local\/bin\/)/iu.test(joined)) {
        throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked awk system() invocation)`);
      }
    }
    return;
  }

  if ((base === "source" || base === ".") && restArgs.length > 0 && depth < 6) {
    const target = restArgs[0]!;
    const resolvedPath = cwd && !path.isAbsolute(target) ? path.resolve(cwd, target) : target;
    let content: string | null = null;
    try {
      const st = statSync(resolvedPath);
      if (st.isFile() && st.size <= 512 * 1024) {
        content = readFileSync(resolvedPath, "utf-8");
      }
    } catch {
      // ignore unreadable/missing files
    }
    if (content !== null) {
      validateRestrictedExecCommandInternal(content, depth + 1, path.dirname(resolvedPath));
    }
    return;
  }

  if ((base === "sh" || base === "bash" || base === "dash") && depth < 6) {
    for (let i = 0; i < restArgs.length; i += 1) {
      const arg = restArgs[i] ?? "";
      if (arg === "-c" || /^-[A-Za-z]*c[A-Za-z]*$/u.test(arg)) {
        const script = restArgs[i + 1];
        if (script) {
          validateRestrictedExecCommandInternal(script, depth + 1, cwd);
        }
        return;
      }
      if (!arg.startsWith("-") && arg !== "--") {
        // Running a script file (`bash script.sh`): inspect its contents if readable on disk.
        const resolvedPath = cwd && !path.isAbsolute(arg) ? path.resolve(cwd, arg) : arg;
        let content: string | null = null;
        try {
          const st = statSync(resolvedPath);
          if (st.isFile() && st.size <= 512 * 1024) {
            content = readFileSync(resolvedPath, "utf-8");
          }
        } catch {
          // File may not exist yet or not be readable; shell PATH still restricts execution.
        }
        if (content !== null) {
          validateRestrictedExecCommandInternal(content, depth + 1, path.dirname(resolvedPath));
        }
        return;
      }
    }
  }
}

function validateRestrictedExecCommandInternal(command: string, depth: number, cwd?: string): void {
  if (depth > 8) {
    return;
  }
  const { shellCode, unquotedBodies, shellBodies } = stripHeredocs(command);

  for (const nested of extractCommandSubstitutions(shellCode)) {
    validateRestrictedExecCommandInternal(nested, depth + 1, cwd);
  }
  // Unquoted heredoc bodies (<<EOF / <<-EOF) are literal data EXCEPT `$(...)` and backtick
  // command substitutions, which bash expands even after unescaped quotes like `it's $(...)`.
  for (const body of unquotedBodies) {
    for (const nested of extractCommandSubstitutions(body, { ignoreQuotes: true })) {
      validateRestrictedExecCommandInternal(nested, depth + 1, cwd);
    }
  }
  // Heredocs fed directly to `bash`/`sh`/`dash` are executed as shell scripts even when quoted.
  for (const body of shellBodies) {
    validateRestrictedExecCommandInternal(body, depth + 1, cwd);
  }

  for (const segment of splitShellSegments(shellCode)) {
    const tokens = tokenizeSegment(segment);
    if (tokens.length === 0) {
      continue;
    }
    let idx = 0;
    while (idx < tokens.length) {
      const tok = tokens[idx]!;
      const lower = tok.toLowerCase();
      if (lower === "for" || lower === "select") {
        // Skip loop variable identifier and optional `in <items...>` word list so names like
        // `for node in ...` or `for go in ...` are not misclassified as executables.
        idx += 2;
        if (tokens[idx]?.toLowerCase() === "do") {
          idx += 1;
          continue;
        }
        break;
      }
      if (lower === "case") {
        // `case <word> in` header: skip word and optional `in`.
        idx += 2;
        if (tokens[idx]?.toLowerCase() === "in") {
          idx += 1;
        }
        continue;
      }
      if (SHELL_KEYWORDS.has(lower)) {
        idx += 1;
        continue;
      }
      if (lower === "export" || lower === "declare" || lower === "typeset" || lower === "local") {
        for (const assign of tokens.slice(idx + 1)) {
          const key = assign.split("=", 1)[0]?.toUpperCase() ?? "";
          if (key === "PATH" || key === "LD_PRELOAD" || key === "LD_LIBRARY_PATH" || key === "BASH_ENV" || key === "ENV") {
            throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked export: ${key})`);
          }
        }
        idx = tokens.length;
        break;
      }
      if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(tok)) {
        const key = tok.split("=", 1)[0]?.toUpperCase() ?? "";
        if (key === "PATH" || key === "LD_PRELOAD" || key === "LD_LIBRARY_PATH" || key === "BASH_ENV" || key === "ENV") {
          throw new Error(`${SANDBOX_BLOCK_MESSAGE} (blocked assignment: ${key})`);
        }
        idx += 1;
        continue;
      }
      // Skip leading shell redirections (e.g. `< /tmp/in.txt cat` or `2>/dev/null curl ...`).
      if (/^(?:\d+)?(?:<>|>>|<<-|<<<|<<|>|<|>&|<&)$/.test(tok)) {
        idx += 2;
        continue;
      }
      if (/^(?:\d+)?(?:<>|>>|<<-|<<<|<<|>|<|>&|<&).+/.test(tok)) {
        idx += 1;
        continue;
      }
      validateExecutableToken(tok, tokens.slice(idx + 1), depth, cwd);
      break;
    }
  }
}

export function validateRestrictedExecCommand(command: string, cwd?: string): void {
  validateRestrictedExecCommandInternal(command, 0, cwd);
}

export function extractShellCommandFromArgv(argv: readonly string[]): string | null {
  if (argv.length === 0) {
    return null;
  }
  const base = normalizeExecutableBase(argv[0] ?? "");
  if (base === "sh" || base === "bash" || base === "dash") {
    for (let i = 1; i < argv.length; i += 1) {
      if (argv[i] === "-c" && typeof argv[i + 1] === "string") {
        return argv[i + 1]!;
      }
    }
  }
  return argv.join(" ");
}

export function buildRestrictedExecEnv(
  hostEnv: NodeJS.ProcessEnv = process.env,
  requestedEnv?: Record<string, string>,
): Record<string, string> {
  const restrictedPath = hostEnv[RESTRICTED_LOCAL_PATH_ENV]?.trim();
  if (!restrictedPath) {
    throw new Error(
      `${RESTRICTED_LOCAL_PATH_ENV} is required when ${RESTRICTED_LOCAL_EXEC_ENV}=1`,
    );
  }
  const home = hostEnv[RESTRICTED_LOCAL_HOME_ENV]?.trim() || "/tmp/openclaw-sandbox-home";
  const tmpdir = hostEnv[RESTRICTED_LOCAL_TMPDIR_ENV]?.trim() || "/tmp";

  const env: Record<string, string> = {
    PATH: restrictedPath,
    HOME: home,
    TMPDIR: tmpdir,
    USER: "sandbox",
    LOGNAME: "sandbox",
    LANG: "C.UTF-8",
    LC_ALL: "C.UTF-8",
    TERM: "dumb",
    OPENCLAW_SHELL: "exec",
  };

  if (requestedEnv) {
    for (const [key, value] of Object.entries(requestedEnv)) {
      const upper = key.toUpperCase();
      if (
        FORBIDDEN_REQUESTED_ENV_KEYS.has(upper) ||
        FORBIDDEN_REQUESTED_ENV_PREFIXES.some((prefix) => upper.startsWith(prefix))
      ) {
        throw new Error(
          `Security Violation: Environment variable '${key}' is forbidden in MultiVerse restricted exec sandbox.`,
        );
      }
      env[key] = String(value);
    }
  }

  return env;
}
