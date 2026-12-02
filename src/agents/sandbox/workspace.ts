import syncFs from "node:fs";
import fs from "node:fs/promises";
import path from "node:path";
import { openBoundaryFile } from "../../infra/boundary-file-read.js";
import { resolveUserPath } from "../../utils.js";
import {
  DEFAULT_AGENTS_FILENAME,
  DEFAULT_BOOTSTRAP_FILENAME,
  DEFAULT_HEARTBEAT_FILENAME,
  DEFAULT_IDENTITY_FILENAME,
  DEFAULT_SOUL_FILENAME,
  DEFAULT_TOOLS_FILENAME,
  DEFAULT_USER_FILENAME,
  ensureAgentWorkspace,
} from "../workspace.js";

const SANDBOX_SKILLS_COMPAT_TARGET = "../../skills";

async function lstatIfPresent(filePath: string): Promise<syncFs.Stats | null> {
  try {
    return await fs.lstat(filePath);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return null;
    }
    throw error;
  }
}

async function ensureRealDirectory(filePath: string, label: string): Promise<void> {
  let entry = await lstatIfPresent(filePath);
  if (!entry) {
    try {
      await fs.mkdir(filePath);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") {
        throw error;
      }
    }
    entry = await fs.lstat(filePath);
  }
  if (entry.isSymbolicLink() || !entry.isDirectory()) {
    throw new Error(`Sandbox skill compatibility ${label} must be a real directory`);
  }
}

/**
 * Preserve prompt-advertised workspace skill paths inside isolated workspaces.
 *
 * Skills are discovered in the agent workspace, so their prompt location is
 * typically `~/.openclaw/workspace/skills/<name>/SKILL.md`. Sandboxes with
 * workspaceAccess=none receive a sanitized mirror at `<sandbox>/skills`, and
 * HOME points at `<sandbox>`. Keep the advertised path usable without copying
 * the gateway workspace or weakening sandbox access.
 */
export async function ensureSandboxSkillCompatibilityPath(workspaceDir: string): Promise<void> {
  const rootDir = path.resolve(workspaceDir);
  const skillsDir = path.join(rootDir, "skills");
  const openclawDir = path.join(rootDir, ".openclaw");
  const compatWorkspaceDir = path.join(openclawDir, "workspace");
  const compatSkillsPath = path.join(compatWorkspaceDir, "skills");

  await ensureRealDirectory(rootDir, "workspace root");
  await ensureRealDirectory(skillsDir, "skills source");
  await ensureRealDirectory(openclawDir, ".openclaw component");
  await ensureRealDirectory(compatWorkspaceDir, "workspace component");

  let compatEntry = await lstatIfPresent(compatSkillsPath);
  if (!compatEntry) {
    try {
      await fs.symlink(SANDBOX_SKILLS_COMPAT_TARGET, compatSkillsPath);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") {
        throw error;
      }
    }
    compatEntry = await fs.lstat(compatSkillsPath);
  }
  if (!compatEntry.isSymbolicLink()) {
    throw new Error("Sandbox skill compatibility path must be a symbolic link");
  }

  const linkTarget = await fs.readlink(compatSkillsPath);
  const resolvedTarget = path.resolve(compatWorkspaceDir, linkTarget);
  if (linkTarget !== SANDBOX_SKILLS_COMPAT_TARGET || resolvedTarget !== skillsDir) {
    throw new Error("Sandbox skill compatibility path has an unsafe target");
  }
}

export async function ensureSandboxWorkspace(
  workspaceDir: string,
  seedFrom?: string,
  skipBootstrap?: boolean,
) {
  await fs.mkdir(workspaceDir, { recursive: true });
  if (seedFrom) {
    const seed = resolveUserPath(seedFrom);
    const files = [
      DEFAULT_AGENTS_FILENAME,
      DEFAULT_SOUL_FILENAME,
      DEFAULT_TOOLS_FILENAME,
      DEFAULT_IDENTITY_FILENAME,
      DEFAULT_USER_FILENAME,
      DEFAULT_BOOTSTRAP_FILENAME,
      DEFAULT_HEARTBEAT_FILENAME,
    ];
    for (const name of files) {
      const src = path.join(seed, name);
      const dest = path.join(workspaceDir, name);
      try {
        await fs.access(dest);
      } catch {
        try {
          const opened = await openBoundaryFile({
            absolutePath: src,
            rootPath: seed,
            boundaryLabel: "sandbox seed workspace",
          });
          if (!opened.ok) {
            continue;
          }
          try {
            const content = syncFs.readFileSync(opened.fd, "utf-8");
            await fs.writeFile(dest, content, { encoding: "utf-8", flag: "wx" });
          } finally {
            syncFs.closeSync(opened.fd);
          }
        } catch {
          // ignore missing seed file
        }
      }
    }
  }
  await ensureAgentWorkspace({
    dir: workspaceDir,
    ensureBootstrapFiles: !skipBootstrap,
  });
}
