import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export default function setup() {
  const repository = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
  const python = join(repository, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  const dataDir = process.env.WEIGHTFORGE_E2E_DATA_DIR;
  if (!dataDir) throw new Error("Browser data directory was not configured");
  const result = spawnSync(python, ["-m", "tests.fixtures.create_browser_model", dataDir], { cwd: repository, encoding: "utf8" });
  if (result.status !== 0) throw new Error(`Could not create offline browser fixture: ${result.stderr}`);
}
