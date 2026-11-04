import { rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, resolve } from "node:path";

export default function cleanup() {
  const directory = process.env.WEIGHTFORGE_E2E_DATA_DIR;
  if (!directory) return;
  const target = resolve(directory);
  if (dirname(target) !== resolve(tmpdir()) || !basename(target).startsWith("wf-e2e-")) {
    throw new Error("Refusing to remove an unexpected test data directory");
  }
  rmSync(target, { recursive: true, force: true });
}
