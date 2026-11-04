import { defineConfig } from "@playwright/test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const frontend = dirname(fileURLToPath(import.meta.url));
const repository = resolve(frontend, "..");
const python = join(repository, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
const dataDir = process.env.WEIGHTFORGE_E2E_DATA_DIR ?? mkdtempSync(join(tmpdir(), "wf-e2e-"));
process.env.WEIGHTFORGE_E2E_DATA_DIR = dataDir;

export default defineConfig({
  testDir: "./tests",
  testMatch: "**/*.spec.ts",
  globalSetup: "./tests/setup.ts",
  globalTeardown: "./tests/cleanup.ts",
  workers: 1,
  use: { baseURL: "http://127.0.0.1:15280", trace: "retain-on-failure" },
  webServer: [
    {
      command: `"${python}" -m weightforge.cli serve --port 18004`,
      cwd: repository,
      url: "http://127.0.0.1:18004/health",
      reuseExistingServer: false,
      env: {
        WEIGHTFORGE_DATA_DIR: dataDir,
        WEIGHTFORGE_DATABASE_URL: `sqlite+aiosqlite:///${join(dataDir, "e2e.db").replaceAll("\\", "/")}`,
        WEIGHTFORGE_HOST: "127.0.0.1",
        WEIGHTFORGE_DEVICE: "cpu",
        WEIGHTFORGE_ALLOWED_MODEL_DIRS: "[]",
        HF_HUB_OFFLINE: "1",
        TRANSFORMERS_OFFLINE: "1",
        OMP_NUM_THREADS: "1",
        MKL_NUM_THREADS: "1",
        WEIGHTFORGE_AUTH_TOKEN: "test-only-token-00000000000000000000000000000000",
      },
    },
    {
      command: "npm run dev",
      cwd: frontend,
      url: "http://127.0.0.1:15280",
      reuseExistingServer: false,
      env: { WEIGHTFORGE_API_URL: "http://127.0.0.1:18004", WEIGHTFORGE_UI_PORT: "15280" },
    },
  ],
});
