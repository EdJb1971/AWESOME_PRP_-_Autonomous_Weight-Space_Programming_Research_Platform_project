import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const { readFileFromUrl } = require("@redocly/openapi-core/lib/utils.js");

// Redocly 1.x expects minimatch 5's callable CommonJS default. Our narrow patch
// adapts it to minimatch 11's named export; exercise the real caller after npm ci.
test("Redocly URL matching works with the patched minimatch dependency", async () => {
  for (const [url, expected] of [
    ["https://example.com/models/a", { "X-Match": "yes", "X-Without-Protocol": "yes" }],
    ["https://other.example/a", {}],
  ]) {
    let actual;
    await readFileFromUrl(url, {
      headers: [
        { matches: "https://example.com/**", name: "X-Match", value: "yes" },
        { matches: "example.com/**", name: "X-Without-Protocol", value: "yes" },
      ],
      customFetch: async (_url, options) => {
        actual = options.headers;
        return { ok: true, text: async () => "{}", headers: new Headers() };
      },
    });
    assert.deepEqual(actual, expected);
  }
});

test("the generator rejects stale TypeScript without overwriting it", () => {
  const frontend = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  const directory = mkdtempSync(join(tmpdir(), "wf-contract-"));
  const output = join(directory, "stale.d.ts");
  const original = "// deliberately stale contract\n";
  writeFileSync(output, original);
  try {
    const result = spawnSync(process.execPath, [
      join(frontend, "node_modules/openapi-typescript/bin/cli.js"),
      join(frontend, "openapi.json"), "-o", output, "--check",
    ], { cwd: frontend, encoding: "utf-8" });
    assert.equal(result.status, 1, result.stderr);
    assert.equal(readFileSync(output, "utf-8"), original);
  } finally {
    const target = resolve(directory);
    assert.equal(dirname(target), resolve(tmpdir()));
    assert.ok(basename(target).startsWith("wf-contract-"));
    rmSync(target, { recursive: true, force: true });
  }
});
