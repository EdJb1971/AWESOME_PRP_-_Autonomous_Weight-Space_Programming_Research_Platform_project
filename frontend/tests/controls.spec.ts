import { expect, test } from "@playwright/test";

test("runs real matched controls and retains the user's active candidate", async ({ page, request }) => {
  const auth = { Authorization: "Bearer test-only-token-00000000000000000000000000000000" };
  const models = await request.get("/api/v1/models", { headers: auth });
  for (const model of await models.json()) await request.delete(`/api/v1/models/${model.model_id}`, { headers: auth });
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const loader = page.getByRole("region", { name: "Model runtime" });
  await loader.getByLabel("Checkpoint path or Hub ID").fill("browser-tiny");
  const loaded = page.waitForResponse(response => response.url().endsWith("/models/load") && response.request().method() === "POST");
  await loader.getByRole("button", { name: "Load model", exact: true }).click();
  const model = await (await loaded).json();
  const applied = await request.post("/api/v1/transforms/apply", { headers: auth, data: {
    model_id: model.model_id, target_layer: "lm_head.weight", operation: "sparse_edit",
    indices: Array.from({ length: 8 }, (_, index) => [6, index]), values: [1, -1, 0, 0, 0, 0, 0, 0],
  } });
  expect(applied.status()).toBe(200);
  const edited = await applied.json();
  const stackBefore = await (await request.get(`/api/v1/models/${model.model_id}/patches`, { headers: auth })).json();
  await page.getByRole("link", { name: "Datasets & Evaluation" }).click();
  await page.getByLabel("Dataset name").fill("Planted control examples");
  const records = Array.from({ length: 6 }, (_, index) => ({ prompt: `${`word${index + 7} `.repeat(index)}clean`, target: "target", contrast: "word7", group_id: `browser-group-${index}` }));
  await page.getByLabel("JSONL file").setInputFiles({ name: "controls.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(records.map(record => JSON.stringify(record)).join("\n")) });
  await page.getByRole("button", { name: "Import dataset", exact: true }).click();
  const panel = page.getByRole("region", { name: "Controlled comparison", exact: true });
  await panel.getByLabel("Comparison metric").selectOption("logit_difference");
  await expect(panel.getByRole("button", { name: "Run controlled comparison", exact: true })).toBeEnabled();
  const comparison = page.waitForResponse(response => response.url().endsWith("/comparisons/run") && response.request().method() === "POST");
  await panel.getByRole("button", { name: "Run controlled comparison", exact: true }).click();
  const response = await comparison;
  expect(response.status()).toBe(200);
  const result = await response.json();
  expect(result.decision).toBe("supported");
  expect(result.catalog_eligible).toBe(false);
  expect(result.runs.length).toBe(25);
  expect(result.no_op_r1 && result.no_op_r2 && result.candidate_r2).toBe(true);
  const report = panel.getByRole("region", { name: "Comparison report" });
  await expect(report.getByRole("status")).toContainText("supported");
  await report.getByText("Random-control effects", { exact: true }).click();
  await page.screenshot({ path: "test-results/control-report.png", fullPage: true });
  const current = await (await request.get(`/api/v1/models/${model.model_id}`, { headers: auth })).json();
  expect(current.content_digest).toBe(edited.content_digest);
  expect(await (await request.get(`/api/v1/models/${model.model_id}/patches`, { headers: auth })).json()).toEqual(stackBefore);
});

test("flags and blocks an off-target regression when general LM degrades beyond threshold", async ({ page, request }) => {
  const token = "test-only-token-" + "0".repeat(32);
  const auth = { Authorization: `Bearer ${token}` };
  const models = await request.get("/api/v1/models", { headers: auth });
  for (const model of await models.json()) await request.delete(`/api/v1/models/${model.model_id}`, { headers: auth });
  await page.addInitScript(value => sessionStorage.setItem("weightforge.authToken", value), token);
  await page.goto("/explorer");
  const loader = page.getByRole("region", { name: "Model runtime" });
  await loader.getByLabel("Checkpoint path or Hub ID").fill("browser-tiny");
  const loaded = page.waitForResponse(response => response.url().endsWith("/models/load") && response.request().method() === "POST");
  await loader.getByRole("button", { name: "Load model", exact: true }).click();
  const model = await (await loaded).json();
  const applied = await request.post("/api/v1/transforms/apply", { headers: auth, data: {
    model_id: model.model_id, target_layer: "lm_head.weight", operation: "sparse_edit",
    indices: Array.from({ length: 8 }, (_, index) => [6, index]), values: [1, -1, 0, 0, 0, 0, 0, 0],
  } });
  expect(applied.status()).toBe(200);

  async function importJsonl(name: string, rows: Record<string, unknown>[]) {
    const res = await request.post(`/api/v1/datasets/import?name=${encodeURIComponent(name)}`, {
      headers: { ...auth, "Content-Type": "application/x-ndjson" },
      data: rows.map(row => JSON.stringify(row)).join("\n") + "\n",
    });
    expect(res.status()).toBe(200);
    return (await res.json()).dataset.dataset_id as string;
  }

  await importJsonl("Regression LM", Array.from({ length: 6 }, (_, i) => ({ task: "lm", prompt: `${`word${i + 7} `.repeat(i + 1)}clean word${i + 7}`, group_id: `lm-${i}` })));
  await importJsonl("Regression Neighbourhood", Array.from({ length: 6 }, (_, i) => ({ prompt: `${`word${i + 7} `.repeat(i + 1)}clean`, target: "target", contrast: "word7", group_id: `neigh-${i}`, relation: "neighbourhood" })));
  await importJsonl("Regression Unrelated A", Array.from({ length: 6 }, (_, i) => ({ prompt: `${`word${8 + (i % 5)} `.repeat(i + 1)}clean`, target: "word8", contrast: "word9", group_id: `ua-${i}` })));
  await importJsonl("Regression Unrelated B", Array.from({ length: 6 }, (_, i) => ({ prompt: `${`word${9 + (i % 4)} `.repeat(i + 1)}clean`, target: "word10", contrast: "word11", group_id: `ub-${i}` })));

  await page.getByRole("link", { name: "Datasets & Evaluation" }).click();
  await page.getByLabel("Dataset name").fill("Regression Target");
  const targetRows = Array.from({ length: 6 }, (_, index) => ({ prompt: `${`word${index + 7} `.repeat(index)}clean`, target: "target", contrast: "word7", group_id: `t-${index}` }));
  await page.getByLabel("JSONL file").setInputFiles({ name: "target.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(targetRows.map(r => JSON.stringify(r)).join("\n")) });
  await page.getByRole("button", { name: "Import dataset", exact: true }).click();

  const regSection = page.getByRole("region", { name: "Off-target regression suite", exact: true });
  await regSection.getByLabel("Check 1 dataset").selectOption({ label: "Regression LM" });
  await regSection.getByLabel("Check 1 max loss").fill("0.01");
  await regSection.getByLabel("Check 2 dataset").selectOption({ label: "Regression Neighbourhood" });
  await regSection.getByLabel("Check 2 max loss").fill("1");
  await regSection.getByLabel("Check 3 dataset").selectOption({ label: "Regression Unrelated A" });
  await regSection.getByLabel("Check 3 max loss").fill("1");
  await regSection.getByLabel("Check 4 dataset").selectOption({ label: "Regression Unrelated B" });
  await regSection.getByLabel("Check 4 max loss").fill("1");

  const regWait = page.waitForResponse(response => response.url().endsWith("/regressions/run") && response.request().method() === "POST");
  await regSection.getByRole("button", { name: "Run regression suite", exact: true }).click();
  const regRes = await regWait;
  expect(regRes.status()).toBe(200);
  const regJson = await regRes.json();
  expect(regJson.target_decision).toBe("supported");
  expect(regJson.decision).toBe("blocked");
  expect(regJson.scientific_gate_passed).toBe(false);
  expect(regJson.matrix[0].status).toBe("failed");
  const regReport = regSection.getByRole("region", { name: "Regression report" });
  await expect(regReport.getByRole("status")).toContainText("blocked");
  const matrix = regReport.getByRole("table", { name: "Regression matrix" });
  await expect(matrix).toContainText("failed");
  await matrix.scrollIntoViewIfNeeded();
  await page.screenshot({ path: "test-results/regression-report.png" });
});

test("freezes a confirmatory protocol and runs locked-test final evaluation with exposure accounting", async ({ page, request }) => {
  const token = "test-only-token-" + "0".repeat(32);
  const auth = { Authorization: `Bearer ${token}` };
  const models = await request.get("/api/v1/models", { headers: auth });
  for (const model of await models.json()) await request.delete(`/api/v1/models/${model.model_id}`, { headers: auth });
  await page.addInitScript(value => sessionStorage.setItem("weightforge.authToken", value), token);
  await page.goto("/explorer");
  const loader = page.getByRole("region", { name: "Model runtime" });
  await loader.getByLabel("Checkpoint path or Hub ID").fill("browser-tiny");
  const loaded = page.waitForResponse(response => response.url().endsWith("/models/load") && response.request().method() === "POST");
  await loader.getByRole("button", { name: "Load model", exact: true }).click();
  const model = await (await loaded).json();
  const applied = await request.post("/api/v1/transforms/apply", { headers: auth, data: {
    model_id: model.model_id, target_layer: "lm_head.weight", operation: "sparse_edit",
    indices: Array.from({ length: 8 }, (_, index) => [6, index]), values: [1, -1, 0, 0, 0, 0, 0, 0],
  } });
  expect(applied.status()).toBe(200);

  await page.getByRole("link", { name: "Datasets & Evaluation" }).click();
  await page.getByLabel("Dataset name").fill("Clean Locked Test");
  const testRows = [
    ...Array.from({ length: 3 }, (_, i) => ({ split: "dev", prompt: `${`word${i + 7} `.repeat(i)}clean`, target: "target", contrast: "word7", group_id: `dev-clean-${i}` })),
    ...Array.from({ length: 6 }, (_, i) => ({ split: "test", prompt: `${`word${i + 7} `.repeat(i)}clean`, target: "target", contrast: "word7", group_id: `test-clean-${i}` })),
  ];
  await page.getByLabel("JSONL file").setInputFiles({ name: "clean-test.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(testRows.map(r => JSON.stringify(r)).join("\n")) });
  await page.getByRole("button", { name: "Import dataset", exact: true }).click();

  const finalSection = page.getByRole("region", { name: "Final locked-test evaluation", exact: true });
  await expect(finalSection).toContainText("0 cross-split group overlaps (clean)");
  const freezeWait = page.waitForResponse(response => response.url().endsWith("/protocols/freeze") && response.request().method() === "POST");
  await finalSection.getByRole("button", { name: "Freeze confirmatory protocol", exact: true }).click();
  const freezeRes = await freezeWait;
  expect(freezeRes.status()).toBe(200);
  const frozen = await freezeRes.json();
  expect(frozen.freeze_id).toMatch(/^[0-9a-f]{32}$/);

  const finalWait = page.waitForResponse(response => response.url().endsWith("/final/run") && response.request().method() === "POST");
  await finalSection.getByRole("button", { name: "Run final evaluation", exact: true }).click();
  const finalRes = await finalWait;
  expect(finalRes.status()).toBe(200);
  const finalJson = await finalRes.json();
  expect(finalJson.clean_held_out).toBe(true);
  expect(finalJson.confirmatory_claim_valid).toBe(true);
  const finalReport = finalSection.getByRole("region", { name: "Final evaluation report" });
  await expect(finalReport.getByRole("status")).toContainText("Clean held-out");
  await finalReport.scrollIntoViewIfNeeded();
  await page.screenshot({ path: "test-results/final-evaluation-report.png" });
});
