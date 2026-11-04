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
