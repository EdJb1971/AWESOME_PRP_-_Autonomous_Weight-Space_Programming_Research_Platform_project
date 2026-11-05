import { expect, test } from "@playwright/test";
import { join } from "node:path";

test.beforeEach(async ({ request }) => {
  const headers = { Authorization: "Bearer test-only-token-00000000000000000000000000000000" };
  const response = await request.get("/api/v1/models", { headers });
  expect(response.status()).toBe(200);
  for (const model of await response.json()) {
    expect((await request.delete(`/api/v1/models/${model.model_id}`, { headers })).status()).toBe(200);
  }
});

test("load and unload a real local model with visible identity", async ({ page }) => {
  const failures: string[] = [];
  page.on("response", (response) => { if (response.url().includes("/api/") && response.status() >= 400) failures.push(`${response.status()} ${response.url()}`); });
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const panel = page.getByRole("region", { name: "Model runtime" });
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("browser-tiny");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await expect(panel.getByText(/gpt2 · .* parameters/)).toBeVisible();
  await panel.getByText("Verified load identity and hook points").click();
  await expect(panel.getByText("Model ID", { exact: true })).toBeVisible();
  await expect(panel.getByText("Logical state ID")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Selected for inspection and edits" })).toBeVisible();
  const modules = page.getByRole("region", { name: "Module tree" });
  await modules.getByRole("button", { name: "transformer.h.0 GPT2Block", exact: true }).click();
  await modules.getByRole("checkbox", { name: "Save full activations locally" }).check();
  const traceResponse = page.waitForResponse((response) => response.url().endsWith("/traces") && response.request().method() === "POST");
  await modules.getByRole("button", { name: "Trace selected module" }).click();
  expect((await traceResponse).status()).toBe(200);
  await expect(modules.getByTestId("module-trace")).toContainText("Measured real-model activation");
  await expect(modules.getByTestId("module-trace")).toContainText("blocks[0].resid_pre");
  await expect(modules.getByRole("table", { name: "Token norms blocks[0].resid_pre" })).toBeVisible();
  await expect(modules.getByRole("region", { name: "Logit lens" })).toBeVisible();
  await modules.getByRole("button", { name: "Verify saved snapshot" }).click();
  await expect(modules.getByText("Saved activation payload hash verified.")).toBeVisible();
  await modules.getByText("Activation interventions", { exact: true }).click();
  const causal = modules.getByRole("region", { name: "Real activation interventions" });
  await causal.getByRole("textbox", { name: "Target token text", exact: true }).fill("target");
  await causal.getByRole("button", { name: "Run intervention", exact: true }).click();
  await expect(causal.getByTestId("intervention-result")).toContainText("Measured activation intervention");
  await expect(causal.getByTestId("intervention-result")).toContainText("Full-vocabulary KL");
  await causal.getByText("Layer / position sweep", { exact: true }).click();
  await causal.getByRole("button", { name: "Run sweep", exact: true }).click();
  await expect(causal.getByRole("table", { name: "Intervention effect grid" })).toBeVisible();
  await causal.getByRole("combobox", { name: "Intervention operation" }).selectOption("steer");
  await causal.getByRole("textbox", { name: "Direction vector", exact: true }).fill("[1,0,0,0,0,0,0,0]");
  await causal.getByRole("button", { name: "Save direction", exact: true }).click();
  await expect(causal.getByRole("textbox", { name: "Stored direction ID" })).toHaveValue(/^[0-9a-f]{32}$/);
  await causal.getByRole("button", { name: "Run intervention", exact: true }).click();
  await expect(causal.getByTestId("intervention-result")).toContainText("steer");
  await page.getByRole("button", { name: /^lm_head.weight/ }).click();
  await expect(page.getByRole("heading", { name: "Tensor Parameter Inspector" })).toBeVisible();
  await expect(page.getByText("Computing spectral decomposition", { exact: false })).toHaveCount(0);
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  await page.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  await expect(page.getByText("Patch Applied Successfully")).toBeVisible();
  await page.getByText("Edited model identity").click();
  await expect(page.getByText("Edited model identity").locator("..").getByText("Content digest:", { exact: false })).toBeVisible();
  const stack = page.getByRole("region", { name: "Active patch stack" });
  await stack.getByRole("button", { name: "Revert patch 1", exact: true }).click();
  await expect(stack.getByRole("status")).toContainText("Baseline restored.");
  await expect(stack).toContainText("0 active patches");
  await page.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  await expect(stack).toContainText("1 active patches");
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  await expect(stack).toContainText("1 active patches");
  await stack.getByRole("button", { name: "Verify full model" }).click();
  await expect(stack.getByRole("status")).toContainText("full_model");
  await stack.getByRole("button", { name: "Reset model to baseline" }).click();
  await stack.getByRole("button", { name: "Confirm baseline reset", exact: true }).click();
  await expect(stack).toContainText("0 active patches");
  await expect(stack.getByRole("status")).toContainText("Baseline restored.");
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
  expect(failures).toEqual([]);
});

test("saved journal restores exact identity after unloading and reloading the base", async ({ page }, testInfo) => {
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const panel = page.getByRole("region", { name: "Model runtime" });
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("browser-tiny");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await page.getByRole("button", { name: /^lm_head.weight/ }).click();
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  const stack = page.getByRole("region", { name: "Active patch stack" });
  await expect(stack).toContainText("0 active patches");
  const appliedResponse = page.waitForResponse((response) => response.url().endsWith("/transforms/apply") && response.status() === 200);
  const stackResponse = page.waitForResponse((response) => response.url().endsWith("/patches") && response.status() === 200);
  await page.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  const applied = await (await appliedResponse).json();
  const saved = await (await stackResponse).json();
  await expect(stack).toContainText("1 active patches");
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("browser-tiny");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await expect(panel.getByRole("button", { name: "Selected for inspection and edits" })).toBeVisible();
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  await stack.getByRole("combobox", { name: "Saved journal" }).selectOption(saved.journal_id);
  const restoredResponse = page.waitForResponse((response) => response.url().endsWith("/patches/restore"));
  await stack.getByRole("button", { name: "Restore saved stack", exact: true }).click();
  const restored = await restoredResponse;
  expect(restored.status()).toBe(200);
  expect(await restored.json()).toMatchObject({ state_id: applied.state_id, content_digest: applied.content_digest, verification_scope: "full_model" });
  await expect(stack).toContainText("1 active patches");
  await expect(stack.getByRole("status")).toContainText("full_model");
  await stack.screenshot({ path: testInfo.outputPath("restored-journal.png") });
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
});

test("preview reports budget violations and uploaded factors edit and revert real weights", async ({ page }, testInfo) => {
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const panel = page.getByRole("region", { name: "Model runtime" });
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("browser-tiny");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await page.getByRole("button", { name: /^lm_head.weight/ }).click();
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  const composer = page.getByRole("region", { name: "Weight edit composer" });
  const stack = page.getByRole("region", { name: "Active patch stack" });
  await expect(stack).toContainText("0 active patches");
  await composer.getByRole("textbox", { name: "Maximum L2", exact: true }).fill("0");
  await composer.getByRole("button", { name: "Preview edit", exact: true }).click();
  const measurements = composer.getByRole("region", { name: "Edit measurements" });
  await expect(measurements).toContainText("Dry-run complete");
  await expect(measurements).toContainText("Budget violations: max_delta_l2");
  await expect(stack).toContainText("0 active patches");
  await composer.getByRole("textbox", { name: "Maximum L2", exact: true }).fill("1");
  await composer.getByRole("combobox", { name: "Edit operation" }).selectOption("low_rank_update");
  await composer.getByLabel("Safetensors factor file").setInputFiles(join(process.env.WEIGHTFORGE_E2E_DATA_DIR!, "browser-factors.safetensors"));
  await composer.getByRole("button", { name: "Upload and validate factors" }).click();
  await expect(composer.getByText("Validated factors:", { exact: false })).toBeVisible();
  await composer.getByRole("button", { name: "Preview edit", exact: true }).click();
  await expect(measurements).toContainText("All configured budgets passed.");
  await expect(measurements).toContainText("Realised L2");
  await expect(measurements).toContainText("Cast rounding L2");
  await composer.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  await expect(measurements).toContainText("Patch Applied Successfully");
  await expect(stack).toContainText("1 active patches");
  await composer.screenshot({ path: testInfo.outputPath("realised-edit.png") });
  await stack.getByRole("button", { name: "Revert patch 1" }).click();
  await expect(stack).toContainText("0 active patches");
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
});

test("save merged and delta snapshots then reload the exact edited checkpoint", async ({ page }, testInfo) => {
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const panel = page.getByRole("region", { name: "Model runtime" });
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("browser-tiny");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await page.getByRole("button", { name: /^lm_head.weight/ }).click();
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  const editedResponse = page.waitForResponse((response) => response.url().endsWith("/transforms/apply") && response.status() === 200);
  await page.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  const edited = await (await editedResponse).json();
  await page.getByText("Save edited checkpoint", { exact: true }).click();
  const save = page.getByRole("region", { name: "Checkpoint save" });
  await save.getByRole("textbox", { name: "Checkpoint output folder" }).fill("browser-merged");
  const savedResponse = page.waitForResponse((response) => response.url().endsWith("/save"));
  await save.getByRole("button", { name: "Save verified snapshot" }).click();
  const response = await savedResponse;
  expect(response.status()).toBe(200);
  const saved = await response.json();
  expect(saved.content_digest).toBe(edited.content_digest);
  await expect(save.getByRole("status")).toContainText("Verified merged checkpoint saved.");
  await save.screenshot({ path: testInfo.outputPath("saved-checkpoint.png") });
  await save.getByRole("combobox", { name: "Checkpoint save format" }).selectOption("delta");
  await save.getByRole("textbox", { name: "Checkpoint output folder" }).fill("browser-delta");
  await save.getByRole("button", { name: "Save verified snapshot" }).click();
  await expect(save.getByRole("status")).toContainText("Verified parameter overlay saved.");
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill(saved.output_path);
  const reloadedResponse = page.waitForResponse((result) => result.url().endsWith("/models/load"));
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  const reloaded = await reloadedResponse;
  expect(reloaded.status()).toBe(200);
  expect((await reloaded.json()).content_digest).toBe(edited.content_digest);
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
});

test("unsafe load paths show a useful failure", async ({ page }) => {
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/explorer");
  const panel = page.getByRole("region", { name: "Model runtime" });
  await panel.getByRole("textbox", { name: "Checkpoint path or Hub ID" }).fill("../../outside");
  await panel.getByRole("button", { name: "Load model", exact: true }).click();
  await expect(panel.getByRole("alert")).toContainText("outside permitted directories");
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
});

test("records direct UI actions in the model's auto-created scratch experiment lineage", async ({ page, request }) => {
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

  await request.post("/api/v1/transforms/apply", {
    headers: auth,
    data: {
      model_id: model.model_id,
      target_layer: "lm_head.weight",
      operation: "sparse_edit",
      indices: [[6, 0]],
      values: [0.5],
    },
  });

  await page.getByRole("link", { name: "Manual Tools" }).click();
  await expect(page.getByText(`Scratch workbench experiment for ${model.model_id}`)).toBeVisible();
  await expect(page.getByText("apply_patch")).toBeVisible();
  await expect(page.getByText(/State:/).first()).toBeVisible();
});

test("command palette, theme toggle, persistent pane layout and provenance toast work seamlessly", async ({ page, request }) => {
  const token = "test-only-token-" + "0".repeat(32);
  const auth = { Authorization: `Bearer ${token}` };
  const models = await request.get("/api/v1/models", { headers: auth });
  for (const model of await models.json()) await request.delete(`/api/v1/models/${model.model_id}`, { headers: auth });
  await page.addInitScript(value => sessionStorage.setItem("weightforge.authToken", value), token);
  await page.goto("/explorer");

  // Toggle theme and verify data-theme updates
  await page.getByRole("button", { name: "Toggle theme" }).click();
  await expect(page.locator("[data-theme='light']").first()).toBeVisible();
  await page.getByRole("button", { name: "Toggle theme" }).click();
  await expect(page.locator("[data-theme='dark']").first()).toBeVisible();

  // Cycle persistent pane layout
  await page.getByRole("button", { name: "Cycle explorer pane layout" }).click();
  await expect(page.getByText("Layout: wide-tree")).toBeVisible();

  // Open command palette and jump to Catalog
  await page.getByRole("button", { name: "Open command palette" }).click();
  const dialog = page.getByRole("dialog", { name: "Command palette" });
  await expect(dialog).toBeVisible();
  await dialog.getByLabel("Filter commands").fill("Catalog");
  await dialog.getByRole("option").first().click();
  await expect(page.getByText("Transformation Catalog & Reproducible Artifacts")).toBeVisible();

  // Navigate back to Explorer and load a model -> provenance toast appears
  await page.getByRole("link", { name: "Model Explorer" }).click();
  const loader = page.getByRole("region", { name: "Model runtime" });
  await loader.getByLabel("Checkpoint path or Hub ID").fill("browser-tiny");
  const loaded = page.waitForResponse(response => response.url().endsWith("/models/load") && response.request().method() === "POST");
  await loader.getByRole("button", { name: "Load model", exact: true }).click();
  const model = await (await loaded).json();
  await expect(page.getByRole("region", { name: "Provenance notifications" })).toContainText("Loaded gpt2");
  await expect(page.getByLabel("Active model switcher")).toBeVisible();

  // Apply a sparse patch to lm_head.weight, then inspect it in TensorInspector to verify histogram, norm heatmaps, and patched cells overlay
  await request.post("/api/v1/transforms/apply", {
    headers: auth,
    data: {
      model_id: model.model_id,
      target_layer: "lm_head.weight",
      operation: "sparse_edit",
      indices: [[6, 0], [6, 1]],
      values: [0.5, -0.5],
    },
  });
  await page.getByLabel("Sort parameters").selectOption("numel-desc");
  await page.getByPlaceholder("Search parameter tensor...").fill("lm_head.weight");
  await page.getByRole("button", { name: /lm_head\.weight/ }).first().click();
  await expect(page.getByText("Value Distribution Histogram")).toBeVisible();
  await expect(page.getByText("Row & Column L2 Norm Heatmaps")).toBeVisible();
  await expect(page.getByText("2 active patched elements")).toBeVisible();
  await expect(page.getByText("[6, 0]")).toBeVisible();
});
