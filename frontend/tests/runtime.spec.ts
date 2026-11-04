import { expect, test } from "@playwright/test";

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
  await modules.getByRole("button", { name: "Trace selected module" }).click();
  await expect(modules.getByTestId("module-trace")).toContainText("Measured real-model activation");
  await expect(modules.getByTestId("module-trace")).toContainText("blocks[0].resid_pre");
  await page.getByRole("button", { name: /^lm_head.weight/ }).click();
  await expect(page.getByRole("heading", { name: "Tensor Parameter Inspector" })).toBeVisible();
  await expect(page.getByText("Computing spectral decomposition", { exact: false })).toHaveCount(0);
  await page.getByRole("link", { name: "Weight Transforms" }).click();
  await page.getByRole("button", { name: "Apply In-Memory Patch" }).click();
  await expect(page.getByText("Patch Applied Successfully")).toBeVisible();
  await page.getByText("Edited model identity").click();
  await expect(page.getByText("Content digest:", { exact: false })).toBeVisible();
  await page.getByRole("button", { name: "Rollback to Baseline" }).click();
  await expect(page.getByText("Checkpoint baseline restored and live parameter verified.", { exact: false })).toBeVisible();
  await page.getByRole("link", { name: "Model Explorer" }).click();
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
  expect(failures).toEqual([]);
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
