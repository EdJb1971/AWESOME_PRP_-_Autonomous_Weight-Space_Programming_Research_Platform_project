import { expect, test } from "@playwright/test";

test("load and unload a real local model with visible identity", async ({ page }) => {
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
  await panel.getByRole("button", { name: "Unload gpt2" }).click();
  await expect(panel.getByText("No real models loaded.")).toBeVisible();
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
