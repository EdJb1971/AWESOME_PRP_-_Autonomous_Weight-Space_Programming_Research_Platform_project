import { expect, test } from "@playwright/test";

test("imports real datasets, deduplicates and previews held-out prompts without answers", async ({ page }) => {
  await page.addInitScript(() => sessionStorage.setItem("weightforge.authToken", "test-only-token-00000000000000000000000000000000"));
  await page.goto("/benchmarks");
  const registry = page.getByRole("region", { name: "Dataset registry" });
  await expect(page.getByRole("heading", { name: "Dataset registry" })).toBeVisible();
  await page.getByRole("button", { name: "Add Starter factual recall" }).click();
  await expect(registry.getByRole("status")).toContainText("9 records");
  await page.getByRole("button", { name: "Add Starter factual recall" }).click();
  await expect(registry.getByRole("status")).toContainText("Already registered");
  await page.getByLabel("Dataset name").fill("Browser dataset");
  const data = JSON.stringify({ prompt: "Browser-only question", target: "HIDDEN_BROWSER_TARGET", split: "test", metadata: { answer: "HIDDEN_BROWSER_TARGET" } }) + "\n";
  await page.getByLabel("JSONL file").setInputFiles({ name: "custom.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(data) });
  await page.getByRole("button", { name: "Import dataset", exact: true }).click();
  await expect(registry.getByRole("status")).toContainText("Browser dataset");
  await page.getByLabel("Preview split").selectOption("test");
  await expect(page.getByText("Browser-only question", { exact: true })).toBeVisible();
  await expect(page.getByText("HIDDEN_BROWSER_TARGET", { exact: false })).toHaveCount(0);
  await expect(page.getByText(/^SHA-256 [a-f0-9]{64}$/).first()).toBeVisible();
  await page.screenshot({ path: "test-results/dataset-registry.png", fullPage: true });
  await page.getByLabel("JSONL file").setInputFiles({ name: "bad.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from('{"prompt":"bad"}\n') });
  await page.getByRole("button", { name: "Import dataset", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Line 1");
});
