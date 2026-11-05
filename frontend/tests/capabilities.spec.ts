import { expect, test } from "@playwright/test";

const TOKEN = "test-only-token-00000000000000000000000000000000";

test.beforeEach(async ({ page }) => {
  await page.addInitScript((token) => sessionStorage.setItem("weightforge.authToken", token), TOKEN);
});

test("default workbench has no fabricated model or tensor requests", async ({ page }) => {
  const tensorRequests: string[] = [];
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/v1/models/inspect/tensor") tensorRequests.push(request.url());
  });
  await page.goto("/explorer");
  await expect(page.getByText("None Loaded", { exact: false })).toBeVisible();
  await expect(page.getByText("wf-sample-model")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "layers.0.weight" })).toHaveCount(0);
  expect(tensorRequests).toEqual([]);
});

test("toy execution requires opt-in and shows measured demo results", async ({ page }) => {
  let calls = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname.startsWith("/api/v1/activations/")) calls++;
  });
  await page.goto("/activations");
  await expect(page.getByRole("heading", { name: "Activation toy demo" })).toBeVisible();
  expect(calls).toBe(0);
  await expect(page.getByRole("button", { name: "Trace toy", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Enable toy demo" }).click();
  await page.getByRole("button", { name: "Trace toy", exact: true }).click();
  await expect(page.getByTestId("toy-trace")).toContainText("Measured toy block output");
  await expect(page.getByTestId("toy-trace")).toContainText("layers.0");
  await page.getByRole("button", { name: "Ablate toy", exact: true }).click();
  await expect(page.getByTestId("toy-ablation")).toContainText("These values describe this toy network only.");
  await page.screenshot({ path: "test-results/toy-demo.png" });
});

test("legacy benchmark gates and catalog registration stay unavailable", async ({ page }) => {
  await page.goto("/benchmarks");
  await expect(page.getByRole("heading", { name: "Dataset registry" })).toBeVisible();
  await expect(page.getByText("Benchmark execution still returns 501.", { exact: false })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run evaluation", exact: true })).toBeDisabled();
  await page.getByRole("link", { name: "Catalog", exact: true }).click();
  await expect(page.getByRole("note")).toContainText("Legacy catalog metadata is unverified");
  await expect(page.getByRole("button", { name: "Register to Catalog", exact: true })).toHaveCount(0);
});
