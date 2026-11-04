import { expect, test } from "@playwright/test";

const TOKEN = "test-only-token-00000000000000000000000000000000";
const TOKEN_KEY = "weightforge.authToken";

test("connects to the real API, persists for this tab, and disconnects", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (request) => {
    if (new URL(request.url()).pathname.startsWith("/api/v1/")) requests.push(request.url());
  });
  await page.goto("/catalog");
  await expect(page.getByRole("heading", { name: "Connect to WeightForge" })).toBeVisible();
  expect(requests).toEqual([]);
  await expect(page.getByLabel("Engine token")).toHaveAttribute("type", "password");
  await page.getByLabel("Engine token").fill("wrong-token");
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("valid bearer token");
  expect(await page.evaluate((key) => sessionStorage.getItem(key), TOKEN_KEY)).toBeNull();

  await page.getByLabel("Engine token").fill(TOKEN);
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByRole("button", { name: "Disconnect" })).toBeVisible();
  await expect(page.getByText("Engine unreachable:", { exact: false })).toHaveCount(0);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), TOKEN_KEY)).toBe(TOKEN);
  await page.reload();
  await expect(page.getByRole("button", { name: "Disconnect" })).toBeVisible();

  await page.getByRole("button", { name: "Disconnect" }).click();
  await expect(page.getByRole("heading", { name: "Connect to WeightForge" })).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), TOKEN_KEY)).toBeNull();
  await page.screenshot({ path: "test-results/token-prompt.png" });
});

test("an expired saved token returns to the connection form", async ({ page }) => {
  await page.addInitScript(({ key }) => sessionStorage.setItem(key, "expired-token"), { key: TOKEN_KEY });
  await page.goto("/catalog");
  await expect(page.getByRole("heading", { name: "Connect to WeightForge" })).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), TOKEN_KEY)).toBeNull();
});

test("shows a connection failure without retaining the submitted token", async ({ page }) => {
  await page.route("**/api/v1/system/resources", (route) => route.abort());
  await page.goto("/");
  await page.getByLabel("Engine token").fill(TOKEN);
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page.getByRole("button", { name: "Connect", exact: true })).toBeEnabled();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), TOKEN_KEY)).toBeNull();
});
