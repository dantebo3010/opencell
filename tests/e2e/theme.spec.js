import { test, expect } from "@playwright/test";
import { mockApi, openApp, open } from "./helpers.js";

// Read the colours that a visitor actually sees, and the WCAG contrast between them.
const readTheme = (page) =>
  page.evaluate(() => {
    const rgb = (value) => (value.match(/[\d.]+/g) || []).slice(0, 3).map(Number);
    const channel = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const luminance = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
    const pair = (selector, property) => {
      const el = document.querySelector(selector);
      return el ? rgb(getComputedStyle(el)[property]) : null;
    };
    const body = rgb(getComputedStyle(document.body).backgroundColor);
    const ink = rgb(getComputedStyle(document.body).color);
    const dark = luminance(body), light = luminance(ink);
    return {
      body, ink, bodyLuminance: dark, inkLuminance: light,
      contrast: (Math.max(dark, light) + 0.05) / (Math.min(dark, light) + 0.05),
      card: pair(".formcard", "backgroundColor"),
      input: pair(".lf input", "backgroundColor"),
      run: pair(".lf .run", "backgroundColor"),
      runInk: pair(".lf .run", "color"),
      muted: pair(".formcard > .body", "color"),
      mutedLuminance: luminance(pair(".formcard > .body", "color") || [0, 0, 0]),
    };
  });

test.describe("the Predict page follows the system theme", () => {
  test("dark system setting paints a dark page with readable text", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "dark" });
    await mockApi(page);
    await openApp(page);
    await expect(page.locator('meta[name="color-scheme"]')).toHaveAttribute("content", "light dark");
    const t = await readTheme(page);
    expect(t.bodyLuminance).toBeLessThan(0.05);
    expect(t.inkLuminance).toBeGreaterThan(0.6);
    expect(t.contrast).toBeGreaterThanOrEqual(4.5);
    expect(t.mutedLuminance).toBeGreaterThan(0.3);
    expect(t.input).not.toEqual([255, 255, 255]);
    expect(t.runInk).toEqual([255, 255, 255]);
  });

  test("light system setting keeps the light page", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "light" });
    await mockApi(page);
    await openApp(page);
    const t = await readTheme(page);
    expect(t.bodyLuminance).toBeGreaterThan(0.8);
    expect(t.inkLuminance).toBeLessThan(0.2);
    expect(t.card).toEqual([255, 255, 255]);
  });

  test("pages that have not opted in stay readable under the dark setting", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "dark" });
    await mockApi(page);
    await open(page);
    const t = await readTheme(page);
    expect(t.bodyLuminance).toBeGreaterThan(0.8);
    expect(t.inkLuminance).toBeLessThan(0.2);
    expect(t.contrast).toBeGreaterThanOrEqual(4.5);
  });
});
