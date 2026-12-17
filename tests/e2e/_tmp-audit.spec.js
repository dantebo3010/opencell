import { test } from "@playwright/test";
import { mockApi, openApp } from "./helpers.js";

test("audit dark computed styles", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await mockApi(page);
  await openApp(page);
  const res = await page.evaluate(() => {
    const el = [...document.querySelectorAll("b")].find((x) => x.textContent.trim() === "Gene knockdown");
    let p = el, chain = [];
    while (p && chain.length < 8) { chain.push(p.tagName + "." + [...p.classList].join(".")); p = p.parentElement; }
    return { chain, color: el && getComputedStyle(el).color, appVar: getComputedStyle(document.querySelector(".app")).getPropertyValue("--bg"), appBg: getComputedStyle(document.querySelector(".app")).backgroundColor };
  });
  console.log(JSON.stringify(res, null, 2));
});
