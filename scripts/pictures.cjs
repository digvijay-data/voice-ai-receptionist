// Pictures for the README. Without an address only the diagram is drawn.
//   cp -r receptionist/web site && cp -r docs/demo site/demo && python -m http.server 8300 -d site
//   node scripts/pictures.cjs http://localhost:8300
const { chromium } = require("playwright");
const path = require("path");
(async () => {
  const site = process.argv[2], out = path.join(__dirname, "../docs");
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
  const open = async (width, height, scale = 2) => (await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale })).newPage();
  let page = await open(1280, 600);
  await page.goto(`file://${path.join(out, "architecture.html")}`);
  await page.locator(".wrap").screenshot({ path: `${out}/architecture.png` });
  if (!site) return browser.close();
  page = await open(1440, 1000);
  await page.goto(site);
  await page.waitForSelector("#recording-list button");
  await page.waitForTimeout(600);
  await page.screenshot({ path: `${out}/screenshots/dashboard.png` });
  await page.locator("#recording-list button").first().click();
  await page.waitForTimeout(45000);
  await page.screenshot({ path: `${out}/screenshots/call.png` });
  page = await open(390, 844);
  await page.goto(site);
  await page.waitForTimeout(1200);
  await page.screenshot({ path: `${out}/screenshots/mobile.png` });
  await browser.close();
})();
