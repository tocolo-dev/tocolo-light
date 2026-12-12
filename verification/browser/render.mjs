// Load only the staged files. Wait for the consumer to finish, including any
// real timers and streaming decompression that run after the load event.
import { chromium } from "playwright-core";

const [executablePath, url] = process.argv.slice(2);
const browser = await chromium.launch({
  executablePath,
  chromiumSandbox: true,
  args: ["--allow-file-access-from-files", "--disable-background-networking"],
});
try {
  const page = await browser.newPage({viewport: {width: 375, height: 812}, offline: true});
  const problems = [];
  page.on("pageerror", error => problems.push(error.message));
  page.on("request", req => {
    if (/^https?:/.test(req.url())) problems.push("Unexpected network request " + req.url());
  });
  await page.goto(url);
  const result = await page.waitForFunction(() => {
    const text = document.querySelector("output#result")?.textContent;
    return text && text !== "pending" && text;
  });
  if (problems.length) throw Error(problems.join("\n"));
  console.log(await result.jsonValue());
} finally {
  await browser.close();
}
