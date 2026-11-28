// usage: node render.js page.html outdir seconds [fps]
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [html, out, secs, fpsArg] = process.argv.slice(2);
  const fps = Number(fpsArg || 30), n = Math.round(Number(secs) * fps);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  await p.goto('file://' + path.resolve(html));
  await p.evaluate(() => document.fonts.ready);
  await p.evaluate(() => Promise.all([...document.images].map(i => i.complete ? 1 : new Promise(r => { i.onload = r; i.onerror = r; }))));
  for (let f = 0; f < n; f++) {
    await p.evaluate((t) => window.render(t), f / fps);
    await p.screenshot({ path: `${out}/${String(f).padStart(4, '0')}.png` });
  }
  await b.close();
})();
