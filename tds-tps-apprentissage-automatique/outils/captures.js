// Captures d'écran des cellules marquées « shot-… » dans les exports HTML des notebooks exécutés.
// Usage : node captures.js <dossier_racine>
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const racine = path.resolve(process.argv[2] || '..');
const filtre = new RegExp(process.argv[3] || '^(td|tp)\\d');
const dossiers = fs.readdirSync(racine).filter(d => /^(td|tp)\d/.test(d) && filtre.test(d)).sort();

(async () => {
  const proxy = process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY } : undefined;
  const browser = await chromium.launch({ proxy });
  const ctx = await browser.newContext({ viewport: { width: 1180, height: 900 }, deviceScaleFactor: 2,
                                         ignoreHTTPSErrors: true });
  const page = await ctx.newPage();
  for (const d of dossiers) {
    const html = fs.readdirSync(path.join(racine, d)).find(f => f.endsWith('.html'));
    if (!html) continue;
    const sortie = path.join(racine, d, 'captures');
    fs.mkdirSync(sortie, { recursive: true });
    await page.goto('file://' + path.join(racine, d, html), { waitUntil: 'networkidle', timeout: 120000 });
    // attendre le rendu MathJax s'il est disponible
    await page.waitForTimeout(2500);
    await page.addStyleTag({ content: 'body{background:#fff !important} .jp-Cell{margin:0 !important}' });
    const cellules = await page.$$('[class*="celltag_shot-"]');
    let n = 0;
    for (const c of cellules) {
      const cls = await c.getAttribute('class');
      const nom = cls.split(/\s+/).find(x => x.startsWith('celltag_shot-')).replace('celltag_shot-', '');
      await c.scrollIntoViewIfNeeded();
      await c.screenshot({ path: path.join(sortie, nom + '.png') });
      n++;
    }
    console.log(`${d}: ${n} captures`);
  }
  await browser.close();
})();
