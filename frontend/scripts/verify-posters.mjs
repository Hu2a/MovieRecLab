import { chromium } from '@playwright/test';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const [baseline, output] = process.argv.slice(2);
if (!baseline || !output || !path.isAbsolute(output)) throw new Error('Supply baseline JSON and external output directory');
await mkdir(output, { recursive: true });
const movies = JSON.parse(await readFile(baseline, 'utf8'));
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  const overrideResponse = await context.request.get('http://127.0.0.1:5173/local-posters/index.json');
  const overrides = overrideResponse.ok() ? await overrideResponse.json() : {};
  const results = [];
  for (let offset = 0; offset < movies.length; offset += 12) {
    results.push(...await Promise.all(movies.slice(offset, offset + 12).map(async movie => {
      const response = await context.request.get(`http://127.0.0.1:5173/api/movies/${movie.id}`);
      const data = await response.json();
      data.poster_url = overrides[`${data.dataset_id}:${data.raw_id}`]?.url || data.poster_url;
      if (!data.poster_url) return { id: movie.id, title: movie.title, ok: false, reason: 'no_poster_url' };
      const image = await context.request.get(`http://127.0.0.1:5173${data.poster_url}`);
      return { id: movie.id, title: movie.title, ok: image.ok() && (await image.body()).length > 100,
        status: image.status(), contentType: image.headers()['content-type'] };
    })));
  }
  const page = await context.newPage();
  await page.goto('http://127.0.0.1:5173/');
  await page.locator('.movie-card').first().waitFor();
  await page.locator('.movie-card').last().scrollIntoViewIfNeeded();
  await page.locator('.poster-image').evaluateAll(images => Promise.all(images.map(img => {
    img.loading = 'eager';
    return img.decode();
  })));
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(output, 'home.png'), fullPage: true });
  const rendered = await page.locator('.poster-image').evaluateAll(images => images.map(img => ({
    src: img.getAttribute('src'), width: img.naturalWidth, height: img.naturalHeight,
  })));
  await page.getByRole('textbox', { name: '搜索电影' }).fill('Costa Brava');
  await page.locator('.search-bar').getByRole('button', { name: '搜索' }).click();
  const externalPoster = page.locator('#catalog img[src="/local-posters/ml-1m/770.jpg"]');
  await externalPoster.waitFor();
  await externalPoster.evaluate(img => img.decode());
  await page.locator('#catalog').screenshot({ path: path.join(output, 'external-poster.png') });
  const summary = { checked: results.length, passed: results.filter(r => r.ok).length,
    remaining: results.filter(r => !r.ok), rendered, externalPosterDecoded: true,
    browser: 'Chrome headless, actual local backend' };
  await writeFile(path.join(output, 'verification.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({ checked: summary.checked, passed: summary.passed, remaining: summary.remaining.length, rendered: rendered.length }));
} finally {
  await browser.close();
}
