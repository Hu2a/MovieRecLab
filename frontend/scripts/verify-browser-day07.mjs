// Real model HTTP/CLI and Chrome acceptance. No recommendation or chart mocks.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const output = process.argv[2];
const userId = Number(process.argv[3] ?? '1955');
const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
if (!output || !path.isAbsolute(output) || !path.relative(project, output).startsWith('..')) {
  throw new Error('Supply an absolute evidence directory outside the repository.');
}
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const page = await context.newPage();
const errors = [], steps = [];
page.on('pageerror', error => errors.push(error.message));
const api = 'http://127.0.0.1:5173/api';
const section = page.locator('#recommendations');
let health, username, loggedIn = false;
async function recommend(value = .8, extra = '', k = 10) {
  const response = await context.request.get(`${api}/recommendations?strategy=mmr&k=${k}&mmr_lambda=${value}${extra}`);
  assert.equal(response.status(), 200, await response.text());
  return response.json();
}
function verify(data, coarse = true, fine = true) {
  assert.equal(data.strategy, 'mmr');
  assert.ok(data.items.length <= 10);
  assert.equal(new Set(data.items.map(x => x.raw_id)).size, data.items.length);
  assert.equal(data.stages.some(s => s.stage === 'coarse'), coarse);
  assert.equal(data.stages.some(s => s.stage === 'fine'), fine);
  const mmr = data.stages.find(s => s.stage === 'mmr');
  assert.ok(mmr && mmr.input_count <= 80 && mmr.returned === data.items.length);
  data.items.forEach((item, index) => {
    assert.equal(item.score_type, 'mmr_objective');
    assert.equal(item.rerank.rank, index + 1);
    assert.equal(item.raw_score, item.rerank.mmr_score);
    assert.ok(Math.abs(item.raw_score - (data.mmr_lambda * item.rerank.relevance -
      (1 - data.mmr_lambda) * item.rerank.redundancy)) < 1e-12);
    assert.ok(item.sources.length > 0 && Object.keys(item.ranking_scores).length > 0);
  });
}
async function parity(data, value, extra = []) {
  const result = JSON.parse(execFileSync(path.join(project, 'backend/.venv/Scripts/python.exe'), [
    '-m', 'moviereclab.cli', 'recommend', '--strategy', 'mmr', '--mmr-lambda', String(value),
    '--config', path.join(project, 'configs', health.dataset_id === 'ml-1m' ? 'base.yaml' : 'small.local.yaml'),
    '--prepare-run', health.prepare_run, '--model-run', health.model_run,
    '--itemcf-model-run', health.itemcf_model_run, '--mf-model-run', health.mf_model_run,
    '--ranking-model-run', health.ranking_model_run, '--user-id', String(userId), '--k', '10', ...extra,
  ], { cwd: path.join(project, 'backend'), encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 }));
  assert.deepEqual(result.items, data.items);
}
async function waitMmr(value) {
  await expect(section.locator('.movie-card').first()).toBeVisible();
  await expect(section.locator('.stage-trace')).toContainText(`本次 MMR λ=${value}`);
}
try {
  await expect.poll(async () => {
    try {
      const response = await context.request.get(`${api}/health`, { timeout: 3000 });
      return response.ok() && (await response.json()).ranking_status === 'loaded';
    } catch { return false; }
  }, { timeout: 90000, intervals: [1000] }).toBe(true);
  health = await (await context.request.get(`${api}/health`)).json();
  for (const key of ['model_status', 'itemcf_status', 'mf_status', 'ranking_status']) {
    assert.equal(health[key], 'loaded');
  }
  assert.equal((await context.request.get(`${api}/admin/experiments?run_id=bad`)).status(), 401);
  await page.goto('http://127.0.0.1:5173');
  await page.locator('#catalog .movie-card').first().waitFor();
  await page.getByLabel('推荐策略', { exact: true }).selectOption('mmr');
  verify(await recommend());
  steps.push('all frozen models loaded; actual cold-profile MMR response');

  username = `day07qa_${Date.now()}`;
  await page.getByLabel('用户名', { exact: true }).fill(username);
  await page.getByLabel('密码', { exact: true }).fill(`qa-password-${Date.now()}`);
  await page.getByRole('button', { name: '注册并登录', exact: true }).click();
  await page.getByRole('heading', { name: `你好，${username}` }).waitFor();
  loggedIn = true;
  await page.getByLabel('MovieLens 历史用户 ID', { exact: true }).fill(String(userId));
  await page.getByRole('button', { name: '绑定画像', exact: true }).click();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  const full = await recommend();
  verify(full);
  assert.equal(full.items.length, 10);
  await parity(full, .8);
  await section.locator('.stage-trace > summary').click();
  await waitMmr(.8);
  await expect(section.locator('.movie-card').first()).toContainText(full.items[0].title);
  await expect(section.locator('.stage-trace')).toContainText('mmr / genre_cosine_percentile_rank');
  await page.screenshot({ path: path.join(output, 'desktop-mmr.png'), fullPage: true });
  await section.locator('.movie-card').first().click();
  await expect(page.getByRole('dialog')).toContainText('最大类型相似度');
  await page.screenshot({ path: path.join(output, 'mmr-detail.png') });
  await page.getByRole('button', { name: '关闭详情' }).click();

  const ranking = await (await context.request.get(`${api}/recommendations?strategy=ranking&k=10`)).json();
  const unchanged = await recommend(1);
  verify(unchanged);
  assert.deepEqual(unchanged.items.map(x => x.raw_id), ranking.items.map(x => x.raw_id));
  for (const [index, item] of unchanged.items.entries()) {
    assert.deepEqual(item.source_scores, ranking.items[index].source_scores);
    assert.deepEqual(item.source_ranks, ranking.items[index].source_ranks);
    assert.deepEqual(item.evidence, ranking.items[index].evidence);
  }
  await parity(unchanged, 1);
  const top20 = await recommend(.8, '', 20);
  assert.deepEqual(top20.items.slice(0, 10), full.items);
  await page.locator('#mmr-lambda').fill('0.2');
  await waitMmr(.2);
  const diverse = await recommend(.2);
  verify(diverse);
  await parity(diverse, .2);
  await expect(section.locator('.movie-card').first()).toContainText(diverse.items[0].title);
  steps.push('ordinary QA login/binding; all item fields CLI/HTTP identical; lambda1 restores ranking; Top10 prefix of Top20; real slider .2 and detailed explanation');

  await page.getByLabel('LR 粗排', { exact: true }).uncheck();
  const fine = await recommend(.2, '&coarse_enabled=false');
  verify(fine, false, true);
  await parity(fine, .2, ['--disable-coarse']);
  await page.getByLabel('LR 粗排', { exact: true }).check();
  await page.getByLabel('LightGBM 精排', { exact: true }).uncheck();
  const coarse = await recommend(.2, '&fine_enabled=false');
  verify(coarse, true, false);
  await parity(coarse, .2, ['--disable-fine']);
  assert.ok(coarse.stages.some(s => s.stage === 'rerank_pool' && s.returned <= 80));
  await page.getByLabel('LightGBM 精排', { exact: true }).check();
  await page.getByLabel('电影类型', { exact: true }).selectOption('Drama');
  const filtered = await recommend(.2, '&genres=Drama');
  verify(filtered);
  assert.ok(filtered.items.every(x => x.genres.includes('Drama')));
  await parity(filtered, .2, ['--genres', 'Drama']);
  await page.getByLabel('电影类型', { exact: true }).selectOption('');
  for (const value of ['-1', '1.1', 'nan', 'inf', 'abc']) {
    assert.equal((await context.request.get(`${api}/recommendations?strategy=mmr&mmr_lambda=${value}`)).status(), 422);
  }
  assert.equal((await context.request.get(`${api}/admin/experiments?run_id=bad`)).status(), 403);
  const empty = await recommend(.2, '&genres=NoSuchGenre');
  assert.deepEqual(empty.items, []);
  assert.ok(empty.shortfall_reason);
  steps.push('both ranking stage ablations keep <=80 MMR pool; Drama filter; invalid lambda422; admin403; empty legal response');

  await page.reload();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  await page.getByLabel('推荐策略', { exact: true }).selectOption('mmr');
  await section.locator('.stage-trace > summary').click();
  await waitMmr(.8);
  await page.setViewportSize({ width: 390, height: 844 });
  await section.scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(output, 'mobile-mmr.png'), fullPage: true });
  const dimensions = await page.evaluate(() => ({ width: innerWidth, scroll: document.documentElement.scrollWidth }));
  assert.ok(dimensions.scroll <= dimensions.width, JSON.stringify(dimensions));
  assert.deepEqual(errors, []);
  steps.push('profile persists; mobile390 no overflow; zero JavaScript errors');
  await writeFile(path.join(output, 'recommendations.json'), JSON.stringify({ full, unchanged, diverse, coarse, fine, filtered }, null, 2));
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({ status: 'passed', health,
    steps, user_id: userId, raw_ids: full.items.map(x => x.raw_id), diverse_ids: diverse.items.map(x => x.raw_id),
    page_errors: errors, dimensions, qa_account: username, browser: 'Chrome headless; actual API' }, null, 2));
  console.log(JSON.stringify({ status: 'passed', steps, raw_ids: full.items.map(x => x.raw_id),
    diverse_ids: diverse.items.map(x => x.raw_id) }, null, 2));
} catch (error) {
  await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true });
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({ status: 'failed', steps,
    health, error: String(error), page_errors: errors }, null, 2));
  throw error;
} finally {
  if (loggedIn) {
    await context.request.put(`${api}/me/demo-profile`, { data: { ml_user_id: null } });
    await context.request.post(`${api}/auth/logout`);
  }
  await browser.close();
}
