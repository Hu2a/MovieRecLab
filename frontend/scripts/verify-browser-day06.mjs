// Real trained ranking models, actual Chrome and CLI/API parity; no recommendation mocks.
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
async function recommend(extra = '') {
  const response = await context.request.get(`${api}/recommendations?strategy=ranking&k=10${extra}`);
  assert.equal(response.status(), 200, await response.text());
  return response.json();
}
function verify(data, coarse, fine) {
  assert.equal(data.strategy, 'ranking');
  assert.equal(data.items.length, 10);
  assert.equal(data.stages.some(s => s.stage === 'coarse'), coarse);
  assert.equal(data.stages.some(s => s.stage === 'fine'), fine);
  assert.equal(data.stages.some(s => s.stage === 'mmr'), false);
  for (const stage of data.stages.filter(s => ['coarse', 'fine'].includes(s.stage))) {
    assert.ok(stage.returned <= stage.input_count);
    assert.ok(stage.returned <= stage.requested);
    assert.equal(stage.candidates.length, stage.returned);
  }
  for (const item of data.items) {
    assert.equal(item.score_type, `${fine ? 'fine' : 'coarse'}_sampled_preference`);
    assert.equal(item.raw_score, item.ranking_scores[fine ? 'fine' : 'coarse']);
    assert.ok(item.raw_score >= 0 && item.raw_score <= 1);
    assert.ok(Number.isFinite(item.rrf_score));
  }
  assert.equal(new Set(data.items.map(x => x.raw_id)).size, data.items.length);
}
async function parity(data, extra = []) {
  const cli = JSON.parse(execFileSync(path.join(project, 'backend/.venv/Scripts/python.exe'), [
    '-m', 'moviereclab.cli', 'recommend', '--strategy', 'ranking', '--config',
    path.join(project, 'configs', health.dataset_id === 'ml-1m' ? 'base.yaml' : 'small.local.yaml'),
    '--prepare-run', health.prepare_run, '--model-run', health.model_run,
    '--itemcf-model-run', health.itemcf_model_run, '--mf-model-run', health.mf_model_run,
    '--ranking-model-run', health.ranking_model_run, '--user-id', String(userId), '--k', '10', ...extra,
  ], { cwd: path.join(project, 'backend'), encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 }));
  assert.deepEqual(cli.items, data.items);
}
try {
  await expect.poll(async () => {
    try {
      const response = await context.request.get(`${api}/health`, { timeout: 3000 });
      return response.ok() && (await response.json()).ranking_status === 'loaded';
    } catch { return false; }
  }, { timeout: 90000, intervals: [1000], message: 'Wait for the selected ranking package to load' }).toBe(true);
  await page.goto('http://127.0.0.1:5173');
  await page.locator('#catalog .movie-card').first().waitFor();
  health = await (await context.request.get(`${api}/health`)).json();
  for (const key of ['model_status', 'itemcf_status', 'mf_status', 'ranking_status']) {
    assert.equal(health[key], 'loaded');
  }
  await page.getByLabel('推荐策略', { exact: true }).selectOption('ranking');
  const anonymous = await recommend();
  verify(anonymous, true, true);
  steps.push('all models loaded; anonymous ranking uses actual cold-profile features');

  username = `day06qa_${Date.now()}`;
  await page.getByLabel('用户名', { exact: true }).fill(username);
  await page.getByLabel('密码', { exact: true }).fill(`qa-password-${Date.now()}`);
  await page.getByRole('button', { name: '注册并登录', exact: true }).click();
  await page.getByRole('heading', { name: `你好，${username}` }).waitFor();
  loggedIn = true;
  await page.getByLabel('MovieLens 历史用户 ID', { exact: true }).fill(String(userId));
  await page.getByRole('button', { name: '绑定画像', exact: true }).click();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  const full = await recommend();
  verify(full, true, true);
  await parity(full);
  await expect(section.locator('.movie-card').first()).toContainText(full.items[0].title);
  await section.locator('.stage-trace > summary').click();
  await expect(section.locator('.stage-trace')).toContainText('阶段耗时 ms');
  await expect(section.getByText('coarse 保留候选与分数', { exact: true })).toBeVisible();
  await expect(section.getByText('fine 保留候选与分数', { exact: true })).toBeVisible();
  await section.locator('.stage-trace table').nth(1).locator('tbody tr').first().locator('summary').click();
  await expect(section.locator('.contributions').first()).toContainText('采样偏好分（非 CTR）');
  await page.screenshot({ path: path.join(output, 'desktop-ranking.png'), fullPage: true });
  await section.locator('.movie-card').first().click();
  await expect(page.getByRole('dialog')).toContainText('采样偏好分（非 CTR）');
  await page.screenshot({ path: path.join(output, 'ranking-detail.png') });
  await page.getByRole('button', { name: '关闭详情' }).click();
  steps.push('UI login and binding; full model CLI/HTTP items identical; stages, scores and detail visible');

  await page.getByLabel('LR 粗排', { exact: true }).uncheck();
  const fine = await recommend('&coarse_enabled=false');
  verify(fine, false, true);
  await parity(fine, ['--disable-coarse']);
  await expect(section.locator('.movie-card').first()).toContainText(fine.items[0].title);
  assert.equal(fine.stages.find(s => s.stage === 'fine').input_count,
    full.stages.find(s => s.stage === 'coarse').input_count);
  await page.getByLabel('LR 粗排', { exact: true }).check();
  await page.getByLabel('LightGBM 精排', { exact: true }).uncheck();
  const coarse = await recommend('&fine_enabled=false');
  verify(coarse, true, false);
  await parity(coarse, ['--disable-fine']);
  await expect(section.locator('.movie-card').first()).toContainText(coarse.items[0].title);
  await page.getByLabel('LightGBM 精排', { exact: true }).check();
  assert.equal((await context.request.get(`${api}/recommendations?strategy=ranking&coarse_enabled=false&fine_enabled=false`)).status(), 422);
  steps.push('coarse/fine switches preserve same frozen model; CLI/API parity in all three modes');

  await page.getByLabel('电影类型', { exact: true }).selectOption('Drama');
  const filtered = await recommend('&genres=Drama');
  verify(filtered, true, true);
  assert.ok(filtered.items.every(item => item.genres.includes('Drama')));
  await parity(filtered, ['--genres', 'Drama']);
  await expect(section.locator('.movie-card').first()).toContainText(filtered.items[0].title);
  await page.getByLabel('电影类型', { exact: true }).selectOption('');
  await expect(section.locator('.movie-card').first()).toContainText(full.items[0].title);
  await page.reload();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  await page.getByLabel('推荐策略', { exact: true }).selectOption('ranking');
  await expect(section.locator('.movie-card').first()).toContainText(full.items[0].title);
  steps.push('genre filtering and bound profile persistence after reload');

  await section.locator('.stage-trace > summary').click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  const dimensions = await page.evaluate(() => ({ width: innerWidth, scroll: document.documentElement.scrollWidth }));
  await page.screenshot({ path: path.join(output, 'mobile-viewport.png') });
  await page.screenshot({ path: path.join(output, 'mobile-ranking.png'), fullPage: true });
  assert.ok(dimensions.scroll <= dimensions.width, JSON.stringify(dimensions));
  assert.deepEqual(errors, []);
  steps.push('390px mobile has no page overflow; zero JavaScript errors');
  await writeFile(path.join(output, 'recommendation.json'), JSON.stringify(full, null, 2));
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({ status: 'passed', steps,
    health, user_id: userId, raw_ids: full.items.map(x => x.raw_id), page_errors: errors,
    qa_account: username, browser: 'Chrome headless' }, null, 2));
  console.log(JSON.stringify({ status: 'passed', steps, raw_ids: full.items.map(x => x.raw_id) }, null, 2));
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
