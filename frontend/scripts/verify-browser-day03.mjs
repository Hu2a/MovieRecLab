// Completed Day03: real Chrome + API + trained models + CLI. No recommendation mocks.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const output = process.argv[2];
const userId = Number(process.argv[3] ?? '635');
const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
if (!output || !path.isAbsolute(output) || !path.relative(project, output).startsWith('..')) {
  throw new Error('Supply an absolute evidence directory outside the repository.');
}
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const page = await context.newPage();
const errors = [];
const steps = [];
page.on('pageerror', error => errors.push(error.message));
const api = 'http://127.0.0.1:5173/api';
async function recommendations(query = 'strategy=itemcf&k=10') {
  const response = await context.request.get(`${api}/recommendations?${query}`);
  assert.equal(response.status(), 200);
  return response.json();
}
function verifyEvidence(data) {
  assert.ok(data.items.length > 0, 'Selected profile needs real ItemCF candidates');
  for (const item of data.items) {
    assert.equal(item.score_type, 'weighted_cosine_sum');
    assert.ok(item.evidence.length > 0);
    assert.ok(Math.abs(item.evidence.reduce((s, e) => s + e.contribution, 0) - item.raw_score) < 1e-9);
    for (const e of item.evidence) {
      assert.ok(Math.abs(e.similarity * e.weight - e.contribution) < 1e-12);
      assert.ok(e.seed_title);
    }
  }
}
try {
  await page.goto('http://127.0.0.1:5173');
  await page.locator('#catalog .movie-card').first().waitFor();
  const health = await (await context.request.get(`${api}/health`)).json();
  assert.equal(health.model_status, 'loaded');
  assert.equal(health.itemcf_status, 'loaded');
  assert.equal((await context.request.get(`${api}/admin/stages`)).status(), 401);
  await page.locator('#recommendations .movie-card').first().waitFor();
  await page.getByLabel('推荐策略', { exact: true }).selectOption('itemcf');
  await expect(page.locator('#recommendations')).toContainText('当前没有可用推荐');
  assert.deepEqual((await recommendations()).items, []);
  steps.push('both models loaded; anonymous ItemCF empty with no fallback');

  const username = `day03qa_${Date.now()}`;
  await page.getByLabel('用户名', { exact: true }).fill(username);
  await page.getByLabel('密码', { exact: true }).fill(`qa-password-${Date.now()}`);
  await page.getByRole('button', { name: '注册并登录', exact: true }).click();
  await page.getByRole('heading', { name: `你好，${username}` }).waitFor();
  assert.equal((await context.request.get(`${api}/admin/stages`)).status(), 403);
  await page.getByLabel('MovieLens 历史用户 ID', { exact: true }).fill(String(userId));
  await page.getByRole('button', { name: '绑定画像', exact: true }).click();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  const data = await recommendations();
  verifyEvidence(data);
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(data.items[0].title);
  const cli = JSON.parse(execFileSync(path.join(project, 'backend/.venv/Scripts/python.exe'), [
    '-m', 'moviereclab.cli', 'recommend', '--strategy', 'itemcf', '--config',
    path.join(project, 'configs', health.dataset_id === 'ml-1m' ? 'base.yaml' : 'small.local.yaml'),
    '--prepare-run', health.prepare_run, '--itemcf-model-run', health.itemcf_model_run,
    '--user-id', String(userId), '--k', '10',
  ], { cwd: path.join(project, 'backend'), encoding: 'utf8' }));
  assert.deepEqual(cli.items, data.items);
  steps.push('UI registration and binding; complete ItemCF CLI/HTTP item and evidence equality');

  await page.locator('#recommendations .stage-trace > summary').click();
  const firstRow = page.locator('#recommendations .stage-trace table').nth(1).locator('tbody tr').first();
  await firstRow.locator('summary').click();
  await expect(firstRow).toContainText(data.items[0].evidence[0].seed_title);
  await expect(firstRow).toContainText('贡献合计');
  await page.screenshot({ path: path.join(output, 'desktop-itemcf.png'), fullPage: true });
  await page.locator('#recommendations .movie-card').first().click();
  await page.getByRole('dialog').getByRole('heading', { name: '为什么推荐这部电影' }).waitFor();
  await expect(page.getByRole('dialog')).toContainText(data.items[0].evidence[0].seed_title);
  await expect(page.getByRole('dialog')).toContainText(data.items[0].raw_score.toFixed(6));
  await page.screenshot({ path: path.join(output, 'itemcf-detail.png') });
  await page.getByRole('button', { name: '关闭详情' }).click();
  steps.push('home trace and detail show real seed titles, weights, similarities and sum');

  await page.getByLabel('电影类型', { exact: true }).selectOption('Drama');
  const filtered = await recommendations('strategy=itemcf&k=10&genres=Drama');
  verifyEvidence(filtered);
  assert.ok(filtered.items.every(item => item.genres.includes('Drama')));
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(filtered.items[0].title);
  await page.getByLabel('电影类型', { exact: true }).selectOption('');
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(data.items[0].title);
  await page.getByLabel('推荐策略', { exact: true }).selectOption('popularity');
  const popular = await recommendations('strategy=popularity&k=10');
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(popular.items[0].title);
  assert.notDeepEqual(popular.items.map(m => m.raw_id), data.items.map(m => m.raw_id));
  await page.getByLabel('推荐策略', { exact: true }).selectOption('itemcf');
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(data.items[0].title);
  await page.reload();
  await expect(page.locator('.profile-banner')).toContainText(`用户 ${userId}`);
  await page.getByLabel('推荐策略', { exact: true }).selectOption('itemcf');
  await expect(page.locator('#recommendations .movie-card').first()).toContainText(data.items[0].title);
  steps.push('genre filtering, strategy switch and bound profile persistence');

  await page.locator('#recommendations .stage-trace > summary').click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.screenshot({ path: path.join(output, 'mobile.png'), fullPage: true });
  await page.getByRole('button', { name: '解除画像', exact: true }).click();
  await page.locator('.profile-banner').waitFor({ state: 'detached' });
  await expect(page.locator('#recommendations')).toContainText('当前没有可用推荐');
  assert.deepEqual((await recommendations()).items, []);
  await page.getByRole('button', { name: '退出登录', exact: true }).click();
  assert.deepEqual(errors, []);
  steps.push('mobile no page overflow; unbind returns empty; zero JavaScript exceptions');
  const summary = { status: 'passed', browser: 'Chrome headless', steps, page_errors: errors,
    dataset_id: health.dataset_id, prepare_run: health.prepare_run, model_run: health.itemcf_model_run,
    profile_user_id: userId, raw_ids: data.items.map(m => m.raw_id),
    qa_account: username, qa_account_role: 'user', qa_account_unbound_and_logged_out: true };
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify(summary, null, 2));
  await writeFile(path.join(output, 'recommendation.json'), JSON.stringify(data, null, 2));
  console.log(JSON.stringify(summary, null, 2));
} catch (error) {
  await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true });
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({
    status: 'failed', steps, error: String(error), page_errors: errors }, null, 2));
  throw error;
} finally { await browser.close(); }
