// Real Chromium + real local API. No mocked movies or recommendation implementation.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const output = process.argv[2];
const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
if (!output || !path.isAbsolute(output) || !path.relative(project, output).startsWith('..')) {
  throw new Error('Supply an absolute evidence directory outside the repository.');
}
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const page = await context.newPage();
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const steps = [];
async function waitRecommendationState() {
  const health = await (await context.request.get('http://127.0.0.1:5173/api/health')).json();
  if (health.model_status === 'loaded') {
    await page.locator('#recommendations .movie-card').first().waitFor();
  } else {
    await page.locator('#recommendations [role="alert"]').waitFor();
    assert.equal(await page.locator('#recommendations .movie-card').count(), 0);
  }
}
try {
  await page.goto('http://127.0.0.1:5173');
  await page.locator('#catalog .movie-card').first().waitFor();
  assert.equal(await page.locator('#catalog .movie-card').count(), 20);
  await waitRecommendationState();
  steps.push('real catalog and explicit recommendation/model state');
  await page.screenshot({ path: path.join(output, 'desktop.png'), fullPage: true });

  await page.getByLabel('搜索电影标题').fill('Toy Story');
  await page.locator('#catalog').getByRole('button', { name: '搜索', exact: true }).click();
  await page.locator('#catalog .movie-card').filter({ hasText: 'Toy Story (1995)' }).waitFor();
  await page.locator('#catalog .movie-card').filter({ hasText: 'Toy Story (1995)' }).click();
  await page.getByRole('dialog').getByRole('heading', { name: 'Toy Story (1995)' }).waitFor();
  await page.getByRole('dialog').getByText('暂无简介', { exact: true }).waitFor();
  await page.getByRole('button', { name: '关闭详情' }).click();
  steps.push('title search and live movie detail');

  await page.getByLabel('搜索电影标题').fill('no-such-film-qa-987654321');
  await page.locator('#catalog').getByRole('button', { name: '搜索', exact: true }).click();
  await page.getByText('没有匹配的电影。试试其他关键词或重置筛选。', { exact: true }).waitFor();
  await page.getByRole('button', { name: '重置', exact: true }).click();
  await page.locator('#catalog .movie-card').first().waitFor();
  const firstTitle = await page.locator('#catalog .movie-card h3').first().textContent();
  await page.getByRole('button', { name: '下一页', exact: true }).click();
  await page.getByText('第 2 /', { exact: false }).waitFor();
  await page.locator('#catalog .movie-card').first().waitFor();
  assert.notEqual(await page.locator('#catalog .movie-card h3').first().textContent(), firstTitle);
  await page.getByLabel('电影类型').selectOption('Drama');
  await page.locator('#catalog .movie-card').first().waitFor();
  assert.ok((await page.locator('#catalog .movie-card').count()) > 0);
  steps.push('empty search, reset, pagination and genre filter');

  const username = `browserqa_${Date.now()}`;
  const password = 'local-qa-password-123';
  await page.getByLabel('用户名', { exact: true }).fill(username);
  await page.getByLabel('密码', { exact: true }).fill(password);
  await page.getByRole('button', { name: '注册并登录', exact: true }).click();
  await page.getByRole('heading', { name: `你好，${username}` }).waitFor();
  const historical = await (await context.request.get('http://127.0.0.1:5173/api/demo-users')).json();
  const demoId = historical.items.find(u => u.history_events > 0).ml_user_id;
  await page.getByLabel('MovieLens 历史用户 ID', { exact: true }).fill(String(demoId));
  await page.getByRole('button', { name: '绑定画像', exact: true }).click();
  await page.locator('.profile-banner').waitFor();
  await page.reload();
  await page.locator('.profile-banner').waitFor();
  await page.getByRole('button', { name: '退出登录', exact: true }).click();
  await page.getByRole('button', { name: '注册并登录', exact: true }).waitFor();
  await page.getByLabel('用户名', { exact: true }).fill(username);
  await page.getByLabel('密码', { exact: true }).fill(password);
  await page.getByRole('button', { name: '登录', exact: true }).click();
  await page.locator('.profile-banner').waitFor();
  await page.getByRole('button', { name: '解除画像', exact: true }).click();
  await page.locator('.profile-banner').waitFor({ state: 'detached' });
  await page.getByRole('button', { name: '退出登录', exact: true }).click();
  steps.push('UI register, login, persistent historical binding, unbind and logout');

  await context.setOffline(true);
  await page.getByLabel('搜索电影标题').fill('Toy');
  await page.locator('#catalog').getByRole('button', { name: '搜索', exact: true }).click();
  await page.locator('#catalog').getByText('连接失败，请确认本地服务已启动后重试。', { exact: true }).waitFor();
  await context.setOffline(false);
  await page.locator('#catalog').getByRole('button', { name: '重试', exact: true }).click();
  await page.locator('#catalog .movie-card').first().waitFor();
  const sessionRetry = page.locator('#account').getByRole('button', { name: '重试', exact: true });
  if (await sessionRetry.isVisible()) await sessionRetry.click();
  await page.getByRole('button', { name: '注册并登录', exact: true }).waitFor();
  const recommendationRetry = page.locator('#recommendations').getByRole('button', { name: '重试', exact: true });
  if (await recommendationRetry.isVisible()) await recommendationRetry.click();
  await waitRecommendationState();
  steps.push('offline failure and recovery retry');

  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  await page.screenshot({ path: path.join(output, 'mobile.png'), fullPage: true });
  assert.deepEqual(errors, []);
  steps.push('mobile width and zero page JavaScript exceptions');
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({
    status: 'passed', browser: 'Chrome headless', steps, page_errors: errors,
    note: 'Checks catalog/account UI and explicit model state; no algorithm performance asserted.',
  }, null, 2));
  console.log(JSON.stringify({ status: 'passed', steps }, null, 2));
} catch (error) {
  await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true });
  await writeFile(path.join(output, 'browser-summary.json'), JSON.stringify({ status: 'failed', steps, error: String(error), page_errors: errors }, null, 2));
  throw error;
} finally { await browser.close(); }
