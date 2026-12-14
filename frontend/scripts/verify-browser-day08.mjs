// Run after learner completion against real loaded models. No response/model mocks.
// One deliberately aborted write checks optimistic rollback and same-key retry.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const output = process.argv[2];
const historicalId = Number(process.argv[3] ?? '1955');
const base = process.argv[4] ?? 'http://127.0.0.1:5173';
const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
if (!output || !path.isAbsolute(output) || !path.relative(project, output).startsWith('..')) {
  throw new Error('Supply an absolute evidence directory outside the repository.');
}
if (!Number.isSafeInteger(historicalId) || historicalId <= 0) throw new Error('Invalid historical user');
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const ca = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const cb = await browser.newContext();
const page = await ca.newPage();
const errors = [], steps = [];
page.on('pageerror', e => errors.push(e.message));
const suffix = Date.now().toString(36);
let movie, before, after, health;
async function json(context, endpoint, options) {
  const response = options ? await context.request.post(`${base}/api${endpoint}`, options)
    : await context.request.get(`${base}/api${endpoint}`);
  assert.equal(response.status(), 200, await response.text());
  return response.json();
}
async function bind(context, id) {
  const response = await context.request.put(`${base}/api/me/demo-profile`, { data: { ml_user_id: id } });
  assert.equal(response.status(), 200, await response.text());
}
async function profile(context = ca) { return json(context, '/me/profile'); }
async function state(context = ca) { return json(context, `/me/interactions/${movie.movie_id}`); }
async function write(kind, value, key = crypto.randomUUID(), extra = {}) {
  return json(ca, '/interactions', { data: {
    movie_id: movie.movie_id, kind, value, idempotency_key: key, ...extra,
  } });
}
try {
  await expect.poll(async () => {
    try { return (await json(ca, '/health')).ranking_status; } catch { return 'waiting'; }
  }, { timeout: 90000 }).toBe('loaded');
  health = await json(ca, '/health');
  for (const key of ['model_status', 'itemcf_status', 'mf_status', 'ranking_status']) assert.equal(health[key], 'loaded');
  assert.equal((await ca.request.post(`${base}/api/interactions`, { data: {
    movie_id: 1, kind: 'like', value: true, idempotency_key: 'anonymous',
  } })).status(), 401);
  for (const [context, name] of [[ca, `d08a_${suffix}`], [cb, `d08b_${suffix}`]]) {
    const credentials = { username: name, password: `qa-${crypto.randomUUID()}` };
    assert.equal((await context.request.post(`${base}/api/auth/register`, { data: credentials })).status(), 201);
    await json(context, '/auth/login', { data: credentials });
    await bind(context, historicalId);
  }
  const originalB = await profile(cb);
  before = await json(ca, '/recommendations?strategy=mmr&k=10&mmr_lambda=0.8');
  movie = before.items[0]; assert.ok(movie, 'Use a historical user with available recommendations');
  await page.goto(`${base}/?strategy=mmr#recommendations`);
  await expect(page.locator('#recommendations .movie-card').first()).toBeVisible();
  await page.locator('#recommendations .movie-card').filter({ hasText: movie.title }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  const controls = page.locator('.interaction-controls');
  await controls.getByRole('button', { name: '收藏', exact: true }).click();
  await expect(controls.getByRole('button', { name: '取消收藏', exact: true })).toBeVisible();
  await expect.poll(async () => (await state()).state.favorited).toBe(true);
  after = await json(ca, '/recommendations?strategy=mmr&k=10&mmr_lambda=0.8');
  assert.equal(before.model_version, after.model_version);
  assert.equal(after.profile_version, before.profile_version + 1);
  assert.ok(!after.items.some(i => i.raw_id === movie.raw_id));
  const favorite = await profile();
  assert.ok(favorite.seen_ids.includes(movie.raw_id));
  assert.equal(favorite.seeds.find(s => s.movie_id === movie.raw_id)?.weight, 1.5);
  assert.deepEqual(await profile(cb), originalB);
  steps.push('UI favorite -> own profile/seen/seeds/recommendation; second account unchanged');

  await controls.getByLabel('我的评分', { exact: true }).selectOption('1');
  await expect.poll(async () => (await state()).state.rating).toBe(1);
  assert.ok(!(await profile()).seeds.some(s => s.movie_id === movie.raw_id));
  await controls.getByLabel('我的评分', { exact: true }).selectOption('');
  await expect.poll(async () => (await state()).state.rating).toBe(null);
  assert.equal((await profile()).seeds.find(s => s.movie_id === movie.raw_id)?.weight, 1.5);
  await page.reload();
  await page.locator('#profile .profile-movies button').filter({ hasText: movie.title }).click();
  await expect(controls.getByRole('button', { name: '取消收藏', exact: true })).toBeVisible();
  steps.push('Low rating suppresses seed; cancel rating restores favorite; reload persists');

  await page.route('**/api/interactions', async route => {
    if (route.request().postDataJSON()?.kind === 'like') {
      await route.abort('failed');
      await page.unroute('**/api/interactions');
    } else await route.continue();
  });
  await controls.getByRole('button', { name: '点赞', exact: true }).click();
  await expect(controls.getByRole('button', { name: '点赞', exact: true })).toHaveAttribute('aria-pressed', 'false');
  await expect(controls.getByRole('alert')).toContainText('失败');
  await controls.getByRole('button', { name: '重试同一操作' }).click();
  await expect(controls.getByRole('button', { name: '取消点赞', exact: true })).toBeVisible();
  await expect.poll(async () => (await state()).state.liked).toBe(true);
  await expect(controls.getByRole('button', { name: '取消点赞', exact: true })).toBeEnabled();
  steps.push('Aborted write rolls back optimistic UI; same payload retry succeeds');

  const version = (await state()).profile_version;
  const key = crypto.randomUUID();
  const first = await write('like', true, key, { expected_version: version });
  const replay = await write('like', true, key, { expected_version: version });
  assert.equal(first.profile_version, version); assert.equal(replay.replayed, true);
  assert.equal((await ca.request.post(`${base}/api/interactions`, { data: {
    movie_id: movie.movie_id, kind: 'like', value: false, idempotency_key: key,
  } })).status(), 409);
  await write('like', false); await write('favorite', false);
  const restored = await json(ca, '/recommendations?strategy=mmr&k=10&mmr_lambda=0.8');
  assert.deepEqual(restored.items, before.items);
  assert.equal(restored.model_version, before.model_version);
  assert.deepEqual(await profile(cb), originalB);
  steps.push('Idempotent retry/noop/conflict and independent undo restore original ranking');
  await page.getByRole('button', { name: '关闭详情' }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload(); await page.locator('#profile').waitFor();
  await expect(page.locator('#recommendations .movie-card').first()).toBeVisible({ timeout: 60000 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.screenshot({ path: path.join(output, 'mobile.png'), fullPage: true });
  assert.deepEqual(errors, []);
  await writeFile(path.join(output, 'acceptance.json'), JSON.stringify({
    status: 'success', evidence: 'real_loaded_model_browser', health, steps,
    movie, before, after, favorite, errors,
  }, null, 2));
  console.log(JSON.stringify({ status: 'success', steps, output }, null, 2));
} finally {
  for (const context of [ca, cb]) {
    await bind(context, null).catch(() => {});
    await context.request.post(`${base}/api/auth/logout`).catch(() => {});
  }
  await browser.close();
}
