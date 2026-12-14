import { defineConfig, loadEnv } from 'vite';
import type { ViteDevServer, PreviewServer } from 'vite';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, path.resolve(import.meta.dirname, '..'), 'MOVIERECLAB_METADATA_ROOT');
  const posterRoot = path.join(process.env.MOVIERECLAB_METADATA_ROOT || env.MOVIERECLAB_METADATA_ROOT || 'F:/moviereclab/metadata', 'local-posters');
  const localPosters = (server: ViteDevServer | PreviewServer) => {
    server.middlewares.use(async (req, res, next) => {
      const url = (req.url || '').split('?')[0];
      if (!url.startsWith('/local-posters/')) return next();
      if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; return res.end(); }
      const relative = url.slice('/local-posters/'.length);
      if (relative !== 'index.json' && !/^ml-(1m|latest-small)\/[1-9][0-9]*\.jpg$/.test(relative)) {
        res.statusCode = 404; return res.end();
      }
      try {
        const content = await readFile(path.join(posterRoot, relative));
        res.setHeader('Content-Type', relative === 'index.json' ? 'application/json' : 'image/jpeg');
        res.setHeader('Cache-Control', relative === 'index.json' ? 'no-cache' : 'public, max-age=86400');
        return res.end(req.method === 'HEAD' ? undefined : content);
      } catch {
        res.statusCode = 404; return res.end();
      }
    });
  };
  return {
  plugins: [{ name: 'local-poster-cache', configureServer: localPosters, configurePreviewServer: localPosters }],
  server: { host: '127.0.0.1', port: 5173, strictPort: true,
    proxy: { '/api': { target: 'http://127.0.0.1:8000' } } },
  };
});
