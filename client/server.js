import { parseArgs } from 'node:util';
import express from 'express';
import { createProxyMiddleware } from 'http-proxy-middleware';

const { values } = parseArgs({
  options: {
    dev: { type: 'boolean' },
    demo: { type: 'boolean' },
    host: { type: 'string' },
    port: { type: 'string' },
    strictPort: { type: 'boolean' },
  },
});

const development = values.dev || values.demo;
const host = values.host ?? process.env.HOST ?? 'localhost';
const port = Number(
  values.port ?? process.env.PORT ?? (development ? 5173 : 8080),
);

const app = express();

if (values.demo) {
  const { createDemoApi } = await import('./demo/api.js');
  app.use('/api/v1', await createDemoApi());
} else {
  app.use(
    '/api/v1',
    createProxyMiddleware({
      target: process.env.API_TARGET || 'http://127.0.0.1:8000',
      pathRewrite: (_, req) => req.originalUrl,
      changeOrigin: true,
    }),
  );
}

if (development) {
  const { createServer: createViteServer } = await import('vite');
  const vite = await createViteServer({
    mode: values.demo ? 'demo' : 'development',
    server: { host, port, strictPort: values.strictPort },
    plugins: [
      {
        name: 'app-api',
        configureServer(server) {
          server.middlewares.use(app);
        },
      },
    ],
  });
  await vite.listen();
  vite.printUrls();
} else {
  app.use(express.static('dist'));
  app.listen(port, host, () => {
    console.log(`Клиент запущен на http://${host}:${port}`);
  });
}
