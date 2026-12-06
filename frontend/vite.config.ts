import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In dev mode, app.py starts Flask and passes its address here so that
// requests to /api and /static are proxied to it.
const apiHost = process.env.GODTIME_API_HOST ?? '127.0.0.1';
const apiPort = process.env.GODTIME_API_PORT ?? '5002';
const apiTarget = `http://${apiHost === '0.0.0.0' ? '127.0.0.1' : apiHost}:${apiPort}`;

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': apiTarget,
      '/static': apiTarget,
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (/recharts|d3-|victory-vendor|decimal\.js|internmap|lodash/.test(id)) {
              return 'charts';
            }
            // The formula typesetter is fetched only when a reader asks for the mathematics.
            if (id.includes('katex')) return 'typeset';
            return 'vendor';
          }
          return undefined;
        },
      },
    },
  },
});
