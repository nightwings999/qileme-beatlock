import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // :: with IPv6-only off also accepts IPv4. 0.0.0.0 alone makes
    // a browser that dials ::1 first get connection refused.
    host: '::',
    port: 4177,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    port: 4177,
    strictPort: true,
  },
})
