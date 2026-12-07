import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  base: '/assets/',
  plugins: [vue()],
  build: {
    outDir: '../src/ai_system/static',
    assetsDir: '.',
    emptyOutDir: true,
    modulePreload: false,
    license: { fileName: 'licenses.md' },
  },
})
