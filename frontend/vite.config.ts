import {defineConfig} from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: { proxy: { '^/(health|models|jobs|batches|blind|reviews|experiments|examples)(/|\\?|$)': 'http://127.0.0.1:8000' } },
})
