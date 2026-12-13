import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import { fileURLToPath } from 'node:url'
import { defineConfig, loadEnv } from 'vite'

// The shared .env lives in the repo root, next to server/ and client/.
const ROOT_DIR = fileURLToPath(new URL('..', import.meta.url))

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // '' prefix loads every variable; only the ones named below reach the browser bundle.
  const env = loadEnv(mode, ROOT_DIR, '')

  return {
    plugins: [
      react(),
      babel({ presets: [reactCompilerPreset()] })
    ],
    define: {
      'import.meta.env.SERVER_ADDRESS': JSON.stringify(env.SERVER_ADDRESS ?? ''),
      'import.meta.env.PORT': JSON.stringify(env.PORT ?? ''),
    },
  }
})
