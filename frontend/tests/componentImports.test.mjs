import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

import { parse } from '@vue/compiler-sfc'

// Registered by Vue or vue-router, so they need no import.
const GLOBAL = new Set([
  'RouterView', 'RouterLink', 'Transition', 'TransitionGroup', 'KeepAlive', 'Teleport', 'Suspense'
])

const vueFiles = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
  const path = join(dir, entry.name)
  if (entry.isDirectory()) return vueFiles(path)
  return entry.name.endsWith('.vue') ? [path] : []
})

// vite build does not catch this: an unbound tag only warns at runtime and
// renders nothing.
test('every component a template renders is bound in its script', () => {
  const missing = []
  for (const file of vueFiles(fileURLToPath(new URL('../src', import.meta.url)))) {
    const { descriptor } = parse(readFileSync(file, 'utf8'))
    const script = (descriptor.scriptSetup || descriptor.script)?.content || ''
    const template = descriptor.template?.content || ''
    for (const [, tag] of template.matchAll(/<([A-Z][A-Za-z0-9]*)[\s/>]/g)) {
      if (!GLOBAL.has(tag) && !new RegExp(`(import|const)\\s+${tag}\\s`).test(script)) {
        missing.push(`${file}: <${tag}>`)
      }
    }
  }
  assert.deepEqual([...new Set(missing)], [])
})
