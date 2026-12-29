// Compare the browser engine with Python: python tests/web_cases.py && node tests/check_web.mjs
import { readFileSync } from 'node:fs'
import { Engine } from '../docs/engine.js'
const read = f => JSON.parse(readFileSync(new URL(f, import.meta.url)))
const e = new Engine(read('../docs/model.json')), cases = read('../data/processed/web_cases.json')
let chance = 0, level = 0
for (const c of cases) {
  chance = Math.max(chance, Math.abs(e.chance(c, c.level, c.level + c.to_level_m, c.scale) - c.chance))
  const a = e.ahead(c, c.level, c.scale)
  for (const h of ['6h', '12h', '24h']) level = Math.max(level, Math.abs(a[h] - c[h]))
}
console.log(`${cases.length} cases: largest gap in chance ${chance.toExponential(1)}, in level ${level.toExponential(1)} m`)
if (chance > 1e-4 || level > 1e-3) process.exit(1)
