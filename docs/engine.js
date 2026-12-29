// Runs the trained models in the browser. tests/check_web.mjs checks that the answers match Python.
const sigmoid = x => 1 / (1 + Math.exp(-x))
const logit = p => { p = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(p / (1 - p)) }
const missing = v => v === null || v === undefined || Number.isNaN(v)

function boosted(trees, x) {
  let sum = 0
  for (let t of trees) {
    while (typeof t !== 'number') { const v = x[t[0]]; t = (missing(v) ? t[2] : v <= t[1]) ? t[3] : t[4] }
    sum += t
  }
  return sum
}

function cat(m, x) {
  let sum = 0
  for (const [splits, leaves] of m.trees) {
    let i = 0
    splits.forEach(([f, border], k) => { if (!missing(x[f]) && Math.fround(x[f]) > border) i |= 1 << k })
    sum += leaves[i]
  }
  return sum * m.scale + m.bias
}

export class Engine {
  constructor(model) { this.m = model }

  // chance that the river reaches `limit` within 12 hours; features as in features.py
  chance(features, level, limit, scale) {
    if (missing(limit)) return null
    if (level >= limit) return 1
    const metres = limit - level, to = metres / scale
    const f = { ...features, to_level: to, to_level_m: metres, log_to_level: Math.log(Math.max(to, .01)) }
    for (const lag of [1, 3, 6]) f[`hours_${lag}`] = missing(f[`d${lag}`]) ? null : Math.min(to / Math.max(f[`d${lag}`] / lag, 1e-3), 100)
    const x = this.m.flood_features.map(n => f[n]), g = this.m.logistic
    const lin = x.reduce((s, v, i) => s + ((missing(v) ? g.fill[i] : v) - g.mean[i]) / g.scale[i] * g.coef[i], g.bias)
    const parts = [lin, boosted(this.m.lightgbm, x), cat(this.m.catboost, x)].map(z => logit(sigmoid(z)))
    return sigmoid(parts.reduce((s, v, i) => s + v * this.m.stack.coef[i], this.m.stack.bias))
  }

  // level in 6, 12 and 24 hours
  ahead(features, level, scale) {
    const x = this.m.features.map(n => features[n])
    return Object.fromEntries(Object.entries(this.m.level).map(([h, trees]) => [h, level + boosted(trees, x) * scale]))
  }

  // Turn what a person types into features. `past` maps hours ago to level, for example { 3: 1.2, 6: 1.1, 24: 0.9 }.
  features(station, live, now, past, nearby, hour) {
    const n = this.m.norms[station], points = Object.entries({ 0: now, ...past }).map(([h, v]) => [+h, v]).sort((a, b) => a[0] - b[0])
    const at = h => { // straight line between the levels that were entered
      const i = Math.max(1, points.findIndex(p => p[0] >= h)), [a, va] = points[i - 1], [b, vb] = points[i]
      return va + (vb - va) * (h - a) / (b - a)
    }
    const f = { ...live, level_z: (now - n.mean) / n.std }
    for (const lag of [1, 2, 3, 6, 12, 24]) f[`d${lag}`] = (now - at(lag)) / n.scale
    const day = points.map(p => p[1])
    f.max24_minus_now = (Math.max(...day) - now) / n.scale
    f.min24_minus_now = (Math.min(...day) - now) / n.scale
    f.to_minor_flood = missing(live.to_minor_flood) ? null : live.to_minor_flood + (live.level - now) / n.scale
    f.hour_sin = Math.sin(2 * Math.PI * hour / 24); f.hour_cos = Math.cos(2 * Math.PI * hour / 24)
    if (nearby !== 'live') for (const [k, v] of Object.entries(this.m.traffic[nearby])) if (!missing(live[k])) f[k] = v
    return f
  }
}
