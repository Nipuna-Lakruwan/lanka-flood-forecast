// "Check a river": the user enters levels, the trained models answer in the browser.
import { Engine } from './engine.js'

const $ = id => document.getElementById(id)
const COLORS = { alert: '#d9a400', minor: '#e2711d', major: '#c92a2a' }
const NAMES = { alert: 'alert level', minor: 'minor flood level', major: 'major flood level' }
const metres = v => `${v.toFixed(2)} m`
const percent = p => p >= .995 ? 'over 99%' : p < .01 ? 'under 1%' : `${Math.round(p * 100)}%`
const hours = h => h < 1.5 ? 'about 1 hour' : h > 48 ? 'more than 2 days' : `about ${Math.round(h)} hours`
let data, engine, edited = false

const forecast = fetch('forecast.json', { cache: 'no-store' }).then(r => r.json())
let model // the model file is only downloaded when someone opens this screen
const load = () => model ||= fetch('model.json').then(r => { if (!r.ok) throw Error('The model could not be downloaded.'); return r.json() })

const station = () => data.stations.find(s => s.station === $('station').value)

function past(s, hours) { // latest reading at least that many hours before the last one, at most 3 hours older
  const end = Date.parse(s.time)
  const found = s.history.filter(([t, v]) => v !== null && Date.parse(t) <= end - hours * 36e5 && Date.parse(t) >= end - (hours + 3) * 36e5).pop()
  return found ? found[1] : s.level_m
}

function fill() {
  const s = station()
  $('now').value = s.level_m.toFixed(2)
  for (const h of [3, 6, 24]) $(`h${h}`).value = past(s, h).toFixed(2)
  $('nearby').value = 'live'
  edited = false
  predict()
}

function storm() { // an example: the river has climbed most of the way to its first level that is still above it
  const s = station(), next = Object.values(s.thresholds_m).filter(v => v !== null && v > s.level_m).sort((a, b) => a - b)[0]
  if (!next) return
  const gap = next - s.level_m
  $('h24').value = s.level_m.toFixed(2)
  $('h6').value = (s.level_m + gap * .25).toFixed(2)
  $('h3').value = (s.level_m + gap * .5).toFixed(2)
  $('now').value = (s.level_m + gap * .8).toFixed(2)
  $('nearby').value = 'fast'
  edited = true
  predict()
}

function predict() {
  const s = station(), v = Object.fromEntries(['now', 'h3', 'h6', 'h24'].map(k => [k, parseFloat($(k).value)]))
  $('err').textContent = ''
  if (Object.values(v).some(Number.isNaN)) { $('err').textContent = 'Please fill in all four water levels.'; return }
  if (Object.values(v).some(x => x < -10 || x > 40)) { $('err').textContent = 'Water levels should be between -10 and 40 metres.'; return }
  const live = { ...s.features, level: s.level_m }, scale = engine.m.norms[s.station].scale
  const hour = new Date(Date.parse(s.time) + 5.5 * 36e5).getUTCHours()
  const f = edited ? engine.features(s.station, live, v.now, { 3: v.h3, 6: v.h6, 24: v.h24 }, $('nearby').value, hour) : live
  const ahead = engine.ahead(f, v.now, scale)
  const chance = Object.fromEntries(Object.entries(s.thresholds_m).map(([k, lim]) => [k, engine.chance(f, v.now, lim, scale)]))
  show(s, v, ahead, chance)
}

function show(s, v, ahead, chance) {
  const known = ['alert', 'minor', 'major'].filter(k => chance[k] !== null)
  const reached = known.filter(k => chance[k] === 1).pop(), next = known.find(k => chance[k] < 1)
  const warned = known.filter(k => chance[k] < 1 && chance[k] >= data.cutoff).pop()
  const speed = (v.now - v.h3) / 3, box = $('answer')
  box.replaceChildren()
  const add = (tag, text, cls) => { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; box.append(e); return e }
  const badge = add('span', warned ? `Warning: ${known.filter(k => chance[k] < 1).length > 1 && warned !== next ? 'up to ' : ''}${NAMES[warned]}` : reached ? `Already above ${NAMES[reached]}` : 'No warning', 'badge')
  badge.style.background = warned ? COLORS[warned] : reached ? COLORS[reached] : '#2f9e6b'
  add('p', next ? `${percent(chance[next])} chance that ${s.station} reaches its ${NAMES[next]} within 12 hours` : known.length ? `${s.station} is above its highest published level` : `${s.station} has no published flood levels`, 'big')
  if (next) {
    const gap = s.thresholds_m[next] - v.now
    add('p', speed > .005 ? `It is ${metres(gap)} below that level. At the speed of the last 3 hours it would get there in ${hours(gap / speed)}.`
      : `It is ${metres(gap)} below that level and not rising.`, 'hint')
  }
  add('h3', 'Chance of reaching each level in 12 hours')
  for (const k of known) {
    const row = add('div', '', 'bar'), name = document.createElement('span'), track = document.createElement('div'), fillBar = document.createElement('i'), b = document.createElement('b')
    name.textContent = `${k[0].toUpperCase()}${k.slice(1)} ${metres(s.thresholds_m[k])}`; track.className = 'track'
    fillBar.style.cssText = `width:${chance[k] * 100}%;background:${COLORS[k]}`; b.textContent = chance[k] === 1 ? 'reached' : percent(chance[k])
    track.append(fillBar); row.append(name, track, b)
  }
  add('h3', 'Forecast water level')
  box.insertAdjacentHTML('beforeend', chart(s, v, ahead))
  add('p', 'Research prototype. For real warnings, follow the Disaster Management Centre.', 'hint')
}

function chart(s, v, ahead) {
  const W = 560, H = 210, pts = [[-24, v.h24], [-6, v.h6], [-3, v.h3], [0, v.now]], next = [[0, v.now], ...Object.entries(ahead).map(([h, y]) => [parseInt(h), y])]
  const values = [...pts, ...next].map(p => p[1]), top0 = Math.max(...values), low = Math.min(...values)
  const lines = Object.entries(s.thresholds_m).filter(([, y]) => y !== null && y < top0 + Math.max(1.5, (top0 - low) * 1.5))
  const top = Math.max(top0, ...lines.map(l => l[1])), pad = (top - low || .2) * .14, X = h => 46 + (h + 24) / 48 * (W - 66), Y = y => H - 28 - (y - low + pad) / (top - low + 2 * pad) * (H - 44)
  const path = p => p.map(([h, y], i) => `${i ? 'L' : 'M'}${X(h).toFixed(1)} ${Y(y).toFixed(1)}`).join('')
  const text = (x, y, t, a = 'middle', c = 'var(--ink-2)') => `<text x="${x}" y="${y}" text-anchor="${a}" font-size="13" fill="${c}" stroke="var(--surface)" stroke-width="4" paint-order="stroke">${t}</text>`
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Entered levels and forecast">
    ${lines.map(([k, y]) => `<line x1="46" x2="${W - 20}" y1="${Y(y)}" y2="${Y(y)}" stroke="${COLORS[k]}" stroke-width="1.5" stroke-dasharray="5 4"/>${text(50, Y(y) - 4, k, 'start')}`).join('')}
    <line x1="${X(0)}" x2="${X(0)}" y1="10" y2="${H - 28}" stroke="var(--rule)"/>
    <path d="${path(pts)}" fill="none" stroke="var(--accent)" stroke-width="3"/><path d="${path(next)}" fill="none" stroke="var(--accent)" stroke-width="3" stroke-dasharray="6 5"/>
    ${next.map(([h, y]) => `<circle cx="${X(h)}" cy="${Y(y)}" r="4.5" fill="var(--accent)"/>${text(X(h), Y(y) - 10, y.toFixed(2), 'middle', 'var(--ink)')}`).join('')}
    ${[[-24, '24 h ago'], [0, 'now'], [6, '6 h'], [12, '12 h'], [24, '24 h']].map(([h, t]) => text(X(h), H - 8, t, h === 24 ? 'end' : h === -24 ? 'start' : 'middle')).join('')}</svg>`
}

function tab(check) {
  $('live').hidden = check; $('check').hidden = !check
  $('tab-map').setAttribute('aria-selected', !check); $('tab-check').setAttribute('aria-selected', check)
  if (!check) window.floodMap?.invalidateSize()
  if (check && !engine) load().then(m => { engine = new Engine(m); fill() }).catch(e => { model = null; $('answer').textContent = e.message + ' Please try again.' })
}

forecast.then(d => {
  data = d
  for (const s of d.stations) $('station').add(new Option(`${s.station} (${s.river})`, s.station))
  const wet = [...d.stations].sort((a, b) => Math.max(...Object.values(b.chance_12h)) - Math.max(...Object.values(a.chance_12h)))[0]
  $('station').value = wet.station
  $('tab-map').onclick = () => tab(false); $('tab-check').onclick = () => tab(true)
  $('station').onchange = fill; $('reset').onclick = fill; $('storm').onclick = storm
  for (const id of ['now', 'h3', 'h6', 'h24', 'nearby']) $(id).oninput = () => { edited = true }
  $('form').onsubmit = e => { e.preventDefault(); predict(); if (innerWidth <= 760 && !$('err').textContent) $('answer').scrollIntoView({ block: 'start' }) }
  if (location.hash === '#check') tab(true)
})
