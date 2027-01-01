/* node test_colony.js: the page's own Colony (colony.js) against exact laws of the same rules, and against numbers.json.
   A  growth before the drug (plenty of food): the exact law of (growing, asleep) at growH hours from n0 founders, by the forward equation on
      every state with at most GMAX cells (uniformization; the mass beyond is printed), against N browser colonies: mean asleep, chance none
      asleep, mean living.
   B  the drug on a dish with no food: cells no longer divide, so each cell's line is on its own and its fate is a 2 x 2 matrix exponential;
      exact mean living and asleep at 1, 2, 4, 8 h and the exact chance the colony is cleared, against N browser colonies.
   E  regrowth after the wash (food-limited): the exact law of (food, asleep) 6 h after a wash that leaves 4 growing cells, by the forward equation
      on every reachable state, against N browser colonies: mean asleep, chance none asleep, mean food left.
   C  the recorded numbers (../numbers.json, switch.live): the same rates as MODEL, then the exact numbers against N browser colonies.
   D  planted faults must be caught: the drug kills sleepers too, waking twice as fast, division ignores the food, the wash brings no food.
   Pass: |z| < 4 on every true-model line, and at least one |z| > 6 (or a failed identity) for every planted fault. About a minute, < 200 MB. */
"use strict";
const fs = require("fs"), path = require("path"), P = require("./colony.js"), M = P.MODEL, LIMIT = 4, CAUGHT = 6, N = 20000, GMAX = 1700;
setTimeout(() => { console.log("BAD: gave up after 500 s"); process.exit(2); }, 500000).unref();
let ok = true; const mark = (w, good) => { ok = ok && good; console.log((good ? "PASS  " : "FAIL  ") + w); };
const zs = (x, mu, sd, n) => (x - mu) / (sd / Math.sqrt(n) || 1e-300), big = z => Math.min(9999, Math.max(...z.map(Math.abs)));

/* Uniformization: p(T) = sum_k Poisson(k; L T) p0 (I + Q / L)^k. `out[i]` = [[rate, to], ...] for state i. */
function uniform(n, out, start, T) {
  let L = 0; for (const r of out) L = Math.max(L, r.reduce((s, c) => s + c[0], 0)); L *= 1.02; const lt = L * T;
  let v = new Float64Array(n), acc = new Float64Array(n), logw = -lt, got = 0, k = 0; v[start] = 1;
  while (true) {
    const wk = Math.exp(logw); if (wk > 0) { for (let i = 0; i < n; i++) acc[i] += wk * v[i]; got += wk; }
    if ((k > lt && 1 - got < 1e-12) || k > lt + 80 * Math.sqrt(lt) + 100) break;
    const nv = new Float64Array(n);
    for (let i = 0; i < n; i++) { const p = v[i]; if (p === 0) continue; let stay = 1; for (const [r, j] of out[i]) { nv[j] += p * r / L; stay -= r / L; } nv[i] += p * stay; }
    v = nv; k++; logw += Math.log(lt / k);
  }
  return { p: acc, terms: k, got };
}
/* A: (G, S) with G + S <= GMAX; a jump out of the box is counted as lost mass. */
function exactGrowth(m, T) {
  const idx = new Map(), st = []; for (let tot = 0; tot <= GMAX; tot++) for (let S = 0; S <= Math.min(tot, 80); S++) { idx.set(tot * 100 + S, st.length); st.push([tot - S, S]); }
  const out_ = st.length; st.push(null);                                         /* the last state: out of the box */
  const out = st.map(s => { if (!s) return []; const [G, S] = s, e = (G2, S2) => { const j = idx.get((G2 + S2) * 100 + S2); return j === undefined ? out_ : j; };
    return [[G * m.fall, e(G - 1, S + 1)], [S * m.wake, e(G + 1, S - 1)], [G * m.grow, e(G + 1, S)]].filter(c => c[0] > 0); });
  const r = uniform(st.length, out, idx.get(m.n0 * 100), T); let mS = 0, p0 = 0, mL = 0, tot = 0;
  for (let i = 0; i < out_; i++) { const q = r.p[i]; tot += q; mS += q * st[i][1]; mL += q * (st[i][0] + st[i][1]); if (st[i][1] === 0) p0 += q; }
  return { mS: mS / tot, p0: p0 / tot, mL: mL / tot, lost: r.p[out_], states: st.length, terms: r.terms };
}
/* E: after a wash with G0 growing cells, none asleep, food m.food: nothing dies, so G = G0 + (food - F) - S. */
function exactRegrowth(m, G0, T) {
  const idx = new Map(), st = [];
  for (let F = 0; F <= m.food; F++) for (let S = 0; S <= G0 + m.food - F; S++) { idx.set(F * 4096 + S, st.length); st.push([F, S]); }
  const out = st.map(([F, S]) => { const G = G0 + m.food - F - S; return [[G * m.fall, idx.get(F * 4096 + S + 1)], [S * m.wake, idx.get(F * 4096 + S - 1)], [F > 0 ? G * m.grow * F / m.food : 0, idx.get((F - 1) * 4096 + S)]].filter(c => c[0] > 0); });
  const r = uniform(st.length, out, idx.get(m.food * 4096), T); let mS = 0, p0 = 0, mF = 0, tot = 0;
  for (let i = 0; i < st.length; i++) { const q = r.p[i]; tot += q; mS += q * st[i][1]; mF += q * st[i][0]; if (st[i][1] === 0) p0 += q; }
  return { mS: mS / tot, p0: p0 / tot, mF: mF / tot, lost: 1 - tot, states: st.length, terms: r.terms };
}
/* B: one line of descent with no food: growing -> asleep at fall, asleep -> growing at wake, growing dies at kmax grow. e^(At) for 2 x 2 A. */
function line(m, t, fromG) {
  const a = m.fall + m.kmax * m.grow, b = m.fall, c = m.wake, tr = -a - c, det = a * c - b * c, disc = Math.sqrt(tr * tr / 4 - det), l1 = tr / 2 + disc, l2 = tr / 2 - disc;
  const k1 = (Math.exp(l1 * t) - Math.exp(l2 * t)) / (l1 - l2), k0 = (l1 * Math.exp(l2 * t) - l2 * Math.exp(l1 * t)) / (l1 - l2);
  const X = [k0 - k1 * a, k1 * c, k1 * b, k0 - k1 * c];                           /* k0 I + k1 A, A = [[-a, c], [b, -c]] */
  return fromG ? { g: X[0], s: X[2] } : { g: X[1], s: X[3] };
}
function exactDrug(m, G0, S0, t) {
  const a = line(m, t, true), b = line(m, t, false);
  return { living: G0 * (a.g + a.s) + S0 * (b.g + b.s), asleep: G0 * a.s + S0 * b.s, cleared: Math.pow(1 - a.g - a.s, G0) * Math.pow(1 - b.g - b.s, S0) };
}
function many(n, seed0, fn) { const s = {}; for (let r = 0; r < n; r++) { const o = fn(seed0 + r); for (const k in o) { s[k] = s[k] || [0, 0]; s[k][0] += o[k]; s[k][1] += o[k] * o[k]; } }
  const out = {}; for (const k in s) { const mu = s[k][0] / n; out[k] = [mu, Math.sqrt(Math.max(s[k][1] / n - mu * mu, 0))]; } return out; }

const t0 = Date.now(), G0 = 300, S0 = 4, TIMES = [1, 2, 4, 8], TW = 6;
console.log(`colony.js MODEL ${JSON.stringify(M)}; N ${N} browser colonies per line; seeds fixed below`);
const exA = exactGrowth(M, M.growH); console.log(`A exact: ${exA.states} states, ${exA.terms} terms, mass beyond ${GMAX} cells ${exA.lost.toExponential(1)}`);
const exE = exactRegrowth(M, 4, TW); console.log(`E exact: ${exE.states} states, ${exE.terms} terms, mass lost ${exE.lost.toExponential(1)}`);
function checkA(fault, seed0) {
  const b = many(N, seed0, s => { const c = new P.Colony(M, s, fault); c.advance(M.growH); const k = c.counts(); return { S: k.asleep, z: +(k.asleep === 0), L: k.living }; });
  const z = [zs(b.S[0], exA.mS, b.S[1], N), zs(b.z[0], exA.p0, Math.sqrt(exA.p0 * (1 - exA.p0)), N), zs(b.L[0], exA.mL, b.L[1], N)];
  return { z, txt: `at ${M.growH} h: asleep ${b.S[0].toFixed(3)} (exact ${exA.mS.toFixed(3)}, z ${z[0].toFixed(2)}), none asleep ${b.z[0].toFixed(4)} (exact ${exA.p0.toFixed(4)}, z ${z[1].toFixed(2)}), living ${b.L[0].toFixed(1)} (exact ${exA.mL.toFixed(1)}, z ${z[2].toFixed(2)})` };
}
function checkE(fault, seed0) {
  const b = many(N, seed0, s => { const c = new P.Colony(M, s, fault, { G: 4, S: 0, F: 0 }); c.wash(); c.advance(TW); const k = c.counts(); return { S: k.asleep, z: +(k.asleep === 0), F: k.food }; });
  const z = [zs(b.S[0], exE.mS, b.S[1], N), zs(b.z[0], exE.p0, Math.sqrt(exE.p0 * (1 - exE.p0)), N), zs(b.F[0], exE.mF, b.F[1], N)];
  return { z, txt: `${TW} h after a wash leaving 4 growing cells: asleep ${b.S[0].toFixed(3)} (exact ${exE.mS.toFixed(3)}, z ${z[0].toFixed(2)}), none asleep ${b.z[0].toFixed(4)} (exact ${exE.p0.toFixed(4)}, z ${z[1].toFixed(2)}), food left ${b.F[0].toFixed(2)} (exact ${exE.mF.toFixed(2)}, z ${z[2].toFixed(2)})` };
}
function checkB(fault, seed0) {
  const b = many(N, seed0, s => { const c = new P.Colony(M, s, fault, { G: G0, S: S0, F: 0 }), o = {}; c.dose(); TIMES.forEach(t => { c.advance(t); const k = c.counts(); o["L" + t] = k.living; o["S" + t] = k.asleep; }); o.cl = +(c.counts().living === 0); return o; });
  const z = [], parts = [];
  TIMES.forEach(t => { const e = exactDrug(M, G0, S0, t), zl = zs(b["L" + t][0], e.living, b["L" + t][1], N), za = zs(b["S" + t][0], e.asleep, b["S" + t][1], N); z.push(zl, za); parts.push(`${t} h living ${b["L" + t][0].toFixed(2)} / ${e.living.toFixed(2)} (z ${zl.toFixed(1)}), asleep z ${za.toFixed(1)}`); });
  const e = exactDrug(M, G0, S0, TIMES[TIMES.length - 1]), zc = zs(b.cl[0], e.cleared, Math.sqrt(e.cleared * (1 - e.cleared)), N); z.push(zc);
  return { z, txt: parts.join("; ") + `; cleared by ${TIMES[TIMES.length - 1]} h ${b.cl[0].toFixed(4)} (exact ${e.cleared.toFixed(4)}, z ${zc.toFixed(2)})` };
}
const a = checkA("", 1000); mark("A growth, browser vs exact, " + a.txt, big(a.z) < LIMIT && exA.lost < 1e-6);
const b = checkB("", 50000); mark(`B drug from ${G0} growing + ${S0} asleep, no food, browser / exact: ` + b.txt, big(b.z) < LIMIT);
const e = checkE("", 80000); mark("E regrowth, browser vs exact, " + e.txt, big(e.z) < LIMIT);

/* C: the recorded numbers, exact (chance.py, setting "live"). */
const RJ = path.join(__dirname, "..", "numbers.json");
let R = null, RATES = {}, MAIN; try { const J = JSON.parse(fs.readFileSync(RJ, "utf8")).switch; R = J.settings.live; RATES = J.rates_per_hour; MAIN = J.model_py.default; } catch (err) { }
if (!R) mark(`C ${RJ} has no switch.settings.live yet: chance.py has not been run`, false);
else {
  const s = R.setting || {}, rates = RATES, want = { n0: s.n0, fall: s.asleep, growH: s.grow_h, doseH: s.dose_h, grow: rates.grow, wake: rates.wake, kmax: rates.kmax };
  const diff = Object.keys(want).filter(k => want[k] !== undefined && want[k] !== M[k]); mark(`C settings in colony.js = numbers.json's switch.settings.live: ${diff.length ? "differ in " + diff.join(", ") : "same"} (${JSON.stringify(want)}); slider mark ${P.SLIDER.main} = model.py's ${MAIN}`, !diff.length && P.SLIDER.main === MAIN);
  const x = R.exact, c = many(N, +(process.env.SEED_C || 700000), sd => { const k = new P.Colony(M, sd); k.advance(M.growH); const d = k.counts(); k.dose(); const o = { S: d.asleep, z: +(d.asleep === 0), L: d.living };
    for (const h of Object.keys(x.mean_alive_during_dose_by_hours || {}).sort((p, q) => p - q)) { k.advance(M.growH + +h); o["d" + h] = k.counts().living; } k.advance(M.growH + M.doseH); o.cl = +(k.counts().living === 0); return o; });
  const line2 = (what, got, sd, want, bin) => { const z = bin ? zs(got, want, Math.sqrt(want * (1 - want)), N) : zs(got, want, sd, N); mark(`C ${what}: browser ${got.toPrecision(5)}, modeller exact ${(+want).toPrecision(5)}, z ${z.toFixed(2)}`, Math.abs(z) < LIMIT); };
  line2("chance the colony is cleared", c.cl[0], 0, x.p_cleared, true); line2("chance none asleep at the dose", c.z[0], 0, x.p_none_asleep_at_dose, true);
  line2("mean asleep at the dose", c.S[0], c.S[1], x.mean_asleep_at_dose); line2("mean living at the dose", c.L[0], c.L[1], x.mean_alive_at_dose);
  for (const h of Object.keys(x.mean_alive_during_dose_by_hours || {}).sort((p, q) => p - q)) line2(`mean living ${h} h into the dose`, c["d" + h][0], c["d" + h][1], x.mean_alive_during_dose_by_hours[h]);
}

/* D: planted faults. */
const fa = checkB("sleepers", 90000); mark(`D fault "the drug kills sleepers" caught: largest |z| ${big(fa.z).toFixed(1)}`, big(fa.z) > CAUGHT);
const fw = checkB("wake", 91000); mark(`D fault "waking twice as fast" caught: largest |z| ${big(fw.z).toFixed(1)}`, big(fw.z) > CAUGHT);
const ff = checkE("food", 92000); mark(`D fault "division ignores the food" caught: largest |z| ${big(ff.z).toFixed(1)}`, big(ff.z) > CAUGHT);
const fv = checkE("wash", 93000); mark(`D fault "the wash brings no food" caught: largest |z| ${big(fv.z).toFixed(1)}`, big(fv.z) > CAUGHT);
console.log(`${((Date.now() - t0) / 1000).toFixed(0)} s`); console.log(ok ? "all good" : "BAD"); process.exit(ok ? 0 : 1);
