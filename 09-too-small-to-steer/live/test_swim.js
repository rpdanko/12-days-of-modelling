// node test_swim.js : the live swimmer's engine (swim.js) against exact laws and chemo.py and numbers.json. Writes its lines to stdout.
//  A. swim.js's MODEL has chemo.py's numbers.
//  B. A cell held still in food c (SPEED 0): the tags and the motor are then a Markov chain with constant rates, and its stationary law
//     is solved exactly here (a two-state motor on a birth-death chain of tags, block elimination). The browser's long-run tumbles per second
//     and share of time tumbling, over many cells, must agree (|z| < 4). The clock is stopped and restarted at random times, as the page does.
//  C. A running cell in model.py's slope with its tags frozen (MEMORY 1e12): its tumble rate changes along the run as the food does, a
//     time-varying hazard. P(first run > s) = exp(-integral of the hazard) is computed by quadrature, heading straight up and straight down.
//  D. numbers.json's "live" block: the same settings run here, the same numbers back.
//  E. The pond's edge: cells stay inside it.
//  F. Planted faults, each must be caught (|z| > 6): "stale" (the food read where the run began), "bound" (the bound not taken over the
//     segment), "tumble" (tumbles end at half the rate), "hill" (a motor half as steep).
const fs = require("fs"), path = require("path"), S = require("./swim.js");
const here = __dirname, T = path.join(here, ".."), SEED = +(process.env.SEED || 20270102);
setTimeout(() => { console.log("BAD: gave up (time)"); process.exit(2); }, 840000).unref();
let bad = 0; const mark = (ok, w) => { if (!ok) bad++; console.log((ok ? "PASS  " : "FAIL  ") + w); };
const zs = (a, b, se) => (a - b) / se;

// ---------------------------------------------------------------- A
{
  const src = fs.readFileSync(path.join(T, "chemo.py"), "utf8"); let diff = [];
  for (const k of Object.keys(S.MODEL)) {
    const m = src.match(new RegExp("^" + k + "\\s*=\\s*([0-9.eE+\\-]+)(\\s*/\\s*([0-9.eE+\\-]+))?", "m"));
    if (!m) { diff.push(k + " missing"); continue; }
    const v = m[3] ? +m[1] / +m[3] : +m[1]; if (Math.abs(v - S.MODEL[k]) > 1e-12 * Math.abs(v)) diff.push(`${k} ${S.MODEL[k]} vs ${v}`);
  }
  mark(!diff.length, "A. swim.js MODEL = chemo.py's numbers" + (diff.length ? ": " + diff.join(", ") : ` (${Object.keys(S.MODEL).length} numbers)`));
}

// ---------------------------------------------------------------- B: exact stationary law of a still cell
function exactStill(c, model) {
  const m = Object.assign({}, S.MODEL, model || {}), d = S.derived(m), hh = m.HILL / 2;
  const a0 = S.setPoint(m, d, m.CHER, m.CHEB), mode = S.adaptedMe(m, c, a0), lo = mode - 700, hi = mode + 700, n = hi - lo + 1;
  const A = k => S.activity(m, lo + k, c), up = k => d.kR * m.CHER * (1 - A(k)), dn = k => (lo + k > 0 ? d.kB * m.CHEB * A(k) : 0);
  const rt = k => Math.min(d.w * Math.pow(A(k) / d.ak, hh), m.MOTOR_MAX), tr = k => Math.min(d.w * Math.pow(d.ak / A(k), hh), m.MOTOR_MAX);
  // The tags alone are a birth-death chain (their rates do not depend on the motor): pi(k+1) / pi(k) = up(k) / dn(k+1), exactly.
  const lp = [0]; for (let k = 0; k < n - 1; k++) lp.push(lp[k] + Math.log(up(k)) - Math.log(dn(k + 1)));
  const top = Math.max(...lp), pi = lp.map(v => Math.exp(v - top)), Z = pi.reduce((a, b) => a + b, 0); for (let k = 0; k < n; k++) pi[k] /= Z;
  // x(k) = P(tags k, tumbling). Balance of (k, tumbling): x(k-1) up(k-1) + x(k+1) dn(k+1) + (pi(k) - x(k)) rt(k) = x(k) (up(k) + dn(k) + tr(k)),
  // with the chain cut at the ends (no up at the top, no down at the bottom). Tridiagonal; solved by elimination (Thomas).
  const a = [], b = [], cc = [], r = [];
  for (let k = 0; k < n; k++) { const u = k < n - 1 ? up(k) : 0, l = k > 0 ? dn(k) : 0; a.push(k > 0 ? up(k - 1) : 0); cc.push(k < n - 1 ? dn(k + 1) : 0); b.push(-(u + l + tr(k) + rt(k))); r.push(-pi[k] * rt(k)); }
  for (let k = 1; k < n; k++) { const f = a[k] / b[k - 1]; b[k] -= f * cc[k - 1]; r[k] -= f * r[k - 1]; }
  const x = new Array(n); x[n - 1] = r[n - 1] / b[n - 1]; for (let k = n - 2; k >= 0; k--) x[k] = (r[k] - cc[k] * x[k + 1]) / b[k];
  let tum = 0, rate = 0, tot = 1; for (let k = 0; k < n; k++) { tum += x[k]; rate += (pi[k] - x[k]) * rt(k); }
  const edge = pi[0] + pi[n - 1];
  return { tumbles: rate / tot, frac: tum / tot, edge: edge / tot };
}
function simStill(c, n, Tb, Tm, seed, fault, model) {
  const s = new S.School({ n, seed, food: { kind: 0, p: [c] }, pond: 0, enzymes: "mean", start: [0, 0], fault, model: Object.assign({ SPEED: 0 }, model || {}) });
  s.advance(Tb); const n0 = s.cells.map(c => c.ntum), t0 = s.cells.map(c => c.tumT), u = S.random(seed ^ 0xabc);
  while (s.t < Tb + Tm) s.advance(Math.min(Tb + Tm, s.t + 0.3 * u()));          // the clock stopped and restarted at random times
  const rates = s.cells.map((c, i) => (c.ntum - n0[i]) / Tm), fr = s.cells.map((c, i) => (c.tumT - t0[i]) / Tm);
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length, se = v => { const m = mean(v); return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length); };
  return { tumbles: mean(rates), tse: se(rates), frac: mean(fr), fse: se(fr) };
}
function checkB(c, n, fault, expectBad) {
  const e = exactStill(c), s = simStill(c, n, 40, 200, SEED + Math.round(c), fault);
  const z1 = zs(s.tumbles, e.tumbles, s.tse), z2 = zs(s.frac, e.frac, s.fse), worst = Math.max(Math.abs(z1), Math.abs(z2));
  const txt = `still cell in ${c} uM${fault ? ", fault " + fault : ""}: tumbles/s ${s.tumbles.toFixed(4)} vs exact ${e.tumbles.toFixed(4)} (z ${z1.toFixed(2)}), time tumbling ${s.frac.toFixed(4)} vs ${e.frac.toFixed(4)} (z ${z2.toFixed(2)}), ${n} cells x 200 s, truncation mass ${e.edge.toExponential(1)}`;
  if (expectBad) mark(worst > 6, "F. caught: " + txt); else mark(worst < 4 && e.edge < 1e-12, "B. " + txt);
  return e;
}
for (const c of [0, 100, 1000]) checkB(c, 1500);

// ---------------------------------------------------------------- C: time-varying hazard, first run, tags frozen
function exactRun(c0, scale, heading, ss) {
  const m = Object.assign({}, S.MODEL, { MEMORY: 1e12 }), d = S.derived(m), hh = m.HILL / 2, me0 = S.adaptedMe(m, c0, S.setPoint(m, d, m.CHER, m.CHEB));
  const h = t => Math.min(d.w * Math.pow(S.activity(m, me0, c0 * Math.exp(Math.cos(heading) * m.SPEED * t / scale)) / d.ak, hh), m.MOTOR_MAX);
  return ss.map(s => { const N = 4000, dt = s / N; let I = h(0) + h(s); for (let i = 1; i < N; i++) I += (i % 2 ? 4 : 2) * h(i * dt); return Math.exp(-I * dt / 3); });
}
function checkC(heading, n, fault, expectBad, scale) {
  scale = scale || 500; const ss = [0.5, 1, 2, 4], ex = exactRun(100, scale, heading, ss);
  const s = new S.School({ n, seed: SEED + 17 + Math.round(heading * 100), food: { kind: 1, p: [100, scale] }, pond: 0, enzymes: "mean", start: [0, 0], heading, fault, model: { MEMORY: 1e12 } });
  const u = S.random(SEED ^ 0x77); while (s.t < 6) s.advance(Math.min(6, s.t + 0.25 * u()));
  let worst = 0, txt = [];
  ss.forEach((v, i) => { const p = s.cells.filter(c => c.firstRun === null || c.firstRun > v).length / n, se = Math.sqrt(ex[i] * (1 - ex[i]) / n), z = zs(p, ex[i], se); worst = Math.max(worst, Math.abs(z)); txt.push(`>${v} s ${p.toFixed(4)} vs ${ex[i].toFixed(4)} (z ${z.toFixed(1)})`); });
  const name = `first run ${heading ? "straight down" : "straight up"} ${scale === 500 ? "model.py's slope" : "a slope 5 times steeper"}, tags frozen${fault ? ", fault " + fault : ""}: ` + txt.join(", ") + `, ${n} cells`;
  if (expectBad) mark(worst > 6, "F. caught: " + name); else mark(worst < 4, "C. " + name);
}
checkC(0, 100000); checkC(Math.PI, 100000); checkC(0, 40000, "", false, 100); checkC(Math.PI, 40000, "", false, 100);

// ---------------------------------------------------------------- D: numbers.json
{
  const f = path.join(T, "numbers.json");
  let R = null; try { R = JSON.parse(fs.readFileSync(f, "utf8")); } catch (e) { }
  const L = R && R.live;
  if (!L) mark(false, "D. numbers.json has no \"live\" block yet (" + (R ? "file read" : "no file") + ")");
  else {
    for (const row of L.checks || []) {                  // each row: {name, food:{kind,p}, n, T, seed, enzymes, value, se, what}
      const s = new S.School({ n: row.n, seed: SEED + 99, food: row.food, pond: 0, enzymes: row.enzymes || "mean", start: [0, 0] }); s.advance(row.T);
      const v = s.cells.map(c => row.what === "drift" ? c.x / row.T : row.what === "tumbles" ? c.ntum / row.T : c.tumT / row.T);
      const mean = v.reduce((a, b) => a + b, 0) / v.length, se = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1) / v.length);
      const z = (mean - row.value) / Math.hypot(se, row.se); mark(Math.abs(z) < 4, `D. ${row.name}: browser ${mean.toFixed(4)} +- ${se.toFixed(4)} vs model.py ${row.value} +- ${row.se} (z ${z.toFixed(2)}), ${row.n} cells x ${row.T} s`);
    }
  }
}

// ---------------------------------------------------------------- E: the pond's edge
{
  const s = new S.School({ n: 200, seed: SEED + 5, food: { kind: 2, p: [1, 1000, 950, 950, 250] }, enzymes: "poisson" }); let out = 0;
  for (let t = 1; t <= 300; t++) { s.advance(t); s.cells.forEach(c => { if (c.x < -1e-6 || c.x > 1000 + 1e-6 || c.y < -1e-6 || c.y > 1000 + 1e-6) out++; }); }
  const near = s.cells.filter(c => Math.hypot(c.x - 950, c.y - 950) < 150).length;
  mark(out === 0, `E. 200 cells in the pond for 300 s, food in a corner: ${out} positions outside; ${near} of 200 within 150 um of the food at the end`);
}

// ---------------------------------------------------------------- F: planted faults
checkC(0, 20000, "stale", true); checkC(Math.PI, 20000, "stale", true); checkC(Math.PI, 20000, "bound", true, 100);
checkB(100, 600, "tumble", true); checkB(100, 600, "hill", true);
console.log(bad ? "BAD" : "all good"); process.exit(bad ? 1 : 0);
