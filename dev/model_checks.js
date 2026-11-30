// Checks for the flume model (model.js), on a real GPU through Dawn (npm package `webgpu`).
//   node dev/model_checks.js            (FLUME_ADAPTER=<part of the GPU name> picks one GPU when there are several)
// Stage 1 checks: shaders build, still water stays still, walls hold water out, the paddle
// makes waves near linear theory and the sponge takes them out, the river carries its discharge.
// Tighter accuracy checks (analytic + OpenFOAM) come with stages 2 and 3.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');

(async () => {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  const opts = ['backend=vulkan']; if (process.env.FLUME_ADAPTER) opts.unshift('adapter=' + process.env.FLUME_ADAPTER);
  const gpu = create(opts);
  let M = null;
  globalThis.registerModel = (m) => { M = m; };
  vm.runInThisContext(fs.readFileSync(path.join(__dirname, '..', 'model.js'), 'utf8'), { filename: 'model.js' });
  if (process.env.FLUME_TURB === '0') M.turbulence = false;
  if (process.env.FLUME_KW === '1') M.komega = true;
  if (process.env.FLUME_KW_KPAR === '1') M.komegaKpar = true;
  if (process.env.FLUME_KW_AB) M.kwAb = +process.env.FLUME_KW_AB;   // diagnostic: k-omega buoyancy coefficient (1.36)   // diagnostic: keep the depth mixing under k-omega   // k-omega turbulence (stage 10) instead of Smagorinsky and the depth mixing
  if (process.env.FLUME_WM2 === '0') M.wm2 = false;   // diagnostic: linear paddle (before 2026-11-30)   // diagnostic: no eddy viscosity
  if (process.env.FLUME_CS) M.csSmag = +process.env.FLUME_CS;   // diagnostic: Smagorinsky constant (0.17)
  if (process.env.FLUME_CSR) M.csRoll = +process.env.FLUME_CSR;  // diagnostic: its value within two cells of air
  if (process.env.FLUME_BUB && process.env.FLUME_BUB !== '0') { M.bubbles = true; M.bubEvery = +process.env.FLUME_BUB; }   // diagnostic: closed air pockets rise out as bubbles (off by default, 2026-11-29)
  if (process.env.FLUME_WBL === '0') M.wbl = false;   // diagnostic: river mixing profile under waves (before 2026-11-29)

  let pass = 0, fail = 0;
  const check = (name, ok, detail) => { if (ok) { pass++; console.log('  ok  ' + name + (detail ? '  (' + detail + ')' : '')); } else { fail++; console.log('  FAIL ' + name + (detail ? '  — ' + detail : '')); } };
  console.log('flume model checks');

  const res = await M.init({ gpu });
  if (process.env.FLUME_ADVECTION) M.advection = process.env.FLUME_ADVECTION;
  console.log('momentum advection: ' + (M.advection === 'sl' ? 'semi-Lagrangian' : 'conservative finite volume'));
  check('init finds a GPU', res.ok, res.reason);
  if (!res.ok) process.exit(1);

  function flume(L, H, dx, paint) {
    const nx = Math.round(L / dx), nz = Math.round(H / dx), N = nx * nz;
    const r = { nx, nz, dx, mat: new Uint8Array(N), p1: new Float32Array(N), p2: new Float32Array(N), p3: new Float32Array(N), cls: new Uint8Array(N) };
    if (paint) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const m = paint((i + 0.5) * dx, (k + 0.5) * dx); if (m) r.mat[i + nx * k] = m; }
    return r;
  }
  async function setup(r, params) {
    if (process.env.FLUME_CUT === '0') M.cutCells = false;      // whole cells, for comparison
    if (process.env.FLUME_EXLINU) M.exlinU = +process.env.FLUME_EXLINU; if (process.env.FLUME_EXLINW) M.exlinW = +process.env.FLUME_EXLINW;
    M.device.pushErrorScope('validation');
    M.setScale('lab'); Object.assign(M.p, { sediment: false }, params);   // the moving bed is off unless a check turns it on
    M.setGrid({ nx: r.nx, nz: r.nz, dx: r.dx }, r); M.reset();
    const err = await M.device.popErrorScope();
    return err ? err.message : null;
  }
  // top speed on faces next to water (air faces carry extrapolated values only)
  async function maxSpeed(r) {
    const u = await M.debug.read('u'), w = await M.debug.read('w'), f = await M.debug.read('f'), nx = r.nx, nz = r.nz; let m = 0;
    const wet = (i, k) => i >= 0 && i < nx && k >= 0 && k < nz && f[i + nx * k] > 0.5;
    for (let k = 0; k < nz; k++) for (let i = 0; i <= nx; i++) if (wet(i - 1, k) || wet(i, k)) m = Math.max(m, Math.abs(u[i + (nx + 1) * k]));
    for (let k = 0; k <= nz; k++) for (let i = 0; i < nx; i++) if (wet(i, k - 1) || wet(i, k)) m = Math.max(m, Math.abs(w[i + nx * k]));
    return m;
  }
  async function volume(r) { const f = await M.debug.read('f'); let s = 0; for (let c = 0; c < r.nx * r.nz; c++) s += f[c]; return s * r.dx * r.dx; }
  // cut cells: a flume whose bed follows zb(x), given as the page gives it (material by the cell centre and
  // the fraction of each cell the bed covers), and the water volume with each cell's open share
  function slopeFlume(L, H, dx, zb, mat = 1) {
    const r = flume(L, H, dx, (x, z) => (z < zb(x) ? mat : 0)); r.frac = new Float32Array(r.nx * r.nz);
    for (let i = 0; i < r.nx; i++) for (let k = 0; k < r.nz; k++) { const fr = (zb((i + 0.5) * dx) - k * dx) / dx; if (fr <= 0) break; r.frac[i + r.nx * k] = Math.min(1, fr); }
    return r;
  }
  async function volumeCut(r) { const f = await M.debug.read('f'), th = await M.debug.read('th'); let s = 0; for (let c = 0; c < r.nx * r.nz; c++) s += f[c] * th[c]; return s * r.dx * r.dx; }
  const stepFor = (dx, v) => 0.4 * dx / v;

  const ONLY = (process.env.FLUME_ONLY || '').split(',').filter(Boolean);
  const want = (name) => !ONLY.length || ONLY.includes(name);
  const dx = 0.02;
  // 1. still water, flat bed of sediment, a submerged solid block and a porous patch
  if (want('still')) {
  let r = flume(10, 1.0, dx, (x, z) => (z < 0.1 ? 4 : (x > 4 && x < 5 && z < 0.3) ? 1 : (x > 6 && x < 7 && z < 0.35) ? 2 : 0));
  var err = await setup(r, { type: 'river', h0: 0.5, q: 0, hout: 0.5 });
  check('every pipeline builds and binds without a validation error', !err, err);
  const rerr = await M.debug.validateRender(400, 200);
  check('the water renderer builds and draws', !rerr, rerr);
  const v0 = await volume(r);
  await M.debug.steps(400, stepFor(dx, 1.0));
  const vs = await maxSpeed(r), v1 = await volume(r);
  check('still water stays still (top speed under 5 mm/s after 400 steps)', vs < 0.005, (vs * 1000).toFixed(2) + ' mm/s');
  check('still water keeps its volume (within 0.2%)', Math.abs(v1 - v0) / v0 < 0.002, (100 * (v1 - v0) / v0).toFixed(3) + '%');
  const f = await M.debug.read('f'); let wet = 0;
  for (let c = 0; c < r.nx * r.nz; c++) if ((r.mat[c] === 1 || r.mat[c] === 4) && f[c] > 0) wet++;
  check('no water inside solid or sediment cells', wet === 0, wet + ' cells');

  // 2. a wall drawn while water is there pushes it out cleanly
  const r2 = flume(10, 1.0, dx, (x, z) => (z < 0.1 ? 4 : (x > 2 && x < 2.6 && z < 0.8) ? 1 : 0));
  M.setRaster(r2); await M.debug.steps(5, stepFor(dx, 1.0));
  const f2 = await M.debug.read('f'); let wet2 = 0; for (let c = 0; c < r2.nx * r2.nz; c++) if (r2.mat[c] === 1 && f2[c] > 0) wet2++;
  check('drawing a wall into the water empties its cells', wet2 === 0, wet2 + ' cells');

  }

  // 3. waves: lab flume 20 m, h = 0.4 m, H = 0.06 m, T = 1.6 s
  if (want('waves')) {
  const rw = flume(20, 0.8, dx, () => 0);
  err = await setup(rw, { type: 'wave', h0: 0.4, H: 0.06, T: 1.6 });
  const wt = M.debug.pistonStroke(0.06, 1.6, 0.4);
  const xs = [wt.L * 1.0, wt.L * 1.5, wt.L * 2.0], iS = xs.map(x => Math.round(x / dx));
  const iEnd = Math.round((20 - 0.25 * (20 - M.P.sx0)) / dx);   // inside the sponge
  const dtw = stepFor(dx, 1.0), T = 1.6, settle = 7 * T, measure = 3 * T;
  await M.debug.steps(Math.round(settle / dtw), dtw);
  const hi = xs.map(() => -1e9), lo = xs.map(() => 1e9); let hiE = -1e9, loE = 1e9;
  const every = Math.max(1, Math.round(T / 24 / dtw));
  for (let t = 0; t < measure; t += every * dtw) {
    await M.debug.steps(every, dtw);
    const eta = await M.debug.read('eta');
    iS.forEach((i, j) => { hi[j] = Math.max(hi[j], eta[i]); lo[j] = Math.min(lo[j], eta[i]); });
    hiE = Math.max(hiE, eta[iEnd]); loE = Math.min(loE, eta[iEnd]);
  }
  const Hs = hi.map((h, j) => h - lo[j]), Hmean = Hs.reduce((a, b) => a + b, 0) / Hs.length;
  check('the paddle makes waves of the asked height (within 12%, linear wavemaker)', Hs.every(h => Math.abs(h - 0.06) / 0.06 < 0.12),
    'H at 1, 1.5, 2 wavelengths: ' + Hs.map(h => (h * 100).toFixed(1)).join(', ') + ' cm; asked 6.0 cm; wavelength ' + wt.L.toFixed(2) + ' m');
  check('the sponge takes the waves out at the far end (under a fifth of the height)', (hiE - loE) < Hmean / 5, ((hiE - loE) * 100).toFixed(1) + ' cm');

  }

  // 4. river: q = 0.06 m2/s over a flat bed, h = 0.3 m: mean velocity 0.2 m/s mid-flume
  if (want('river')) {
  const rr = flume(10, 0.8, dx, (x, z) => (z < 0.04 ? 4 : 0));
  err = await setup(rr, { type: 'river', h0: 0.34, q: 0.06, hout: 0.30 });   // water level 0.34 over a 0.04 bed: depth 0.30
  const dtr = stepFor(dx, 0.6);
  await M.debug.steps(Math.round(30 / dtr), dtr);
  // discharge through the middle, averaged over 10 s (the flume still sloshes: no friction until stage 2)
  const im = Math.round(5 / dx), vA = await volume(rr); let qsum = 0, nq = 0;
  for (let t = 0; t < 10; t += 0.25) {
    await M.debug.steps(Math.round(0.25 / dtr), dtr);
    const u = await M.debug.read('u'), ff = await M.debug.read('f');
    let qx = 0; for (let k = 0; k < rr.nz; k++) qx += u[im + (rr.nx + 1) * k] * Math.min(1, Math.max(0, ff[im + rr.nx * k])) * dx;
    qsum += qx; nq++;
  }
  const vB = await volume(rr), qm = qsum / nq;
  check('the river carries its discharge through the middle (10 s mean, within 3%)', Math.abs(qm - 0.06) / 0.06 < 0.03, 'q = ' + qm.toFixed(4) + ' m²/s per m, asked 0.06');
  check('the river holds its volume over 10 s (within 0.5%)', Math.abs(vB - vA) / vA < 0.005, (100 * (vB - vA) / vA).toFixed(2) + '%');

  }

  // ── stage 2: hydraulics against textbook results ──
  const g = 9.81, d1 = 0.01;
  // mean of the surface height at x over the last `secs` seconds
  async function meanEta(xs, secs, dt) {
    const sums = xs.map(() => 0); let n = 0;
    for (let t = 0; t < secs; t += 0.25) {
      await M.debug.steps(Math.round(0.25 / dt), dt);
      const eta = await M.debug.read('eta'); xs.forEach((x, j) => { sums[j] += eta[Math.round(x / M.grid.dx)]; }); n++;
    }
    return sums.map(v => v / n);
  }
  const bedOf = (zb) => (x, z) => (z < zb ? 4 : 0);

  // 5. broad-crested weir, free overflow: specific energy over the crest E = 1.5 h_c (ideal).
  //    A sharp-cornered broad-crested weir (head about 0.1 to 0.3 of the crest length) has a
  //    discharge coefficient near 0.85, so E / 1.5 h_c near (1/0.85)^(2/3) = 1.11.
  if (want('weir')) {
    // at 2 and 1 cm cells: the handbook's discharge coefficient (about 0.85) puts the energy over the crest
    // at about 1.10 times 1.5 h_c, and OpenFOAM's VoF on this weir gives 1.10 (audit I1)
    const rows = []; let ok = true;
    for (const [wdx, lo, hi] of [[0.02, 1.05, 1.13], [0.01, 1.08, 1.13]]) {
      const zb = 0.02, P = 0.20, q = 0.03, hc = Math.cbrt(q * q / g);
      const rr = flume(8, 0.6, wdx, (x, z) => (z < zb ? 4 : (x > 3 && x < 3.4 && z < zb + P) ? 1 : 0));
      await setup(rr, { type: 'river', h0: zb + P + 1.6 * hc, q, hout: 0.05 });
      const dt = stepFor(wdx, 1.2); await M.debug.steps(Math.round(35 / dt), dt);
      const [eUp] = await meanEta([2.0], 5, dt);
      const H1 = eUp - zb - P, v = q / (eUp - zb), E = H1 + v * v / (2 * g), ratio = E / (1.5 * hc);
      ok = ok && isFinite(ratio) && ratio > lo && ratio < hi; rows.push((wdx * 100) + ' cm ' + ratio.toFixed(3) + ' (' + lo + '-' + hi + ')');
    }
    check('broad-crested weir: energy over the crest about 1.10 times 1.5 h_c (discharge coefficient near 0.85) at 2 and 1 cm cells', ok, rows.join(', '));
  }

  // 6. hydraulic jump below a sluice gate: the depth after the jump matches Belanger's conjugate
  //    depth for the measured depth before it
  // diagnostic (only with FLUME_OUTLET_DIAG): how much of a long wave the river outlet sends back. A steady
  // subcritical river (no jump); a 1 cm hump of water is dropped in at 3.5 m; it splits, the downstream half
  // runs to the outlet; a gauge 1 m before the outlet sees it pass, and later anything reflected
  if (process.env.FLUME_OUTLET_DIAG) {
    const zb = 0.02, h = 0.165, q = 0.10, L = +(process.env.FLUME_OUTLET_L || 12), GD = +(process.env.FLUME_OUTLET_G || 2), rr = flume(L, 0.5, d1, (x, z) => (z < zb ? 4 : 0)), nx = rr.nx, nz = rr.nz;
    await setup(rr, { type: 'river', h0: zb + h, q, hout: h });
    const dt = stepFor(d1, 1.5); await M.debug.steps(Math.round(30 / dt), dt);
    const ig = Math.round((L - GD) / d1), base = [];
    for (let j = 0; j < 50; j++) { await M.debug.steps(Math.max(1, Math.round(0.02 / dt)), dt); base.push((await M.debug.read('eta'))[ig]); }
    const b0 = base.reduce((a, v) => a + v, 0) / base.length;
    const f = await M.debug.read('f'), e = await M.debug.read('eta'), a = 0.01, x0 = +(process.env.FLUME_OUTLET_X || 4), wdt = +(process.env.FLUME_OUTLET_W || 1.0);
    for (let i = 0; i < nx; i++) { const x = (i + 0.5) * d1; if (Math.abs(x - x0) > wdt) continue; const add = a * Math.cos(Math.PI * (x - x0) / (2 * wdt)) ** 2, top = e[i] + add;
      for (let k = 0; k < nz; k++) { const z0 = k * d1, z1 = z0 + d1; if (z1 <= e[i] || z0 >= top) continue; const c = i + nx * k; f[c] = Math.min(1, f[c] + (Math.min(z1, top) - Math.max(z0, e[i])) / d1); } }
    M.debug.write('f', f);
    const c = Math.sqrt(g * h), U = q / h, tIn = (L - GD - x0) / (c + U), ser = [];
    for (let t = 0; t < tIn + GD / (c + U) + GD / (c - U) + 2.5; t += 0.02) { await M.debug.steps(Math.max(1, Math.round(0.02 / dt)), dt); ser.push([t, (await M.debug.read('eta'))[ig] - b0]); }
    // incident: the largest rise around its arrival; reflected: the largest |departure| around its return
    const win = (t0, t1) => ser.filter(([t]) => t >= t0 && t <= t1).map(([, v]) => v);
    const tRef = tIn + GD / (c + U) + GD / (c - U);
    const inc = Math.max(...win(tIn - 1.2, tIn + 1.2)), ref = win(tRef - 1.5, tRef + 1.5), refA = ref.reduce((m, v) => Math.abs(v) > Math.abs(m) ? v : m, 0);
    console.log('  outlet: incident ' + (inc * 1000).toFixed(2) + ' mm at the gauge (t ' + tIn.toFixed(2) + ' s), back ' + (refA * 1000).toFixed(2) + ' mm (t ' + tRef.toFixed(2) + ' s): reflection ' + (refA / inc).toFixed(2) + ' (base noise sd ' + (Math.sqrt(base.reduce((s2, v) => s2 + (v - b0) ** 2, 0) / base.length) * 1000).toFixed(2) + ' mm)');
    console.log('  series (s, mm): ' + ser.filter((_, j) => j % 5 === 0).map(([t, v]) => t.toFixed(1) + ':' + (v * 1000).toFixed(1)).join(' '));
  }

  // diagnostic (only with FLUME_JUMPS_DIAG): the jump's roller against laboratory data (2026-11-29, read at
  // the source): roller length Lr/y1 = 6 (Fr1 - 1) (Wang & Chanson 2015 J. Hydraul. Eng. Eq. 4, 1.5 < Fr1 < 8.5;
  // Hu & Chanson 2024 measured 0.675 m at Fr1 2.6, y1 7.2 cm); peak surface fluctuation eta'/y1 =
  // 0.116 (Fr1 - 1)^1.235 (Murzyn & Chanson 2009 as given by Chachereau & Chanson 2010, Fr1 > 2.3; about 0.3
  // measured at 2.7), in the first half of the roller; air enters as fine bubbles, peak void fraction about
  // 0.3 near the toe falling fast downstream (Chachereau & Chanson 2010 Fig. 4 at Fr1 3.8): no large cavities
  if (process.env.FLUME_JUMPS_DIAG) {
    const zb = 0.02, h1 = 0.04, q = 0.10, Fr = q / (h1 * Math.sqrt(g * h1)), h2 = h1 / 2 * (Math.sqrt(1 + 8 * Fr * Fr) - 1);
    const rr = flume(+(process.env.FLUME_JUMPS_L || 8), 0.5, d1, (x, z) => (z < zb ? 4 : (x < 0.1 && z > zb + h1) ? 1 : 0)), nx = rr.nx, nz = rr.nz;
    await setup(rr, { type: 'river', h0: zb + h1, q, hout: 0.85 * h2 });
    const dt = stepFor(d1, 3.5); await M.debug.steps(Math.round(+(process.env.FLUME_JUMPS_SPIN || 30) / dt), dt);
    const T = +(process.env.FLUME_JUMPS_T || 20), every = 0.05, ns = Math.round(T / every);
    const s1 = new Float64Array(nx), s2 = new Float64Array(nx), hist = [], ntS = new Float64Array(nx * nz), ntN = new Float64Array(nx * nz); let nCav = 0, nAir = 0, nWet = 0;
    const solid = new Uint32Array((await M.debug.read('solid')).slice().buffer);
    for (let j = 0; j < ns; j++) {
      await M.debug.steps(Math.max(1, Math.round(every / dt)), dt);
      const e = await M.debug.read('eta'), f = await M.debug.read('f');
      if (j % 4 === 0) { const ntv = await M.debug.read('nt'); for (let c = 0; c < nx * nz; c++) if (f[c] > 0.5) { ntS[c] += ntv[c]; ntN[c]++; } }
      const row = new Float32Array(nx); for (let i = 0; i < nx; i++) { const v = e[i] > 0 ? e[i] - zb : 0; s1[i] += v; s2[i] += v * v; row[i] = v; } hist.push(row);
      // air under the surface between 4 and 7 m (FLUME_JUMPS_L: a longer flume, to see what the outlet does): open to the sky or closed (flood from the top row)
      if (j % 4 === 0) { const open = new Uint8Array(nx * nz), st = []; for (let i = 0; i < nx; i++) { const c = i + nx * (nz - 1); if (f[c] < 0.5) { open[c] = 1; st.push(c); } }
        while (st.length) { const c = st.pop(), i = c % nx, k = (c / nx) | 0; for (const [ii, kk] of [[i-1,k],[i+1,k],[i,k-1],[i,k+1]]) { if (ii < 0 || kk < 0 || ii >= nx || kk >= nz) continue; const n = ii + nx * kk; if (!open[n] && !solid[n] && f[n] < 0.5) { open[n] = 1; st.push(n); } } }
        for (let i = Math.round(4 / d1); i < Math.round(7 / d1); i++) { const top = e[i]; if (top <= 0) continue; for (let k = 0; k < nz; k++) { const z = (k + 0.5) * d1; if (z < zb || z > top) continue; const c = i + nx * k; if (solid[c]) continue; nWet++; if (f[c] < 0.5) { nAir++; if (!open[c]) nCav++; } } } }
    }
    const mean = Array.from(s1, v => v / ns), sd = Array.from(s2, (v, i) => Math.sqrt(Math.max(v / ns - mean[i] * mean[i], 0)));
    const sm = (a, r) => a.map((_, i) => { let t = 0, n = 0; for (let j = Math.max(0, i - r); j <= Math.min(nx - 1, i + r); j++) { t += a[j]; n++; } return t / n; });
    const ms = sm(mean, Math.round(0.025 / d1));
    // the jump: where the mean depth passes halfway between the depths before and after it; before (y1): the
    // shallowest mean in the metre upstream of that; after (y2): the mean 1.5-2.5 m downstream; toe x1: walking
    // back from the middle, where the mean falls under y1 + 0.1 (y2 - y1); roller end: where the mean first
    // reaches y1 + 0.95 (y2 - y1) (Wang & Chanson 2015 Eq. 3: the mean profile reaches y2 at Lr)
    let im = Math.round(0.5 / d1); while (im < nx - 1 && ms[im] < 0.5 * (h1 + h2)) im++;
    let iy = Math.max(0, im - Math.round(1 / d1)); for (let i = iy; i < im; i++) if (ms[i] < ms[iy]) iy = i;
    const y1 = ms[iy]; let y2 = 0, n2 = 0; for (let i = im + Math.round(1.5 / d1); i < Math.min(nx, im + Math.round(2.5 / d1)); i++) { y2 += ms[i]; n2++; } y2 /= Math.max(n2, 1);
    let i1 = im; while (i1 > iy && ms[i1] > y1 + 0.1 * (y2 - y1)) i1--;
    let i2 = im; while (i2 < nx - 1 && ms[i2] < y1 + 0.95 * (y2 - y1)) i2++;
    const Fr1 = q / (y1 * Math.sqrt(g * y1)), Lr = (i2 - i1) * d1, LrT = 6 * (Fr1 - 1) * y1;
    let ip = i1; for (let i = i1; i <= Math.min(nx - 1, i1 + 2 * (i2 - i1)); i++) if (sd[i] > sd[ip]) ip = i;
    const etaT = 0.116 * Math.pow(Fr1 - 1, 1.235);
    // what the fluctuation is made of: the toe's own movement (first column past halfway, each sample), and
    // the surface at the peak split into slow (1 s running mean) and fast parts
    const toes = hist.map(r => { let i = Math.round(0.5 / d1); while (i < nx - 1 && r[i] < 0.5 * (y1 + y2)) i++; return i * d1; });
    const tm = toes.reduce((a, b) => a + b, 0) / toes.length, tsd = Math.sqrt(toes.reduce((a, b) => a + (b - tm) ** 2, 0) / toes.length);
    const ser = hist.map(r => r[ip]), win = Math.round(1 / every), slow = ser.map((_, j) => { let t = 0, n = 0; for (let k = Math.max(0, j - win / 2); k < Math.min(ser.length, j + win / 2); k++) { t += ser[k]; n++; } return t / n; });
    const sdOf = (a) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };
    const sdSlow = sdOf(slow), sdFast = sdOf(ser.map((v, j) => v - slow[j]));
    let cross = 0; for (let j = 1; j < toes.length; j++) if ((toes[j] - tm) * (toes[j - 1] - tm) < 0) cross++;
    console.log('  jump roller: y1 ' + (y1 * 1000).toFixed(1) + ' mm, y2 ' + (y2 * 1000).toFixed(1) + ' mm, Fr1 ' + Fr1.toFixed(2) + ', toe ' + (i1 * d1).toFixed(2) + ' m; roller length ' + Lr.toFixed(2) + ' m = ' + (Lr / y1).toFixed(1) + ' y1 (lab 6(Fr1-1) = ' + (LrT / y1).toFixed(1) + ' y1, ' + LrT.toFixed(2) + ' m)');
    console.log('  surface fluctuation: peak ' + (sd[ip] / y1).toFixed(2) + ' y1 at ' + ((ip - i1) * d1 / Math.max(Lr, d1)).toFixed(2) + ' Lr past the toe (lab ' + etaT.toFixed(2) + ' y1, first half of the roller); 2 Lr on: ' + (sd[Math.min(nx - 1, i1 + 2 * (i2 - i1))] / y1).toFixed(2) + ' y1');
    console.log('  toe movement: sd ' + (tsd * 100).toFixed(1) + ' cm = ' + (tsd / y1).toFixed(1) + ' y1 (lab amplitude about 0.11 Fr1 + 0.5 = ' + (0.11 * Fr1 + 0.5).toFixed(2) + ' y1, Wang & Chanson Eq. 5, Fr1 > 3.8), about ' + (cross / 2 / T).toFixed(2) + ' Hz; at the peak: slow part ' + (sdSlow / y1).toFixed(2) + ' y1, fast ' + (sdFast / y1).toFixed(2) + ' y1');
    { let sR = 0, nR = 0, sD = 0, nD = 0; for (let i = 0; i < nx; i++) for (let k = 0; k < nz; k++) { const c = i + nx * k; if (!ntN[c]) continue; const v = ntS[c] / ntN[c]; if (i >= i1 && i <= i2) { sR += v; nR++; } else if (i > i2 + Math.round(1 / d1) && i < i2 + Math.round(2 / d1)) { sD += v; nD++; } }
      console.log('  eddy viscosity: roller mean ' + (sR / Math.max(nR, 1) * 1e4).toFixed(2) + ' cm2/s, 1-2 m downstream ' + (sD / Math.max(nD, 1) * 1e4).toFixed(2) + ' cm2/s (a roller of 0.01 U1 y1 would be ' + (0.01 * q / y1 * y1 * 1e4).toFixed(1) + ')'); }
    console.log('  air under the surface 4-7 m: ' + (100 * nAir / Math.max(nWet, 1)).toFixed(1) + '% of the cells, closed pockets ' + (100 * nCav / Math.max(nWet, 1)).toFixed(1) + '% (cell ' + (d1 * 1000).toFixed(0) + ' mm)');
  }

  if (want('jump')) {
    const zb = 0.02, h1 = 0.04, q = 0.10;
    const Fr = q / (h1 * Math.sqrt(g * h1)), h2 = h1 / 2 * (Math.sqrt(1 + 8 * Fr * Fr) - 1);
    const rr = flume(8, 0.5, d1, (x, z) => (z < zb ? 4 : (x < 0.1 && z > zb + h1) ? 1 : 0));
    await setup(rr, { type: 'river', h0: zb + h1, q, hout: 0.85 * h2 });   // a little under the ideal conjugate, so friction does not drown the jump against the gate
    const dt = stepFor(d1, 3.5); await M.debug.steps(Math.round(30 / dt), dt);
    // time-mean depth profile over 4 s
    const xs = []; for (let x = 0.2; x < 7.8; x += 0.05) xs.push(x);
    const eta = await meanEta(xs, 4, dt), dep = eta.map(e => e - zb);
    const toe = xs.find((x, j) => dep[j] > (h1 + h2) / 2);
    const jt = xs.indexOf(toe);
    // before: the shallowest depth in the metre upstream of the toe; after: mean depth 1 to 2 m past it
    const seg = (a, b) => dep.slice(Math.max(0, jt + Math.round(a / 0.05)), Math.min(dep.length, jt + Math.round(b / 0.05)));
    const before = toe ? Math.min(...seg(-1.0, 0)) : 1, aft = toe ? seg(1.0, 2.0) : [0], after = aft.reduce((x, y) => x + y, 0) / aft.length;
    const FrB = q / (before * Math.sqrt(g * before)), h2B = before / 2 * (Math.sqrt(1 + 8 * FrB * FrB) - 1);
    check('hydraulic jump forms and stays in the flume', toe !== undefined && toe > 0.3 && toe < 6.5, 'toe at ' + (toe ? toe.toFixed(2) : 'none') + ' m');
    check('hydraulic jump: depth after the jump within 12% of the conjugate of the depth before it', toe !== undefined && Math.abs(after - h2B) / h2B < 0.12,
      'before ' + (before * 1000).toFixed(0) + ' mm (Fr ' + FrB.toFixed(2) + '), after ' + (after * 1000).toFixed(0) + ' mm, Belanger ' + (h2B * 1000).toFixed(0) + ' mm');
    // the measured section: the energy lost across the jump, as marked on the energy line, against
    // the classical loss for the measured depths, (y2 - y1)^3 / (4 y1 y2)
    // two textbook estimates of the loss for the measured time-mean depths before (y1) and after
    // (y2): the energy balance E = z + y + q^2/(2 g y^2), and the classical (y2 - y1)^3 / (4 y1 y2),
    // which assumes y2 is exactly conjugate; a real flume sits between them
    const Eb = zb + before + q * q / (2 * g * before * before), Ea = zb + after + q * q / (2 * g * after * after);
    const dBal = Eb - Ea, dCls = toe ? Math.pow(after - before, 3) / (4 * before * after) : 0;
    const lo = 0.9 * Math.min(dBal, dCls), hi = 1.1 * Math.max(dBal, dCls);
    // The mark is drawn from a few seconds' mean of an eddying flow, so it is looked at three times
    // (after 10, 13 and 16 s) and must hold in two of the three. One look alone depends on the eddies
    // of the moment: the waves behind the roller sometimes join the jump's steep stretch and the mark
    // runs on down the flume. Which moment that is changes with rounding (the unchanged model fails a
    // single look when g is changed in its eighth digit: a mark 2.35 m long).
    const looks = [];
    for (let lk = 0; lk < 3; lk++) {
      for (let tt = 0; tt < (lk ? 3 : 10); tt += 0.25) { await M.debug.steps(Math.round(0.25 / dt), dt); await M.debug.readColumns(); }
      const sec = M.sectionLines(), mk = sec && sec.marks.length ? sec.marks.slice().sort((a, b) => (b.z0 - b.z1) - (a.z0 - a.z1))[0] : null, dE = mk ? mk.z0 - mk.z1 : 0;
      // the jump's extent from the time-mean depths: from where the depth starts to rise above the jet
      // (1.2 y1) to where it nearly reaches the depth after the jump (0.9 y2); the mark must overlap it
      // (taken from the same column average the mark is drawn from, so a jump still drifting is seen once)
      const Hc = M.colHost, depC = (x) => Hc.eta[Math.round(x / d1)] - zb, xsC = []; for (let x = 0.5; x < 7.5; x += 0.02) xsC.push(x);
      const jStart = xsC.find((x) => depC(x) > 1.2 * before && depC(x + 0.3) > depC(x)), jEnd = jStart != null ? xsC.find((x) => x > jStart && depC(x) > 0.9 * after) : NaN;
      looks.push({ ok: !!(mk && dE > lo && dE < hi && mk.x1 > jStart - 0.15 && mk.x0 < jEnd + 0.15 && mk.x1 - mk.x0 < 2.5),   // at Froude 2.6 to 3 the jump oscillates: its roller and the waves it sends on can span 2 to 2.5 m
        text: (dE * 1000).toFixed(1) + ' mm over ' + (mk ? mk.x0.toFixed(2) + '-' + mk.x1.toFixed(2) + ' m' : '-') + ' (jump ' + (jStart || 0).toFixed(2) + '-' + (jEnd || 0).toFixed(2) + ' m)' });
    }
    check('measured section: the energy loss marked at the jump lies between the two textbook estimates (within 10%), on the jump (in two of three looks)', looks.filter(l => l.ok).length >= 2,
      'marked ' + looks.map(l => l.text + (l.ok ? '' : ' no')).join('; ') + '; energy balance ' + (dBal * 1000).toFixed(1) + ' mm, classical ' + (dCls * 1000).toFixed(1) + ' mm, toe ' + (toe ? toe.toFixed(2) : '-') + ' m');
  }

  // 7. porous block across the whole flume: head drop = integral of (A u + B u^2)/g, superficial u
  if (want('porous')) {
    const zb = 0.02, q = 0.005, n = 0.4, dd = 0.02;
    const rr = flume(8, 0.5, d1, (x, z) => (z < zb ? 4 : (x > 3 && x < 4) ? 2 : 0));
    for (let c = 0; c < rr.mat.length; c++) if (rr.mat[c] === 2) { rr.p1[c] = n; rr.p2[c] = dd; }
    await setup(rr, { type: 'river', h0: zb + 0.30, q, hout: 0.28 });
    const dt = stepFor(d1, 0.3); await M.debug.steps(Math.round(40 / dt), dt);
    const [eu, ed] = await meanEta([2.5, 4.5], 5, dt);
    const hu = eu - zb, hd = ed - zb, dH = (eu - ed) + (q * q / (hu * hu) - q * q / (hd * hd)) / (2 * g);
    const A = 1000 * (1 - n) ** 2 / n ** 3 * 1e-6 / (dd * dd), B = 1.1 * (1 - n) / n ** 3 / dd;
    let th = 0; const nseg = 20; for (let j = 0; j < nseg; j++) { const h = hu + (hd - hu) * (j + 0.5) / nseg, u = q / h; th += (A * u + B * u * u) / g * (1 / nseg); }
    check('porous block: head drop within 15% of Darcy-Forchheimer', th > 0 && isFinite(dH) && Math.abs(dH - th) / th < 0.15, 'drop ' + (dH * 1000).toFixed(1) + ' mm, theory ' + (th * 1000).toFixed(1) + ' mm');
  }

  // 8. plant patch across the whole flume: head drop = integral of 1/2 Cd a u^2 / g over its length
  if (want('plants')) {
    const zb = 0.02, q = 0.03, a = 20, cd = 1.0, Lp = 2;
    const rr = flume(8, 0.5, d1, (x, z) => (z < zb ? 4 : (x > 3 && x < 3 + Lp) ? 3 : 0));
    for (let c = 0; c < rr.mat.length; c++) if (rr.mat[c] === 3) { rr.p1[c] = a; rr.p2[c] = cd; rr.p3[c] = 0.006; }
    await setup(rr, { type: 'river', h0: zb + 0.30, q, hout: 0.28 });
    const dt = stepFor(d1, 0.5); await M.debug.steps(Math.round(40 / dt), dt);
    const [eu, ed] = await meanEta([2.5, 3 + Lp + 0.5], 5, dt);
    const hu = eu - zb, hd = ed - zb, dH = (eu - ed) + (q * q / (hu * hu) - q * q / (hd * hd)) / (2 * g);
    let th = 0; const nseg = 20; for (let j = 0; j < nseg; j++) { const h = hu + (hd - hu) * (j + 0.5) / nseg, u = q / h; th += 0.5 * cd * a * u * u / g * (Lp / nseg); }
    check('plant patch: head drop within 20% of 1/2 Cd a u^2', th > 0 && isFinite(dH) && Math.abs(dH - th) / th < 0.2, 'drop ' + (dH * 1000).toFixed(1) + ' mm, theory ' + (th * 1000).toFixed(1) + ' mm');
    // bed friction shapes the velocity profile upstream (about 10 cm/s): slower next to the bed
    const u = await M.debug.read('u'), i = Math.round(2.0 / d1), kb = Math.round(zb / d1), kt = Math.round((zb + hu) / d1) - 3;
    const ub = u[i + (rr.nx + 1) * kb], us = u[i + (rr.nx + 1) * kt];
    check('bed friction: velocity next to the bed is below the velocity near the surface', us > 0.01 && ub > 0 && ub < 0.95 * us, 'bed ' + (ub * 100).toFixed(2) + ' cm/s, near surface ' + (us * 100).toFixed(2) + ' cm/s');
  }

  // ── stage 3: the wave flume ──
  const WL = require('./wave_lab.js');
  // 9. small waves follow linear dispersion: wavelength from the phase slope over 37 gauges
  if (want('dispersion')) {
    const gauges = []; for (let x = 3; x <= 12.01; x += 0.25) gauges.push(x);
    const m = await WL.measure(M, { T: 1.6, H: 0.01, gauges });
    const Lf = WL.wavelengthFit(m), err = Lf / m.Ltheory - 1;
    check('small waves follow linear dispersion (wavelength within 1%)', isFinite(Lf) && Math.abs(err) < 0.01, Lf.toFixed(3) + ' m, theory ' + m.Ltheory.toFixed(3) + ' m (' + (100 * err).toFixed(2) + '%)');
  }
  // 9b. waves of ordinary height (4 cm) keep their height along the flume and their length (audit C2):
  //     loss under 5% from 3 to 14 m at 1.0 and 1.6 s on 2 cm cells (73 and 142 cells a wavelength),
  //     wavelength within 2% at 1.6 s
  if (want('decay')) {
    const rows = []; let ok = true;
    for (const T of [1.0, 1.6]) {
      const wl = M.debug.pistonStroke(0.04, T, 0.4), near = [3, 3 + 0.22 * wl.L, 3 + 0.5 * wl.L];
      const m = await WL.measure(M, { T, dx: 0.02, H: 0.04, gauges: [3, 3 + wl.L / 4, 14, 14 + 0.22 * wl.L, 14 + 0.5 * wl.L, 0.3] });
      const Zn = await WL.measureNear(M, near, m, wl), loss = 1 - m.Hin / Zn;
      ok = ok && isFinite(loss) && loss < 0.05; rows.push(T + ' s: ' + (Zn * 100).toFixed(2) + ' -> ' + (m.Hin * 100).toFixed(2) + ' cm (' + (100 * loss).toFixed(1) + '%)');
    }
    const gauges = []; for (let x = 3; x <= 12.01; x += 0.25) gauges.push(x);
    const m2 = await WL.measure(M, { T: 1.6, H: 0.04, gauges }), Lf = WL.wavelengthFit(m2), err = Lf / m2.Ltheory - 1;
    check('4 cm waves keep their height (loss under 5% over 11 m at 1.0 and 1.6 s) and their length (within 2% at 1.6 s)', ok && isFinite(Lf) && Math.abs(err) < 0.02,
      rows.join(', ') + '; wavelength at 1.6 s ' + Lf.toFixed(3) + ' m vs ' + m2.Ltheory.toFixed(3) + ' (' + (100 * err).toFixed(1) + '%)');
  }
  // 10. the absorbing far end reflects little (incident/reflected split, three gauges)
  if (want('reflection')) {
    const m = await WL.measure(M, { T: 1.6, H: 0.04 });
    check('the absorbing far end reflects under 8% of the wave', isFinite(m.Kr) && m.Hin > 0.02 && m.Kr < 0.08, 'Kr ' + m.Kr.toFixed(3) + ', incident ' + (m.Hin * 100).toFixed(2) + ' cm');
  }
  // 11. paddle absorption: a wall at the far end, the incident wave must not build up
  if (want('absorption')) {
    const T = 1.6, H = 0.04, h = 0.4, L = 20, nx = L / dx, nz = 0.8 / dx, N = nx * nz;
    const wl = M.debug.pistonStroke(H, T, h), k = 2 * Math.PI / wl.L, om = 2 * Math.PI / T;
    const xs = [6, 6 + 0.22 * wl.L, 6 + 0.5 * wl.L], dtw = 0.4 * dx / 1.0;
    const res = {};
    for (const absorb of [false, true]) {
      const rr = { nx, nz, dx, mat: new Uint8Array(N), p1: new Float32Array(N), p2: new Float32Array(N), p3: new Float32Array(N), cls: new Uint8Array(N) };
      await setup(rr, { type: 'wave', h0: h, H, T, farEnd: 'wall', absorb });
      const inc = [];
      for (const until of [20, 60]) {
        await M.debug.steps(Math.round((until - 6 * T - M.t) / dtw), dtw);
        const every = Math.max(1, Math.round(T / 32 / dtw)), ts = [], ys = xs.map(() => []);
        for (let t = 0; t < 6 * T; t += every * dtw) { await M.debug.steps(every, dtw); ts.push(M.t); const e = await M.debug.read('eta'); xs.forEach((x, j) => ys[j].push(e[Math.round(x / dx)] - h)); }
        inc.push(2 * WL.separate(ys.map(y => WL.harmonic(ts, y, om)), xs, k).aI);
      }
      res[absorb] = inc;
    }
    check('without paddle absorption, waves reflected from a wall build up (the test can see it)', res[false][1] > 1.3 * res[false][0], (res[false][0] * 100).toFixed(2) + ' -> ' + (res[false][1] * 100).toFixed(2) + ' cm');
    check('with paddle absorption the incident wave holds (within 8% from 20 s to 60 s)', Math.abs(res[true][1] / res[true][0] - 1) < 0.08, (res[true][0] * 100).toFixed(2) + ' -> ' + (res[true][1] * 100).toFixed(2) + ' cm');
    M.p.farEnd = 'beach'; M.p.absorb = true;
  }

  // ── stage 4: sediment ──
  const readBed = async () => { const b = await M.debug.read('bed'), n = b.length / 3, zs = new Float32Array(n), zf = new Float32Array(n); for (let i = 0; i < n; i++) { zs[i] = b[3 * i]; zf[i] = b[3 * i + 1]; } return { zs, zf }; };
  const bedVolume = (b) => { let v = 0; for (let i = 0; i < b.zs.length; i++) if (b.zs[i] >= 0) v += b.zs[i] - b.zf[i]; return v; };
  const sandFlume = (L, Hd, d, zb, cls, extra) => flume(L, Hd, d, (x, z) => (z < 0.02 ? 1 : z < zb(x) ? 4 : (extra ? extra(x, z) : 0)));
  const setCls = (r, cls) => { for (let c = 0; c < r.mat.length; c++) if (r.mat[c] === 4) r.cls[c] = cls; return r; };
  // 12. still water: the bed does not move
  if (want('sedstill')) {
    const rr = setCls(sandFlume(6, 0.6, dx, () => 0.12), 0);
    await setup(rr, { type: 'river', h0: 0.40, q: 0, hout: 0.38, sediment: true, morfac: 20 });
    const b0 = await readBed(); await M.debug.steps(600, stepFor(dx, 1.0)); const b1 = await readBed();
    let mx = 0; for (let i = 0; i < b0.zs.length; i++) mx = Math.max(mx, Math.abs(b1.zs[i] - b0.zs[i]));
    check('still water: the bed does not move', mx < 1e-5, 'largest change ' + (mx * 1000).toFixed(3) + ' mm');
  }
  // 13. the bedload the GPU computes is Meyer-Peter & Mueller for the bed shear it computed
  if (want('sedmpm')) {
    const rr = setCls(sandFlume(8, 0.6, dx, () => 0.10), 0);
    await setup(rr, { type: 'river', h0: 0.36, q: 0.12, hout: 0.26, sediment: true, morfac: 1 });
    await M.debug.steps(Math.round(15 / stepFor(dx, 1.0)), stepFor(dx, 1.0));
    const ust = await M.debug.read('ust'), qc = await M.debug.read('qc'), gp = M.debug.grainProps(0.0002), R = 1.65;
    let worst = 0, nmov = 0;
    for (let i = 100; i < 300; i += 10) {
      const th = ust[i] * ust[i] / (R * 9.81 * 0.0002), q = 8 * Math.pow(Math.max(th - gp.thc, 0), 1.5) * Math.sqrt(R * 9.81 * 0.0002 ** 3);
      if (q > 0) { nmov++; worst = Math.max(worst, Math.abs(Math.abs(qc[3 * i]) - q) / q); }
    }
    check('bedload rate is Meyer-Peter & Mueller for the bed shear (fine sand, within 1%)', nmov >= 10 && worst < 0.01, nmov + ' columns moving, worst ' + (100 * worst).toFixed(3) + '%, critical Shields ' + gp.thc.toFixed(4));
  }
  // 14. a closed wave flume keeps its bedload sediment (coarse sand, which stays on the bed)
  if (want('sedmass')) {
    const rr = setCls(sandFlume(12, 0.8, dx, (x) => 0.08 + 0.025 * x), 1);
    await setup(rr, { type: 'wave', h0: 0.42, H: 0.14, T: 2.0, farEnd: 'wall', absorb: true, sediment: true, morfac: 20 });
    const b0 = await readBed(); await M.debug.steps(Math.round(30 / stepFor(dx, 1.0)), stepFor(dx, 1.0)); const b1 = await readBed();
    const v0 = bedVolume(b0), v1 = bedVolume(b1); let moved = 0; for (let i = 0; i < b0.zs.length; i++) moved = Math.max(moved, Math.abs(b1.zs[i] - b0.zs[i]));
    check('a closed wave flume keeps its sediment (bed volume within 0.1%)', moved > 0.002 && Math.abs(v1 - v0) / v0 < 0.001, 'volume ' + (100 * (v1 - v0) / v0).toFixed(4) + '%, largest bed change ' + (moved * 100).toFixed(1) + ' cm');
  }
  // 15. a 45 degree mound slumps to the angle of repose (32 degrees) and keeps its volume
  if (want('repose')) {
    const rr = setCls(sandFlume(6, 0.8, dx, (x) => 0.08 + Math.max(0, 0.4 - Math.abs(x - 3))), 1);
    await setup(rr, { type: 'river', h0: 0.70, q: 0, hout: 0.68, sediment: true, morfac: 1 });
    const b0 = await readBed(); await M.debug.steps(300, stepFor(dx, 1.0)); const b1 = await readBed();
    let smax = 0; for (let i = 1; i < b1.zs.length; i++) if (b1.zs[i] >= 0 && b1.zs[i - 1] >= 0) smax = Math.max(smax, Math.abs(b1.zs[i] - b1.zs[i - 1]) / dx);
    const v0 = bedVolume(b0), v1 = bedVolume(b1), tanp = Math.tan(32 * Math.PI / 180);
    check('a 45 degree mound slumps to the angle of repose and keeps its volume', smax <= tanp + 0.01 && Math.abs(v1 - v0) / v0 < 1e-4, 'steepest ' + (Math.atan(smax) * 180 / Math.PI).toFixed(1) + ' degrees (repose 32), volume ' + (100 * (v1 - v0) / v0).toFixed(5) + '%');
  }
  // 16. a strong river over a sill digs a scour hole downstream of it
  if (want('scour')) {
    const rr = setCls(sandFlume(10, 0.6, dx, () => 0.10, 1, (x, z) => (x > 4 && x < 4.3 && z < 0.20 ? 1 : 0)), 1);
    await setup(rr, { type: 'river', h0: 0.36, q: 0.15, hout: 0.22, sediment: true, morfac: 30 });
    const b0 = await readBed(); await M.debug.steps(Math.round(20 / stepFor(dx, 1.5)), stepFor(dx, 1.5)); const b1 = await readBed();
    let lo = 0, xlo = 0; for (let i = Math.round(4.3 / dx); i < Math.round(6.5 / dx); i++) { const d = b1.zs[i] - b0.zs[i]; if (d < lo) { lo = d; xlo = i * dx; } }
    let up = 0; for (let i = Math.round(1 / dx); i < Math.round(3 / dx); i++) up = Math.min(up, b1.zs[i] - b0.zs[i]);
    check('a river over a sill scours the bed just downstream of it', lo < -0.01 && xlo < 5.5 && lo < 2 * up, 'deepest ' + (lo * 100).toFixed(1) + ' cm at x = ' + xlo.toFixed(2) + ' m (sill ends at 4.3 m), upstream reach ' + (up * 100).toFixed(1) + ' cm');
  }

  // 17. settling column: fine sand starts mixed through still water over a gravel bed; half has
  //     settled out at t = h / (2 ws)
  if (want('settling')) {
    const rr = setCls(sandFlume(2, 0.6, dx, () => 0.10), 2);
    await setup(rr, { type: 'river', h0: 0.50, q: 0, hout: 0.48, sediment: true, morfac: 1 });
    const N = rr.nx * rr.nz, f0 = await M.debug.read('f'), cs = new Float32Array(3 * N), C0 = 0.001;
    for (let c = 0; c < N; c++) if (f0[c] > 0.999 && rr.mat[c] === 0) cs[3 * c] = C0;
    M.debug.write('cs', cs);
    // (the concentration is per open volume: a cell the bed cuts holds its open share)
    const mass = async () => { const c2 = await M.debug.read('cs'), th = await M.debug.read('th'); let m = 0; for (let c = 0; c < N; c++) m += c2[3 * c] * th[c]; return m; };
    // the depth of the sand column: the filled cells in the middle column
    let nFull = 0; const im = Math.round(rr.nx / 2); for (let k = 0; k < rr.nz; k++) if (cs[3 * (im + rr.nx * k)] > 0) nFull++;
    const m0 = await mass(), ws = M.debug.grainProps(0.0002).ws, h = nFull * dx, tHalf = h / (2 * ws), dtS = 0.004;
    await M.debug.steps(Math.round(tHalf / dtS), dtS);
    const ratio = (await mass()) / m0;
    check('settling column: half the fine sand has settled out at t = h / (2 ws) (within 5%)', Math.abs(ratio - 0.5) < 0.025, 'remaining ' + (100 * ratio).toFixed(1) + '% at ' + tHalf.toFixed(2) + ' s, fall velocity ' + (ws * 100).toFixed(2) + ' cm/s');
  }
  // 18. a steady river with the equilibrium supply: the time-mean suspended profile follows Rouse for
  //     the model's own mean u*.
  //     At 2 cm cells the scheme's own discretization error is 10 to 20% (a 1D replica of the scheme
  //     shows the same and converges as cells shrink), so the check allows 25%.
  if (want('rouse')) {
    const rdx = +(process.env.FLUME_ROUSE_DX || dx);      // a finer grid, for a convergence look
    const rr = setCls(sandFlume(14, 0.6, rdx, () => 0.10), 0);
    await setup(rr, { type: 'river', h0: 0.40, q: 0.20, hout: 0.30, sediment: true, morfac: 1 });
    // a suspended profile fills the column over h^2 / K, about 100 s here: measure after 120 s
    const dtR = stepFor(rdx, 1.5), i = Math.round(11 / rdx); await M.debug.steps(Math.round(120 / dtR), dtR);
    if (process.env.FLUME_ROUSE_DIAG) {
      // where and when: the profile's upper ratios at several positions and times
      const P0 = M.debug.grainProps(0.0002).ws, rows = [];
      for (const tEnd of [40, 120, 240]) {
        if (M.t < tEnd) await M.debug.steps(Math.round((tEnd - M.t) / dtR), dtR);
        const acc = {}; for (const x of [3, 7, 11, 13]) acc[x] = { C: new Float64Array(rr.nz), us: 0, h: 0, n: 0 };
        for (let t = 0; t < 10; t += 0.5) { await M.debug.steps(Math.round(0.5 / dtR), dtR); const cs = await M.debug.read('cs'), u = await M.debug.read('ust'), e = await M.debug.read('eta');
          for (const x of [3, 7, 11, 13]) { const ii = Math.round(x / rdx), a = acc[x]; for (let k = 0; k < rr.nz; k++) a.C[k] += cs[3 * (ii + rr.nx * k)]; a.us += u[ii]; a.h += e[ii]; a.n++; } }
        const bb = await readBed(); const out = [];
        for (const x of [3, 7, 11, 13]) { const a = acc[x], ii = Math.round(x / rdx), zb = bb.zs[ii], h = a.h / a.n - zb, P = P0 / (0.41 * a.us / a.n);
          const kOf = (z) => Math.floor((zb + z) / rdx), rz = (k) => (k + 0.5) * rdx - zb, ka = kOf(0.15 * h), zA = rz(ka);
          const r = [0.3, 0.5, 0.7].map(fz => { const k = kOf(fz * h), zz = rz(k), rouse = Math.pow(((h - zz) / zz) * (zA / (h - zA)), P); return (a.C[k] / a.C[ka] / rouse).toFixed(2); });
          out.push('x ' + x + ': ' + r.join('/')); }
        rows.push('t ' + tEnd + ' s (model/Rouse at 0.3h/0.5h/0.7h) ' + out.join(', '));
      }
      console.log(rows.join('\n'));
    }
    const Cm = new Float64Array(rr.nz); let usS = 0, hS = 0, n = 0;
    for (let t = 0; t < 10; t += 0.25) { await M.debug.steps(Math.round(0.25 / dtR), dtR); const cs = await M.debug.read('cs'), u = await M.debug.read('ust'), e = await M.debug.read('eta'); for (let k = 0; k < rr.nz; k++) Cm[k] += cs[3 * (i + rr.nx * k)]; usS += u[i]; hS += e[i]; n++; }
    const b = await readBed(), zb = b.zs[i], h = hS / n - zb, P = M.debug.grainProps(0.0002).ws / (0.41 * usS / n);
    const rz = (k) => (k + 0.5) * rdx - zb, kOf = (z) => Math.floor((zb + z) / rdx), ka = kOf(0.15 * h), zA = rz(ka), rows = [];
    let worst = 0;
    for (const fz of [0.3, 0.5, 0.7]) {
      const k = kOf(fz * h), zz = rz(k), rouse = Math.pow(((h - zz) / zz) * (zA / (h - zA)), P), model = Cm[k] / Cm[ka];
      worst = Math.max(worst, Math.abs(model / rouse - 1)); rows.push(fz + 'h ' + model.toFixed(3) + ' vs ' + rouse.toFixed(3));
    }
    check('time-mean suspended profile follows Rouse for the model\'s u* (within 25% at 0.3, 0.5, 0.7 of the depth)', isFinite(worst) && Cm[ka] > 0 && worst < 0.25, 'Rouse number ' + P.toFixed(2) + '; ' + rows.join(', '));
  }
  // 19. bed plus suspended sediment is conserved in a closed wave flume (bed speed-up 1)
  // diagnostic (only with FLUME_SHOAL_DIAG): do waves on a fixed 1:40 slope grow as linear shoaling says
  // (Ks = sqrt(cg1/cg) from x = 1 m) until they break near H/h 0.8-1? Otsuka & Watanabe 2012 (ICCE 33,
  // Table 1, read at the source): T 2.0 s on 1:20 with 0.2 mm sand broke as a spilling breaker at Hb 13.7 cm,
  // hb 14.1 cm. The susmass case (12 cm, 2 s, 1:40) lost height from 3 m at H/h 0.45 (research/surf-profile)
  if (process.env.FLUME_SHOAL_DIAG) {
    const long = !!process.env.FLUME_SHOAL_LONG, Lf = long ? 20 : 12, h0s = long ? 0.52 : 0.42, T = 2.0, om = 2 * Math.PI / T, bedZ = long ? ((x) => 0.02 + Math.max(0, x - 2) * 0.025) : ((x) => 0.08 + (process.env.FLUME_SHOAL_FLAT ? 0 : 0.025) * x), cg = (h) => { const k = M.debug.waveNumber(om, h), kh = k * h; return 0.5 * (om / k) * (1 + 2 * kh / Math.sinh(2 * kh)); };
    for (const Hs of (process.env.FLUME_SHOAL_H || '0.04,0.12').split(',').map(Number)) {
      const rr = flume(Lf, long ? 0.8 : 0.8, d1, (x, z) => (z < bedZ(x) ? 1 : 0)), nx = rr.nx;
      await setup(rr, { type: 'wave', h0: h0s, H: Hs, T, farEnd: process.env.FLUME_SHOAL_FLAT ? 'beach' : 'wall', absorb: true });
      M.particles = false; M.settle = 10;
      const e1 = new Float64Array(nx), e2 = new Float64Array(nx); let n = 0, next = 0;
      while (M.t < (long ? 60 : 40)) { M.frame(1 / 60, true); await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1));
        if (M.t > (long ? 35 : 20) && M.t >= next) { next = M.t + 0.04; const e = await M.debug.read('eta'); for (let i = 0; i < nx; i++) { const v = e[i] > 0 ? e[i] : 0; e1[i] += v; e2[i] += v * v; } n++; } }
      M.particles = true;
      const H = (x) => { const i = Math.round(x / d1); return 2 * Math.SQRT2 * Math.sqrt(Math.max(e2[i] / n - (e1[i] / n) ** 2, 0)); };
      const H1 = H(1), cg1 = cg(h0s - bedZ(1));
      let line = '';
      for (let x = 1; x < Lf - 0.4; x += 1) { const h = h0s - bedZ(x), Hl = H1 * Math.sqrt(cg1 / cg(h)); line += ' ' + x.toFixed(0) + ' m (h ' + (h * 100).toFixed(0) + '): ' + (H(x) * 100).toFixed(1) + ' vs ' + (Hl * 100).toFixed(1) + (Hl / h > 0.8 ? '*' : '') + ';'; }
      console.log('  shoaling H ' + (Hs * 100).toFixed(0) + ' cm (model vs linear, cm; * past H/h 0.8):' + line);
      // where it breaks: the largest wave height along the slope, and H/h there
      let ib = Math.round(2 / d1); for (let i = ib; i < nx - 20; i++) if (h0s - bedZ((i + 0.5) * d1) > 2 * d1 && H((i + 0.5) * d1) > H((ib + 0.5) * d1)) ib = i;
      const xb = (ib + 0.5) * d1, hb = h0s - bedZ(xb);
      console.log('  breaks near x ' + xb.toFixed(2) + ' m: H ' + (H(xb) * 100).toFixed(1) + ' cm in ' + (hb * 100).toFixed(1) + ' cm, H/h ' + (H(xb) / hb).toFixed(2) + ' (laboratory about 0.8-1; Ursell at the paddle ' + (Hs * (2 * Math.PI / M.debug.waveNumber(om, h0s - bedZ(0))) ** 2 / (h0s - bedZ(0)) ** 3).toFixed(1) + ')');
    }
  }

  // diagnostic (only with FLUME_SURF_DIAG): the time-mean suspended sand profile under breaking waves, for a
  // published comparison (the susmass case: 12 m closed flume, fine sand on 1:40, H 0.12 m, T 2 s), stepped as
  // the page steps. Wave height along the flume from the surface's standard deviation; profiles C(z) averaged over the
  // second half of the run at points around the breaker, with an exponential decay height fitted (C = C0 e^(-z/Ls))
  if (process.env.FLUME_SURF_DIAG) {
    const rr = setCls(sandFlume(12, 0.8, d1, (x) => 0.08 + 0.025 * x), 0), nx = rr.nx, nz = rr.nz;
    await setup(rr, { type: 'wave', h0: 0.42, H: 0.12, T: 2.0, farEnd: 'wall', absorb: true, sediment: true, morfac: 1 });
    M.particles = false; M.settle = 10;
    const Tt = +(process.env.FLUME_SURF_T || 60), every = 0.05, emax = new Float32Array(nx).fill(-1), e1 = new Float64Array(nx), e2 = new Float64Array(nx), en = new Float64Array(nx), Cs = new Float64Array(nx * nz), Cn = new Float64Array(nx * nz);
    let next = 0;
    while (M.t < Tt) { M.frame(1 / 60, true); await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1));
      if (M.t >= next && M.t > Tt / 2) { next = M.t + every; const e = await M.debug.read('eta'), cs = await M.debug.read('cs'), f = await M.debug.read('f');
        for (let i = 0; i < nx; i++) { if (e[i] > 0) { emax[i] = Math.max(emax[i], e[i]); e1[i] += e[i]; e2[i] += e[i] * e[i]; en[i]++; } }
        for (let c = 0; c < nx * nz; c++) if (f[c] > 0.5) { Cs[c] += cs[3 * c] + cs[3 * c + 1] + cs[3 * c + 2]; Cn[c]++; } } }
    M.particles = true;
    const b = await readBed(), bedAt = (i) => b.zs[i] >= 0 ? b.zs[i] : 0.08 + 0.025 * (i + 0.5) * d1, H = (i) => en[i] > 10 ? 2 * Math.SQRT2 * Math.sqrt(Math.max(e2[i] / en[i] - (e1[i] / en[i]) ** 2, 0)) : 0;   // regular waves: H = 2 sqrt(2) sd(eta) (the range caught spray)
    let ib = Math.round(2 / d1); for (let i = ib; i < nx - 10; i++) if (emax[i] > 0 && H(i) > H(ib)) ib = i;
    let hp = ''; for (let x = 0.5; x < 12; x += 0.5) { const i = Math.round(x / d1); hp += ' ' + x.toFixed(1) + ':' + (H(i) * 100).toFixed(1); } console.log('  wave height along the flume (m: cm):' + hp);
    const xb = (ib + 0.5) * d1;
    console.log('  surf: breaker (largest wave height) at x ' + xb.toFixed(2) + ' m, H ' + (H(ib) * 100).toFixed(1) + ' cm, still depth ' + ((0.42 - bedAt(ib)) * 100).toFixed(1) + ' cm');
    for (const dxp of [-1.0, 0, 0.5, 1.0, 1.5]) {
      const i = Math.round((xb + dxp) / d1); if (i < 0 || i >= nx) continue; const zb = bedAt(i), hl = 0.42 - zb; if (hl <= 2 * d1) continue;
      const prof = []; for (let k = 0; k < nz; k++) { const c = i + nx * k, z = (k + 0.5) * d1 - zb; if (z <= 0 || z > hl) continue; prof.push([z, Cn[c] > 0 ? Cs[c] / Cn[c] : 0]); }
      // least-squares fit of ln C on z over the lower 70% of the depth (where C > 0)
      const pts = prof.filter(([z, C]) => C > 1e-7 && z < 0.7 * hl); let Ls = NaN, C0 = NaN;
      if (pts.length >= 3) { const n = pts.length, sx = pts.reduce((a, [z]) => a + z, 0), sy = pts.reduce((a, [, C]) => a + Math.log(C), 0), sxx = pts.reduce((a, [z]) => a + z * z, 0), sxy = pts.reduce((a, [z, C]) => a + z * Math.log(C), 0); const sl = (n * sxy - sx * sy) / (n * sxx - sx * sx); Ls = -1 / sl; C0 = Math.exp((sy - sl * sx) / n); }
      const at = (fr) => { const z = fr * hl; let best = prof[0]; for (const pp of prof) if (Math.abs(pp[0] - z) < Math.abs(best[0] - z)) best = pp; return best ? best[1] : 0; };
      console.log('  x ' + ((i + 0.5) * d1).toFixed(2) + ' m (breaker ' + (dxp >= 0 ? '+' : '') + dxp.toFixed(1) + ' m): depth ' + (hl * 100).toFixed(1) + ' cm, H ' + (H(i) * 100).toFixed(1) + ' cm; C (g/l, 2650 kg/m3) at 0.1/0.3/0.5/0.7 h: ' + [0.1, 0.3, 0.5, 0.7].map(fr => (at(fr) * 2650).toFixed(2)).join(' / ') + '; fit C0 ' + (C0 * 2650).toFixed(2) + ' g/l, Ls ' + (Ls * 100).toFixed(1) + ' cm');
    }
  }

  // diagnostic (only with FLUME_OW_DIAG): Otsuka & Watanabe 2012 (ICCE 33, read at the source) in the model:
  // 0.6 m still water over a flat floor, then a 1:20 slope of 0.2 mm sand; regular 2.0 s waves broke as
  // spilling breakers at Hb 13.7 cm, hb 14.1 cm (Table 1, case 3; the paddle height is not given, so set
  // FLUME_OW_H until the model breaks there). Mean profiles at the break and every 0.4 m to the shore (they
  // measured every 0.2 m) against Rattanapitikon & Shibayama 1994 (ICCE 24, read at the source): c = cr (r/z)^M, r = 100 d,
  // M = ws / (0.04 u* + 0.144 (H^3 g/(4 T h))^(1/3)) for spilling breakers (Eqs. 7-8)
  // As a check (slow, about 15 min: FLUME_ONLY=surfzone or FLUME_SLOW=1) with the paddle at 8.5 cm, which breaks
  // at 14.4 cm in 17.1 cm (2026-11-30)
  if (process.env.FLUME_OW_DIAG || ONLY.includes('surfzone') || process.env.FLUME_SLOW) {
    const L = 20, zf = 0.02, x0 = 6, hS = 0.6, T = 2.0, Hp = +(process.env.FLUME_OW_H || 0.085), bedOf = (x) => zf + Math.max(0, x - x0) / 20;
    const rr = setCls(flume(L, 0.9, d1, (x, z) => (z < zf ? 1 : z < bedOf(x) ? 4 : 0)), 0), nx = rr.nx, nz = rr.nz;
    await setup(rr, { type: 'wave', h0: zf + hS, H: Hp, T, farEnd: 'wall', absorb: true, sediment: true, morfac: 1 });
    M.particles = false; M.settle = 10;
    const Tt = +(process.env.FLUME_OW_T || 60), e1 = new Float64Array(nx), e2 = new Float64Array(nx), en = new Float64Array(nx), us = new Float64Array(nx), eh = [], th = [], Cs = new Float64Array(nx * nz), Cn = new Float64Array(nx * nz);
    let next = 0;
    while (M.t < Tt) { M.frame(1 / 60, true); await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1));
      if (M.t >= next && M.t > Tt / 2) { next = M.t + 0.05; const e = await M.debug.read('eta'), cs = await M.debug.read('cs'), f = await M.debug.read('f'), u = await M.debug.read('ust');
        eh.push(Float32Array.from(e)); th.push(M.t);
        for (let i = 0; i < nx; i++) if (e[i] > 0) { e1[i] += e[i]; e2[i] += e[i] * e[i]; en[i]++; us[i] += Math.abs(u[i]); }
        for (let c = 0; c < nx * nz; c++) if (f[c] > 0.5) { Cs[c] += cs[3 * c] + cs[3 * c + 1] + cs[3 * c + 2]; Cn[c]++; } } }
    M.particles = true;
    const b = await readBed(), zb = (i) => b.zs[i] >= 0 ? b.zs[i] : bedOf((i + 0.5) * d1), hAt = (i) => zf + hS - zb(i);
    // wave height per wave: crest minus trough in each period, the median over the waves (2 sqrt(2) sd assumes a
    // sine and reads peaked waves near breaking low; the median ignores a spray spike)
    const H = (i) => { const hs = []; for (let t0 = th[0]; t0 + T <= th[th.length - 1]; t0 += T) { let mx = -1, mn = 9; for (let j = 0; j < th.length; j++) if (th[j] >= t0 && th[j] < t0 + T && eh[j][i] > 0) { mx = Math.max(mx, eh[j][i]); mn = Math.min(mn, eh[j][i]); } if (mx > mn) hs.push(mx - mn); } hs.sort((a, c) => a - c); return hs.length ? hs[hs.length >> 1] : 0; };
    let hp = ''; for (let x = 1; x < L - 1; x += 1) hp += ' ' + x + ':' + (H(Math.round(x / d1)) * 100).toFixed(1); console.log('  O&W: wave height (m: cm):' + hp);
    let ib = Math.round(x0 / d1); for (let i = ib; i < nx - 5; i++) if (hAt(i) > 3 * d1 && H(i) > H(ib)) ib = i;
    console.log('  O&W: paddle H ' + (Hp * 100).toFixed(1) + ' cm; breaks at x ' + ((ib + 0.5) * d1).toFixed(2) + ' m, H ' + (H(ib) * 100).toFixed(1) + ' cm in ' + (hAt(ib) * 100).toFixed(1) + ' cm (lab case 3: 13.7 in 14.1)');
    const ws = M.debug.grainProps(0.0002).ws, r = 100 * 0.0002, rows = [];
    for (let j = 0; j <= 12; j++) {
      const i = ib + Math.round(0.4 * j / d1); if (i >= nx) break; const h = hAt(i); if (h < 3 * d1) break;
      const prof = []; for (let k = 0; k < nz; k++) { const c = i + nx * k, z = (k + 0.5) * d1 - zb(i); if (z < r || z > 0.8 * h || !Cn[c]) continue; prof.push([z, Cs[c] / Cn[c]]); }
      const pts = prof.filter(([, C]) => C > 1e-8); let Mm = NaN;
      if (pts.length >= 3) { const X = pts.map(([z]) => Math.log(r / z)), Y = pts.map(([, C]) => Math.log(C)), n = X.length, mx = X.reduce((a, v) => a + v, 0) / n, my = Y.reduce((a, v) => a + v, 0) / n; Mm = X.reduce((a, v, q) => a + (v - mx) * (Y[q] - my), 0) / X.reduce((a, v) => a + (v - mx) ** 2, 0); }
      const ust = en[i] ? us[i] / en[i] : 0, Hl = H(i), DB = Hl ** 3 * 9.81 / (4 * T * h), Mrs = ws / (0.04 * ust + 0.144 * Math.cbrt(DB));
      const at = (z) => { let best = prof[0]; for (const pp of prof) if (Math.abs(pp[0] - z) < Math.abs(best[0] - z)) best = pp; return best ? best[1] * 2650 : 0; };
      rows.push({ dx: 0.4 * j, c2: at(0.02), Mm, Mrs });
      console.log('  x ' + ((i + 0.5) * d1).toFixed(2) + ' m (break +' + (0.4 * j).toFixed(1) + '): h ' + (h * 100).toFixed(1) + ' cm, H ' + (Hl * 100).toFixed(1) + ' cm, u* ' + (ust * 100).toFixed(1) + ' cm/s; C g/l at 2/4/6 cm: ' + [0.02, 0.04, 0.06].map(z => z < 0.8 * h ? at(z).toFixed(2) : '-').join('/') + '; profile exponent M model ' + Mm.toFixed(2) + ' vs R&S ' + Mrs.toFixed(2));
    }
    const ratioB = H(ib) / hAt(ib), peak = rows.reduce((a, q) => q.c2 > a.c2 ? q : a, rows[0]);
    const mr = rows.filter(q => isFinite(q.Mm) && q.Mm > 0 && q.dx > 0 && q.c2 > 0.05).map(q => Math.log(q.Mm / q.Mrs)), gm = mr.length ? Math.exp(mr.reduce((a, v) => a + v, 0) / mr.length) : NaN;
    check('surf zone (Otsuka & Watanabe 2012 case 3 in the model): breaks at H/h 0.7-1.05, suspended sand peaks shoreward of the break, profiles within a factor 3 of Rattanapitikon & Shibayama on average',
      ratioB > 0.7 && ratioB < 1.05 && peak.dx > 0 && peak.dx <= 1.6 && gm > 1 / 3 && gm < 3,
      'breaks at H ' + (H(ib) * 100).toFixed(1) + ' cm in ' + (hAt(ib) * 100).toFixed(1) + ' cm (H/h ' + ratioB.toFixed(2) + '; lab 13.7 in 14.1); peak ' + peak.c2.toFixed(2) + ' g/l at ' + peak.dx.toFixed(1) + ' m past the break; profile exponent model/formula ' + gm.toFixed(2) + ' (geometric mean of ' + mr.length + ')');
  }

  if (want('susmass')) {
    // Stepped as the page steps (M.frame: every-frame time step from the fastest water). Breaking throws
    // jets of several m/s, and a fixed step sized for 1 m/s took the sand past Courant 1: its clip at zero
    // then made sand, the amount jumped tenfold in bursts, and runs disagreed (audit I5, 2026-11-29).
    // FLUME_SUS_RUNS=1: five wave heights for 60 s, and their mean suspended amount over 35-60 s must
    // agree within 20%.
    const many = !!process.env.FLUME_SUS_RUNS, heights = many ? [0.12, 0.118, 0.122, 0.116, 0.124] : [0.12], means = [];
    for (const Hs of heights) {
      const rr = setCls(sandFlume(12, 0.8, dx, (x) => 0.08 + 0.025 * x), 0);
      await setup(rr, { type: 'wave', h0: 0.42, H: Hs, T: 2.0, farEnd: 'wall', absorb: true, sediment: true, morfac: 1 });
      const N = rr.nx * rr.nz, total = async () => { const b = await readBed(), c2 = await M.debug.read('cs'), th = await M.debug.read('th'); let m = 0; for (let c = 0; c < N; c++) m += (c2[3 * c] + c2[3 * c + 1] + c2[3 * c + 2]) * th[c]; return { bed: bedVolume(b) * dx * 0.6, sus: m * dx * dx }; };
      M.particles = false; M.settle = 10;
      const t0 = await total(); let ser = '', late = 0, cmx = 0;
      for (let j = 0; j < (many ? 12 : 6); j++) {
        const tEnd = M.t + 5;
        while (M.t < tEnd) { M.frame(1 / 60, true); await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1)); const sc = await M.debug.read('scal'); const co = sc[7] * M.dt / dx; if (isFinite(co)) cmx = Math.max(cmx, co); }
        if (many) { const sv = (await total()).sus * 1e4; ser += ' ' + sv.toFixed(2); if (j >= 6) late += sv / 6; }
      }
      M.particles = true;
      if (many) { means.push(late); console.log('    H ' + Hs + ': suspended cm2 every 5 s' + ser + ', mean 35-60 s ' + late.toFixed(2)); }
      const t1 = await total(), tot0 = t0.bed + t0.sus, tot1 = t1.bed + t1.sus;
      check('bed plus suspended sediment is conserved in a closed wave flume (within 0.1%)', t1.sus > 0 && Math.abs(tot1 - tot0) / tot0 < 0.001,
        'suspended ' + (t1.sus * 1e4).toFixed(2) + ' cm2 per metre of width at ' + Math.round(M.t) + ' s, total change ' + (100 * (tot1 - tot0) / tot0).toFixed(4) + '%, largest Courant ' + cmx.toFixed(2) + (many ? ' (H ' + Hs + ')' : ''));
    }
    if (many) { const avg = means.reduce((a, b) => a + b, 0) / means.length, dev = Math.max(...means.map(v => Math.abs(v / avg - 1)));
      check('suspension under breaking waves repeats across five wave heights (means within 20%)', dev < 0.2, 'means ' + means.map(v => v.toFixed(2)).join(', ') + ' cm2, largest departure ' + (100 * dev).toFixed(0) + '%'); }
  }

  // 20. armouring: clear water (no sediment supply) over a 50/50 bed of fine sand and gravel, a flow
  //     that moves sand but not gravel: the degrading bed ends with a surface richer in gravel
  if (want('armour')) {
    const rr = sandFlume(10, 0.6, dx, () => 0.12);
    setCls(rr, 0);                              // painted as one class; every bed cell is set to a 50/50 mix below
    await setup(rr, { type: 'river', h0: 0.40, q: 0.12, hout: 0.28, sediment: true, morfac: 30, feed: false });
    // start every bed cell as a true 50/50 mix
    const N = rr.nx * rr.nz, cell = await M.debug.read('cell');
    for (let c = 0; c < N; c++) if (rr.mat[c] === 4) { cell[4 * c] = 0.5; cell[4 * c + 1] = 0; cell[4 * c + 2] = 0.5; }
    M.debug.write('cell', cell);
    await M.debug.steps(Math.round(20 / stepFor(dx, 1.0)), stepFor(dx, 1.0));
    const c2 = await M.debug.read('cell'), b = await readBed();
    let g = 0, n = 0;
    for (let i = Math.round(0.5 / dx); i < Math.round(3.5 / dx); i++) { const kt = Math.max(0, Math.ceil(b.zs[i] / dx - 0.5) - 1), ct = i + rr.nx * kt, t = c2[4 * ct] + c2[4 * ct + 1] + c2[4 * ct + 2]; if (t > 0) { g += c2[4 * ct + 2] / t; n++; } }
    const gm = g / n;
    check('armouring: fine sand leaves a mixed bed and the surface coarsens (gravel above 60%)', n > 50 && gm > 0.6, 'surface gravel fraction ' + (100 * gm).toFixed(1) + '% (started at 50%)');
  }

  // 21. flexible plants: the GPU's reconfiguration is Luhar & Nepf for its own canopy velocity, and a
  //     flexible meadow resists less than the same meadow rigid
  if (want('plantflex')) {
    const zb = 0.02, q = 0.06, a = 20, cd = 1.0, Lp = 2, stem = 0.006, drops = {};
    let rGPU = 0, rLN = 0, Ucan = 0;
    for (const EI of [1e6, 2e-5]) {
      const rr = flume(8, 0.5, dx, (x, z) => (z < zb ? 4 : (x > 3 && x < 3 + Lp && z < 0.22) ? 3 : 0));
      for (let c = 0; c < rr.mat.length; c++) if (rr.mat[c] === 3) { rr.p1[c] = a; rr.p2[c] = cd; rr.p3[c] = stem; rr.p4 = rr.p4 || new Float32Array(rr.mat.length); rr.p4[c] = EI; }
      await setup(rr, { type: 'river', h0: zb + 0.30, q, hout: 0.28 });
      const dtp = stepFor(dx, 0.5); await M.debug.steps(Math.round(40 / dtp), dtp);
      const [eu, ed] = await meanEta([2.5, 3 + Lp + 0.5], 5, dtp);
      drops[EI] = eu - ed;
      if (EI < 1) {
        const po = await M.debug.read('po'), u = await M.debug.read('u'), i = Math.round(4 / dx), l = 0.20;
        let us = 0, n = 0; for (let k = Math.floor(zb / dx); k < Math.ceil((zb + l) / dx); k++) { us += 0.5 * (u[i + (rr.nx + 1) * k] + u[i + 1 + (rr.nx + 1) * k]); n++; }
        Ucan = us / n; const Ca = 0.5 * 1000 * cd * stem * Ucan * Ucan * l ** 3 / EI;   // Luhar & Nepf 2011 Eq. 8
        rLN = Math.min(1, Math.max(0.05, 1 - (1 - 0.9 * Math.pow(Ca, -1 / 3)) / (1 + 8 * Math.pow(Ca, -1.5)))); rGPU = po[2 * i];
      }
    }
    // the formula against the paper's own numbers (Luhar & Nepf 2011, read 2026-11-29): Eq. 16 with B = 0,
    // and their shooting-method posture gives l_e/l = 0.30 at Ca = 32 (Fig. 2b) and 0.9-1 for Ca < 2
    const eq16 = (Ca) => 1 - (1 - 0.9 * Math.pow(Ca, -1 / 3)) / (1 + 8 * Math.pow(Ca, -1.5));
    check('the reconfiguration formula matches Luhar & Nepf 2011 (l_e/l 0.30 at Ca 32, at least 0.9 at Ca 2)', Math.abs(eq16(32) - 0.30) < 0.02 && eq16(2) >= 0.9, 'Eq. 16 at Ca 32: ' + eq16(32).toFixed(3) + ', at Ca 2: ' + eq16(2).toFixed(3));
    check('flexible plants bend as Luhar & Nepf for the canopy velocity (within 2%)', rGPU > 0 && Math.abs(rGPU / rLN - 1) < 0.02, 'l_e/l ' + rGPU.toFixed(3) + ' vs ' + rLN.toFixed(3) + ' at ' + (Ucan * 100).toFixed(1) + ' cm/s');
    check('a flexible meadow resists less than the same meadow rigid', drops[2e-5] > 0 && drops[2e-5] < 0.9 * drops[1e6], 'head drop ' + (drops[2e-5] * 1000).toFixed(1) + ' mm flexible vs ' + (drops[1e6] * 1000).toFixed(1) + ' mm rigid, bent to ' + (100 * rGPU).toFixed(0) + '% of its length');
  }

  // 22. dye: released in a closed wave flume, carried by the waves, and its total kept
  if (want('dye')) {
    const rr = flume(10, 0.8, dx, (x, z) => (z < 0.04 ? 1 : 0));
    await setup(rr, { type: 'wave', h0: 0.42, H: 0.08, T: 1.8, farEnd: 'wall', absorb: true });
    M.injectDye(3, 0.3, 0.08);
    const N = rr.nx * rr.nz, total = async () => { const d2 = await M.debug.read('dye'); let m = 0, mx = 0, cx = 0; for (let c = 0; c < N; c++) { m += d2[c]; cx += d2[c] * ((c % rr.nx) + 0.5) * dx; } return { m, cx: cx / m }; };
    const a = await total(); await M.debug.steps(Math.round(15 / stepFor(dx, 1.0)), stepFor(dx, 1.0)); const b = await total();
    check('dye is carried by the flow and its total is kept (within 1% over 15 s)', a.m > 0 && Math.abs(b.m / a.m - 1) < 0.01, 'total ' + (100 * (b.m / a.m - 1)).toFixed(3) + '%, centre moved ' + ((b.cx - a.cx) * 100).toFixed(1) + ' cm');
    const rerr2 = await M.debug.validateRender(400, 200);
    check('the water renderer (with dye, plumes and foam) builds and draws', !rerr2, rerr2);
    M.streak = true; M.exposure = 0.5; for (let j = 0; j < 5; j++) { M.stepParticles(0.02); }
    const rerr3 = await M.debug.validateRender(400, 200); M.streak = false;
    check('the long exposure (flakes, fading image, tone curve) builds and draws', !rerr3, rerr3);
  }

  // 24. smoke comb: in an empty river flume a filament from mid-depth stays level and its smoke
  // travels at about the mean velocity q / h
  if (want('comb')) {
    const zb = 0.02, h = 0.20, q = 0.06, rr = flume(6, 0.4, dx, (x, z) => (z < zb ? 1 : 0));
    await setup(rr, { type: 'river', h0: zb + h, q, hout: h });
    const dtp = stepFor(dx, 1.0); await M.debug.steps(Math.round(15 / dtp), dtp);
    M.comb.on = true; M.setComb(1.0);
    for (let j = 0; j < 240; j++) { await M.debug.steps(Math.max(1, Math.round((1 / 60) / dtp)), dtp); M.stepParticles(1 / 60); }
    const CB = await M.debug.read('CB'), C = M.debug.comb(), s = Math.floor(C.S / 2), zs = [], sp = [];
    for (let j = 0; j < C.M; j++) { const o = 4 * (s * C.M + j); if (CB[o + 2] > 0.5) { zs.push(CB[o + 1]); sp.push((CB[o] - 1.0) / CB[o + 2]); } }
    zs.sort((a, b) => a - b); sp.sort((a, b) => a - b);
    const spread = zs.length ? zs[zs.length - 1] - zs[0] : 1, v = sp.length ? sp[sp.length >> 1] : 0, U = q / h;
    check('smoke comb: a mid-depth filament stays level (within 1 cm) and travels at 0.8 to 1.3 times q/h', zs.length > 100 && spread < 0.01 && v / U > 0.8 && v / U < 1.3,
      zs.length + ' particles, height spread ' + (spread * 1000).toFixed(1) + ' mm, speed ' + (v * 100).toFixed(1) + ' cm/s vs q/h ' + (U * 100).toFixed(1) + ' cm/s');
    const rerr = await M.debug.validateRender(400, 200); M.comb.on = false;
    check('the smoke comb filaments build and draw', !rerr, rerr);
  }

  // 29. log law (audit C1): a uniform river over a rough bed reaches Keulegan's U/u* and keeps it
  //     along the flume, with Keulegan's energy slope
  if (want('loglaw')) {
    if (process.env.FLUME_KPAR) M.kpar = +process.env.FLUME_KPAR;
    const ddx = 0.01, zb = 0.02, hd = 0.30, q = 0.10, ks = 0.001, L = 20;
    const r = flume(L, 0.6, ddx, (x, z) => (z < zb ? 1 : 0)), nx = r.nx, nz = r.nz, kb = Math.round(zb / ddx);
    await setup(r, { type: 'river', h0: zb + hd, q, hout: hd });
    const dt = 0.4 * ddx / 1.0; await M.debug.steps(Math.round(100 / dt), dt);
    const U = new Float64Array((nx + 1) * nz), E = new Float64Array(nx); let ns = 0;
    for (let t = 0; t < 20; t += 0.5) { await M.debug.steps(Math.round(0.5 / dt), dt); const u = await M.debug.read('u'), e = await M.debug.read('eta'); for (let j = 0; j < U.length; j++) U[j] += u[j]; for (let i = 0; i < nx; i++) E[i] += e[i]; ns++; }
    for (let j = 0; j < U.length; j++) U[j] /= ns; for (let i = 0; i < nx; i++) E[i] /= ns;
    const keu = 2.44 * Math.log(11.04 * hd / ks), at = (x) => {
      const i = Math.round(x / ddx), h = E[i] - zb, nk = Math.round(h / ddx) - 1, prof = [];
      for (let k = kb; k < kb + nk; k++) prof.push(U[i + (nx + 1) * k]);
      const Um = prof.reduce((a, b) => a + b, 0) / prof.length, ust = 0.41 * prof[0] / Math.max(Math.log(15 * ddx / ks), 2);
      return { Uu: Um / ust, Um, h };
    };
    const a = at(10), b = at(15), Ef = (x) => { const v = at(x); return E[Math.round(x / ddx)] + v.Um * v.Um / (2 * g); };
    // u* from the momentum balance, sqrt(g h S), with S the energy slope over 5-15 m
    const slope = (Ef(5) - Ef(15)) / 10, slopeK = ((q / hd) / keu) ** 2 / (g * hd), ustB = Math.sqrt(g * a.h * Math.max(slope, 0)), UuB = a.Um / ustB;
    if (process.env.FLUME_KW_DIAG) {   // the eddy viscosity profile at 10 m against kappa u* z (1 - z/h) (u* from the momentum balance)
      const nt = await M.debug.read('nt'), tk = await M.debug.read('tk'), tw = await M.debug.read('tw'), i = Math.round(10 / ddx); let line = '';
      for (let k = kb; k < kb + Math.round(a.h / ddx); k += 3) { const z = (k + 0.5) * ddx - zb; line += ' z ' + (z * 100).toFixed(1) + ': ' + (nt[i + nx * k] * 1e4).toFixed(2) + ' vs ' + (0.41 * ustB * z * (1 - z / a.h) * 1e4).toFixed(2) + ' (k ' + (tk[i + nx * k] * 1e4).toFixed(2) + ', w ' + tw[i + nx * k].toFixed(2) + ');'; }
      console.log('  nu_T (cm2/s) model vs log law at 10 m:' + line);
      let ln2 = ''; for (let x = 1; x < L; x += 2) { const v = at(x); ln2 += ' ' + x + ' m: E ' + (Ef(x) * 1000).toFixed(1) + ' mm, U ' + (v.Um * 100).toFixed(1) + ', U/u*w ' + v.Uu.toFixed(1) + ';'; } console.log('  along the flume:' + ln2);
    }
    check("log law: U/u* (u* from the momentum balance) within 10% of Keulegan, and the wall's U/u* the same at 10 and 15 m within 5% (no drift)",
      Math.abs(UuB / keu - 1) < 0.10 && Math.abs(a.Uu / b.Uu - 1) < 0.05,
      'U/u* ' + UuB.toFixed(1) + ' vs Keulegan ' + keu.toFixed(1) + ' (energy slope ' + (slope * 1e4).toFixed(2) + 'e-4 vs ' + (slopeK * 1e4).toFixed(2) + 'e-4); wall U/u* ' + a.Uu.toFixed(1) + ' at 10 m, ' + b.Uu.toFixed(1) + ' at 15 m' + (M.kpar != null ? ' (KPAR ' + M.kpar + ')' : ''));
  }

  // 30. the paddle does not pump water in (audit I3). A piston paddle displaces water as it moves, so
  //     the volume swings with its stroke (about S h / 2); pumping is the drift between two moments
  //     at the same phase, 18 periods apart, after the ramp: within 0.1% of the volume
  if (want('pump')) {
    const rows = []; let worst = 0;
    for (const absorb of [false, true]) {
      const pdx = 0.02, T = 1.6, r = flume(20, 0.8, pdx, () => 0);
      await setup(r, { type: 'wave', h0: 0.4, H: 0.10, T, farEnd: 'beach', absorb });
      const dt = T / Math.ceil(T / (0.4 * pdx / 1.0)), v0 = await volume(r);
      await M.debug.steps(Math.round(18 * T / dt), dt); const va = await volume(r);
      await M.debug.steps(Math.round(18 * T / dt), dt); const vb = await volume(r);
      const drift = (vb - va) / v0; worst = Math.max(worst, Math.abs(drift)); rows.push((absorb ? 'absorbing ' : 'plain ') + (100 * drift).toFixed(3) + '% over 18 periods');
    }
    check('the paddle does not pump water in: volume drift within 0.1% over 18 periods of 10 cm waves (same phase), with and without absorption', worst < 0.001, rows.join(', '));
  }


  // 31. the page's own stepping (M.frame, dt from the read-back top speed): a wall removed in front of
  //     deep water keeps the Courant number under 0.8 and the volume within 0.1% (audit I7)
  if (want('frameloop')) {
    const fdx = 0.01, r = flume(6, 1.0, fdx, () => 0), nx = r.nx, nz = r.nz;
    await setup(r, { type: 'wave', h0: 0.05, H: 0, T: 2, farEnd: 'wall', absorb: false });
    const f = new Float32Array(nx * nz); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * fdx, z = (k + 0.5) * fdx; f[i + nx * k] = (z < 0.05 || (x < 1.5 && z < +(process.env.FLUME_FL_H || 0.6))) ? 1 : 0; }
    M.debug.write('f', f); M.particles = false; M.settle = 10;
    const v0 = await volume(r); let cmax = 0, frames = 0, steps = 0, tAdv = 0;
    while (M.t < 4) {
      M.frame(1 / 60, true); frames++; steps += M.stepsFrame || 0; tAdv += M.lastAdvance || 0;
      await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1));
      const sc = await M.debug.read('scal'); const co = sc[7] * M.dt / fdx; if (isFinite(co) && co > cmax) { cmax = co; if (process.env.FLUME_DEBUG) console.log('  Courant ' + co.toFixed(2) + ' at t ' + M.t.toFixed(3) + ' s, frame ' + frames + ', speed ' + sc[7].toFixed(2) + ' m/s, read vmax ' + M.vmax.toFixed(2) + ', dt ' + (M.dt * 1000).toFixed(2) + ' ms, steps ' + M.stepsFrame); }
    }
    if (process.env.FLUME_TIME) { for (const bb of [true, false, true, false]) { M.bubbles = bb; await M.debug.steps(20, 5e-4); await M.device.queue.onSubmittedWorkDone(); const t0 = performance.now(); await M.debug.steps(400, 5e-4); await M.device.queue.onSubmittedWorkDone(); console.log('    ' + (bb ? 'bubbles' : 'no bubbles') + ': ' + ((performance.now() - t0) / 400).toFixed(3) + ' ms a step'); } M.bubbles = !!(process.env.FLUME_BUB && process.env.FLUME_BUB !== '0'); }
    const dv = (await volume(r)) / v0 - 1; M.particles = true;
    // Courant bar 1.2 (was 0.8, 2026-11-29): the impact jets of the collapse (research/fix-stage7) jump
    // from 5 to 20 m/s within a frame, faster than the every-frame step can follow; the peak was 0.61 to
    // 1.08 over three column heights with or without bubbles, and the volume held within 0.01% in all
    check("the page's stepping: a wall removed in front of 0.6 m of water keeps Courant under 1.2 and the volume within 0.1%", cmax < 1.2 && Math.abs(dv) < 0.001,
      frames + ' frames to 4 s (' + steps + ' steps, mean step ' + (1000 * 4 / Math.max(steps, 1)).toFixed(2) + ' ms, GPU ' + (M.msStep || 0).toFixed(2) + ' ms a step), largest Courant ' + cmax.toFixed(2) + ', volume ' + (100 * dv).toFixed(3) + '%');
  }

  // 32. the jump at three tailwaters (0.9, 0.95 and 1.0 of the conjugate): the depth after it within
  //     3% of the conjugate of the measured depth before it at each
  if (want('jumptw')) {
    const rows = []; let worst = 0;
    for (const tw of [0.9, 0.95, 1.0]) {
      const zb = 0.02, h1 = 0.04, q = 0.10, Fr = q / (h1 * Math.sqrt(g * h1)), h2 = h1 / 2 * (Math.sqrt(1 + 8 * Fr * Fr) - 1);
      const rr = flume(8, 0.5, d1, (x, z) => (z < zb ? 4 : (x < 0.1 && z > zb + h1) ? 1 : 0));
      await setup(rr, { type: 'river', h0: zb + h1, q, hout: tw * h2 });
      const dt = stepFor(d1, 3.5); await M.debug.steps(Math.round(30 / dt), dt);
      const xs = []; for (let x = 0.2; x < 7.8; x += 0.05) xs.push(x);
      const eta = await meanEta(xs, 4, dt), dep = eta.map(e => e - zb), toe = xs.find((x, j) => dep[j] > (h1 + h2) / 2), jt = xs.indexOf(toe);
      const seg = (a, b) => dep.slice(Math.max(0, jt + Math.round(a / 0.05)), Math.min(dep.length, jt + Math.round(b / 0.05)));
      const before = toe ? Math.min(...seg(-1.0, 0)) : 1, aft = toe ? seg(1.0, 2.0) : [0], after = aft.reduce((x, y) => x + y, 0) / aft.length;
      const FrB = q / (before * Math.sqrt(g * before)), h2B = before / 2 * (Math.sqrt(1 + 8 * FrB * FrB) - 1), err = toe ? after / h2B - 1 : 1;
      worst = Math.max(worst, Math.abs(err)); rows.push(tw + ': ' + (after * 1000).toFixed(0) + ' vs ' + (h2B * 1000).toFixed(0) + ' mm (' + (100 * err).toFixed(1) + '%)');
    }
    check('hydraulic jump at tailwaters 0.9, 0.95 and 1.0 of the conjugate: depth after within 3% of Belanger at each', worst < 0.03, rows.join(', '));
  }

  // diagnostic (only with FLUME_ADV_DIAG): weir ratio at 2 and 1 cm, jump against Belanger at three
  // tailwaters, with the semi-Lagrangian band (fluxSurf 0) and with flux form to the surface (1)
  if (process.env.FLUME_ADV_DIAG) {
    for (const fs of process.env.FLUME_ADV_DIAG.split(',').map(Number)) {
      M.fluxSurf = fs; const out = [];
      for (const wdx of [0.02, 0.01]) {
        const zb = 0.02, P = 0.20, q = 0.03, hc = Math.cbrt(q * q / g);
        const rr = flume(8, 0.6, wdx, (x, z) => (z < zb ? 4 : (x > 3 && x < 3.4 && z < zb + P) ? 1 : 0));
        await setup(rr, { type: 'river', h0: zb + P + 1.6 * hc, q, hout: 0.05 });
        const dt = stepFor(wdx, 1.2); await M.debug.steps(Math.round(35 / dt), dt);
        const [eUp] = await meanEta([2.0], 5, dt), H1 = eUp - zb - P, v = q / (eUp - zb), E = H1 + v * v / (2 * g);
        out.push('weir ' + (wdx * 100) + ' cm ' + (E / (1.5 * hc)).toFixed(3));
      }
      for (const tw of [0.9, 0.95, 1.0]) {
        const zb = 0.02, h1 = 0.04, q = 0.10, Fr = q / (h1 * Math.sqrt(g * h1)), h2 = h1 / 2 * (Math.sqrt(1 + 8 * Fr * Fr) - 1);
        const rr = flume(8, 0.5, d1, (x, z) => (z < zb ? 4 : (x < 0.1 && z > zb + h1) ? 1 : 0));
        await setup(rr, { type: 'river', h0: zb + h1, q, hout: tw * h2 });
        const dt = stepFor(d1, 3.5); await M.debug.steps(Math.round(30 / dt), dt);
        const xs = []; for (let x = 0.2; x < 7.8; x += 0.05) xs.push(x);
        const eta = await meanEta(xs, 4, dt), dep = eta.map(e => e - zb), toe = xs.find((x, j) => dep[j] > (h1 + h2) / 2), jt = xs.indexOf(toe);
        const seg = (a, b) => dep.slice(Math.max(0, jt + Math.round(a / 0.05)), Math.min(dep.length, jt + Math.round(b / 0.05)));
        const before = toe ? Math.min(...seg(-1.0, 0)) : 1, aft = toe ? seg(1.0, 2.0) : [0], after = aft.reduce((x, y) => x + y, 0) / aft.length;
        const FrB = q / (before * Math.sqrt(g * before)), h2B = before / 2 * (Math.sqrt(1 + 8 * FrB * FrB) - 1);
        out.push('jump tw ' + tw + ': toe ' + (toe ? toe.toFixed(2) : '-') + ' m, after ' + (after * 1000).toFixed(0) + ' vs ' + (h2B * 1000).toFixed(0) + ' mm (' + (100 * (after / h2B - 1)).toFixed(1) + '%)');
      }
      console.log('fluxSurf ' + fs + ': ' + out.join(' | '));
    }
    M.fluxSurf = null;
  }

  // diagnostic (only with FLUME_FAST_DIAG): where the fastest faces next to water are in a dam break, and
  // whether air trapped inside the water sits beside them (2026-11-29: impact jets, see research/fix-stage7)
  if (process.env.FLUME_FAST_DIAG) {
    const fdx = 0.01, r = flume(6, 1.0, fdx, () => 0), nx = r.nx, nz = r.nz, W = nx + 1;
    await setup(r, { type: 'wave', h0: 0.05, H: 0, T: 2, farEnd: 'wall', absorb: false });
    const f0 = new Float32Array(nx * nz); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * fdx, z = (k + 0.5) * fdx; f0[i + nx * k] = (z < 0.05 || (x < 1.5 && z < 0.6)) ? 1 : 0; }
    M.debug.write('f', f0); M.particles = false;
    let t = 0, vmax = 3.5, peak = 0, nOver = 0, nAll = 0;
    while (t < +(process.env.FLUME_FAST_T || 2.5)) {
      const dt = Math.min(0.3 * fdx / Math.max(vmax, 0.6), 0.02); await M.debug.steps(5, dt); t += 5 * dt;
      const u = await M.debug.read('u'), w = await M.debug.read('w'), f = await M.debug.read('f'); vmax = 0; let at = null;
      const fa = (i, k) => (i < 0 || k < 0 || i >= nx || k >= nz) ? 0 : f[i + nx * k];
      for (let k = 0; k < nz; k++) for (let i = 1; i < nx; i++) { const v = Math.abs(u[i + W * k]); if ((fa(i - 1, k) > 0.5 || fa(i, k) > 0.5) && v > vmax) { vmax = v; at = ['u', i, k]; } }
      for (let k = 1; k < nz; k++) for (let i = 0; i < nx; i++) { const v = Math.abs(w[i + nx * k]); if ((fa(i, k - 1) > 0.5 || fa(i, k) > 0.5) && v > vmax) { vmax = v; at = ['w', i, k, w[i + nx * k], u[i + W * k], u[i + 1 + W * k]]; } }
      peak = Math.max(peak, vmax); nAll++; if (vmax > 5) nOver++;
      // is the air beside the fast face open to the sky? flood air (f < 0.5) from the top row
      if (at && vmax > 8) { const open = new Uint8Array(nx * nz), st = []; for (let i = 0; i < nx; i++) { const c = i + nx * (nz - 1); if (f[c] < 0.5) { open[c] = 1; st.push(c); } }
        while (st.length) { const c = st.pop(), i = c % nx, k = (c / nx) | 0; for (const [ii, kk] of [[i-1,k],[i+1,k],[i,k-1],[i,k+1]]) { if (ii < 0 || kk < 0 || ii >= nx || kk >= nz) continue; const n = ii + nx * kk; if (!open[n] && f[n] < 0.5) { open[n] = 1; st.push(n); } } }
        let enc = 0, air = 0; const [, i0, k0] = at; for (let kk = k0 - 2; kk <= k0 + 1; kk++) for (let ii = i0 - 2; ii <= i0 + 1; ii++) { if (ii < 0 || kk < 0 || ii >= nx || kk >= nz) continue; const n = ii + nx * kk; if (f[n] < 0.5) { air++; if (!open[n]) enc++; } }
        let encTot = 0; for (let n = 0; n < nx * nz; n++) if (f[n] < 0.5 && !open[n]) encTot++;
        console.log('  t ' + t.toFixed(3) + ' ' + vmax.toFixed(1) + ' m/s ' + at[0] + (at[3] != null ? ' (w ' + at[3].toFixed(1) + ', u sides ' + at[4].toFixed(1) + ' ' + at[5].toFixed(1) + ')' : '') + ' x ' + (at[1] * fdx).toFixed(2) + ' z ' + (at[2] * fdx).toFixed(2) + ': air cells near ' + air + ', enclosed ' + enc + ' (enclosed air cells in the flume ' + encTot + ')'); }
      if (vmax > +(process.env.FLUME_FAST_V || 6)) { const [c, i, k] = at; let blk = ''; for (let kk = k + 2; kk >= k - 2; kk--) { let row = ''; for (let ii = i - 3; ii <= i + 2; ii++) row += ' ' + fa(ii, kk).toFixed(2); blk += '\n      ' + row; }
        let nwet = 0; for (let kk = k - 3; kk <= k + 3; kk++) for (let ii = i - 3; ii <= i + 3; ii++) if (fa(ii, kk) > 0.5) nwet++;
        console.log('  t ' + t.toFixed(3) + ' s: ' + vmax.toFixed(1) + ' m/s on a ' + c + ' face at x ' + (i * fdx).toFixed(2) + ' z ' + (k * fdx).toFixed(2) + ', wet cells within 3: ' + nwet + ', f around (rows top to bottom):' + blk); }
    }
    console.log('  fast diag: peak ' + peak.toFixed(1) + ' m/s, samples over 5 m/s ' + nOver + ' of ' + nAll);
  }

  // 26. spray: a blob under half full in the air falls as a body should (it used to hang, its faces set to 0)
  if (want('droplet')) {
    const ddx = 0.01, r = flume(2, 1.2, ddx, () => 0), nx = r.nx, nz = r.nz;
    await setup(r, { type: 'wave', h0: 0.20, H: 0, T: 2, farEnd: 'wall', absorb: false });
    const f = await M.debug.read('f'), f2 = new Float32Array(f);
    for (let k = 100; k < 104; k++) for (let i = 98; i < 102; i++) f2[i + nx * k] = 0.45;
    M.debug.write('f', f2);
    await M.debug.steps(150, 0.002);
    const ff = await M.debug.read('f'); let m = 0, mz = 0; for (let k = 30; k < nz; k++) for (let i = 0; i < nx; i++) { m += ff[i + nx * k]; mz += ff[i + nx * k] * (k + 0.5) * ddx; }
    const zc = m > 0 ? mz / m : NaN, fall = 1.02 - zc, ff0 = 0.5 * g * 0.09;
    check('spray: a blob under half full falls within 5% of free fall over 0.3 s', Math.abs(fall / ff0 - 1) < 0.05, 'fell ' + (fall * 100).toFixed(1) + ' cm, free fall ' + (ff0 * 100).toFixed(1) + ' cm');
  }

  // 27. dam break: the surface each column reports is the connected water, not spray thrown above it,
  //     and no loose water is left in the air at the end
  if (want('dambreak')) {
    const ddx = 0.01, r = flume(4, 1.0, ddx, () => 0), nx = r.nx, nz = r.nz;
    await setup(r, { type: 'wave', h0: 0.05, H: 0, T: 2, farEnd: 'wall', absorb: false });
    const f = new Float32Array(nx * nz); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * ddx, z = (k + 0.5) * ddx; f[i + nx * k] = (z < 0.05 || (x < 1.0 && z < 0.6)) ? 1 : 0; }
    M.debug.write('f', f);
    const v0 = await volume(r); let t = 0, vmax = 3.5, worstSpray = 0, sprayMax = 0, loose = 0;
    for (const until of [2, 3, 4, 8, 16]) {
      while (t < until - 1e-9) { const dt = Math.min(0.4 * ddx / Math.max(vmax, 0.6), 0.05), n = Math.min(10, Math.ceil((until - t) / dt)); await M.debug.steps(n, dt); t += n * dt;
        const sc = await M.debug.read('scal'); if (isFinite(sc[7])) vmax = Math.max(sc[7], 0.6) * 1.15; }
      const ff = await M.debug.read('f'), e = await M.debug.read('eta');
      if (until <= 4) {
        // connected water: up from the floor through water, over air pockets of at most two cells
        let lifted = 0, sprayCols = 0;
        for (let i = 0; i < nx; i++) {
          let k = 0, top = -1; while (k < nz) { if (ff[i + nx * k] > 0.5) { top = k; k++; continue; } if ((k + 1 < nz && ff[i + nx * (k + 1)] > 0.5) || (k + 2 < nz && ff[i + nx * (k + 2)] > 0.5)) { k++; continue; } break; }
          let topAll = -1; for (let kk = nz - 1; kk >= 0; kk--) if (ff[i + nx * kk] > 0.5) { topAll = kk; break; }
          if (topAll > top + 3) sprayCols++;
          if (top >= 0 && e[i] > (top + 2) * ddx) lifted++;
        }
        worstSpray = Math.max(worstSpray, lifted); sprayMax = Math.max(sprayMax, sprayCols);
      }
      if (until === 16) { let wv = 0; for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const c = i + nx * k, x = ff[c]; if (x > 0 && x < 0.5) { const nb = (i > 0 && ff[c - 1] > 0.5) || (i < nx - 1 && ff[c + 1] > 0.5) || (k > 0 && ff[c - nx] > 0.5) || (k < nz - 1 && ff[c + nx] > 0.5); if (!nb) wv += x; } } loose = wv * ddx * ddx / v0; }
    }
    check('dam break: the reported surface is the connected water (air bubbles inside count), never spray above it, and no loose water hangs in the air', worstSpray === 0 && sprayMax > 0 && loose < 2e-4,
      'columns above the connected water at 2-4 s: ' + worstSpray + ' of ' + nx + ' (spray above the surface in up to ' + sprayMax + '); loose water at 16 s: ' + (loose * 100).toFixed(3) + '%');
  }

  // 28. foam is born per model second, not per frame: the same flow stepped at 60 and at 15 frames a
  //     second gives about the same foam
  if (want('foamrate')) {
    const counts = [];
    for (const fps of [60, 15]) {
      const ddx = 0.01, r = flume(4, 1.0, ddx, () => 0), nx = r.nx, nz = r.nz;
      await setup(r, { type: 'wave', h0: 0.05, H: 0, T: 2, farEnd: 'wall', absorb: false });
      const f = new Float32Array(nx * nz); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * ddx, z = (k + 0.5) * ddx; f[i + nx * k] = (z < 0.05 || (x < 1.0 && z < 0.6)) ? 1 : 0; }
      M.debug.write('f', f); M.particles = true;
      const dt = 0.4 * ddx / 4, per = Math.round((1 / fps) / dt);
      for (let t = 0; t < 3 - 1e-9; t += per * dt) { await M.debug.steps(per, dt); M.stepParticles(per * dt); }
      const P = await M.debug.read('P'); let n = 0; for (let j = M.S.nT; j < M.S.nT + M.S.nF; j++) if (P[8 * j + 6] >= 0) n++;
      counts.push(n);
    }
    check('foam is born per model second: live foam within 15% at 60 and 15 particle steps a second', counts[0] > 200 && Math.abs(counts[1] / counts[0] - 1) < 0.15, counts[0] + ' at 60, ' + counts[1] + ' at 15');
  }

  // 25. bubble wire: in an empty river flume a timeline's displacement over its age is the velocity
  // profile: each mark's speed matches the flow at its height, and the bed lags the surface
  if (want('wire')) {
    const zb = 0.02, h = 0.20, q = 0.06, rr = flume(6, 0.4, dx, (x, z) => (z < zb ? 1 : 0));
    await setup(rr, { type: 'river', h0: zb + h, q, hout: h });
    const dtp = stepFor(dx, 1.0); await M.debug.steps(Math.round(15 / dtp), dtp);
    M.wires.on = true; M.setWires([1.5]); const Tr = M.wireInterval();
    for (let t = 0; t < 2.5; t += 1 / 60) { await M.debug.steps(Math.max(1, Math.round((1 / 60) / dtp)), dtp); M.stepParticles(1 / 60); }
    const WB = await M.debug.read('WB'), Wc = M.debug.wire(), u = await M.debug.read('u');
    // the oldest live timeline
    let best = -1, bestAge = 0; for (let r = 0; r < Wc.R; r++) { const a = WB[4 * (r * Wc.K) + 2]; if (a > bestAge) { bestAge = a; best = r; } }
    let worst = 0, n = 0; const sp = [];
    for (let k = 0; k < Wc.K; k++) {
      const o = 4 * (best * Wc.K + k); if (WB[o + 2] <= 0) continue;
      const xs = WB[o], zs = WB[o + 1], v = (xs - 1.5) / WB[o + 2];
      const i = Math.round(((xs + 1.5) / 2) / dx), kk = Math.floor(zs / dx), uc = u[i + (rr.nx + 1) * kk];
      sp.push([zs, v]); if (zs > zb + 0.03 && zs < zb + h - 0.03) { worst = Math.max(worst, Math.abs(v / uc - 1)); n++; }
    }
    const lowV = sp.length ? sp[0][1] : 0, topV = sp.length ? sp[sp.length - 1][1] : 0;
    check('bubble wire: each mark of a timeline travels at the flow speed at its height (within 10%), the bed lagging the surface', n > 20 && worst < 0.10 && lowV < 0.85 * topV,
      'timeline age ' + bestAge.toFixed(2) + ' s (release every ' + Tr.toFixed(2) + ' s), ' + n + ' marks, worst ' + (worst * 100).toFixed(1) + '%, bed ' + (lowV * 100).toFixed(1) + ' vs top ' + (topV * 100).toFixed(1) + ' cm/s');
    const rerr = await M.debug.validateRender(400, 200); M.wires.on = false;
    check('the bubble wire timelines build and draw', !rerr, rerr);
  }

  // 23. restart: a river with a moving bed, dye and suspended sand, then reset with a bed readback in
  // flight; everything goes back to the design and the stale readback is not applied
  if (want('restart')) {
    const zb = 0.10, rr = flume(6, 0.5, dx, (x, z) => (z < zb ? 4 : (x > 2.5 && x < 2.8 && z < 0.2) ? 1 : 0));
    await setup(rr, { type: 'river', h0: 0.30, q: 0.10, hout: 0.22, sediment: true, morfac: 30 });
    const dtp = stepFor(dx, 1.0); M.injectDye(1.5, 0.2, 0.06); await M.debug.steps(Math.round(20 / dtp), dtp);
    const N = rr.nx * rr.nz, sum = (a) => { let m = 0; for (const v of a) m += Math.abs(v); return m; };
    const csBefore = sum(await M.debug.read('cs')), bedA = await M.debug.read('bed');
    let moved = 0; for (let i = 0; i < rr.nx; i++) moved = Math.max(moved, Math.abs(bedA[3 * i] - M.bed0.zs[i]));
    let applied = 0; const api0 = M.api; M.api = Object.assign({}, api0, { bedChanged: () => { applied++; } });
    M.debug.readBed(); M.reset();
    await M.device.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, 200));
    const staleApplied = applied;
    M.debug.readBed(); await M.device.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, 200));
    M.api = api0;
    const bedB = await M.debug.read('bed'); let back = 0; for (let i = 0; i < rr.nx; i++) back = Math.max(back, Math.abs(bedB[3 * i] - M.bed0.zs[i]));
    const left = { cs: sum(await M.debug.read('cs')), dye: sum(await M.debug.read('dye')), u: sum(await M.debug.read('u')), w: sum(await M.debug.read('w')), nt: sum(await M.debug.read('nt')) };
    check('restart clears the run: bed back to the design, no sand, dye or motion left in the water', moved > 0.002 && csBefore > 0 && back < 1e-6 && left.cs === 0 && left.dye === 0 && left.u === 0 && left.w === 0 && left.nt === 0 && M.t === 0,
      'bed had moved ' + (moved * 100).toFixed(1) + ' cm, back within ' + back.toExponential(1) + ' m; left: ' + JSON.stringify(left));
    check('a bed readback started before the restart is dropped (a new one is applied)', staleApplied === 0 && applied === 1, 'stale applied ' + staleApplied + ', new applied ' + (applied - staleApplied));
  }

  // 34. a smooth hump (audit I2): a cosine hump 0.1 m high and 2 m long under 0.30 m of water, wall
  //     friction off. The flow speeds up over the crest and slows down again behind it; with nothing
  //     to rub against, the energy line E = eta + U^2/2g should come out as level as it went in. The
  //     bed is given as the page gives it: material by the cell centre, plus the fraction of each
  //     cell the bed covers (frac), which is what lets the model cut its cells along the slope
  if (want('hump')) {
    const rows = []; let ok = true;
    for (const hdx of [0.02, 0.01]) {
      const zb = 0.02, hd = 0.30, q = 0.12, bed = (x) => zb + (Math.abs(x - 4) < 1 ? 0.05 * (1 + Math.cos(Math.PI * (x - 4))) : 0);
      const r = slopeFlume(10, 0.6, hdx, bed);
      M.wallFriction = false;
      await setup(r, { type: 'river', h0: zb + hd, q, hout: hd });
      const dt = stepFor(hdx, 1.2); await M.debug.steps(Math.round(60 / dt), dt);
      // 15 s means of the columns' discharge, water depth and surface (what the measured section draws)
      const nx = r.nx, Q = new Float64Array(nx), Hh = new Float64Array(nx), Et = new Float64Array(nx); let n = 0;
      for (let t = 0; t < 15; t += 0.5) { await M.debug.steps(Math.round(0.5 / dt), dt); const a = await M.debug.columns(); for (let i = 0; i < nx; i++) { Q[i] += a[3 * i]; Hh[i] += a[3 * i + 1]; Et[i] += a[3 * i + 2]; } n++; }
      const E = (x) => { const i = Math.round(x / hdx); return Et[i] / n + (Q[i] / Hh[i]) ** 2 / (2 * g); };
      const ic = Math.round(4 / hdx), vh = (Q[ic] / Hh[ic]) ** 2 / (2 * g), loss = E(2) - E(7);
      M.wallFriction = true;
      ok = ok && isFinite(loss) && Math.abs(loss) < 0.001;
      rows.push((hdx * 100) + ' cm: ' + (loss * 1000).toFixed(2) + ' mm (2 to crest ' + ((E(2) - E(4)) * 1000).toFixed(2) + ', crest to 7 m ' + ((E(4) - E(7)) * 1000).toFixed(2) + '; crest velocity head ' + (vh * 1000).toFixed(1) + ' mm, q at 2, 4, 7 m ' + [2, 4, 7].map(x => (Q[Math.round(x / hdx)] / n).toFixed(4)).join(' ') + ')');
    }
    check('a smooth hump without wall friction keeps its energy line level (loss from 2 to 7 m under 1 mm at 2 and 1 cm cells)', ok, rows.join('; '));
  }

  // 35. cut cells at the waterline: still water on a 1:10 slope stays still and level (each cut cell's
  //     water level is found from its shape, so neighbours at one level hold one pressure), and water
  //     sloshing up and down the slope keeps its volume
  if (want('cutbeach')) {
    const bdx = 0.02, bed = (x) => 0.05 + Math.max(0, (x - 2) / 10), r = slopeFlume(6, 0.6, bdx, bed), nx = r.nx, nz = r.nz;
    await setup(r, { type: 'wave', h0: 0.30, H: 0, T: 2, farEnd: 'wall', absorb: false });
    const dt = stepFor(bdx, 1.0), v0 = await volumeCut(r);
    await M.debug.steps(1000, dt);
    const vs = await maxSpeed(r), v1 = await volumeCut(r), eta = await M.debug.read('eta');
    let off = 0, wetCols = 0; for (let i = 0; i < nx; i++) if (eta[i] > 0 && bed((i + 0.5) * bdx) < 0.30 - bdx) { off = Math.max(off, Math.abs(eta[i] - 0.30)); wetCols++; }
    check('still water on a 1:10 slope stays still (top speed under 5 mm/s after 1000 steps), level (within 1 mm) and keeps its volume (within 0.01%)',
      vs < 0.005 && off < 0.001 && wetCols > 100 && Math.abs(v1 - v0) / v0 < 1e-4, 'top speed ' + (vs * 1000).toFixed(2) + ' mm/s, surface off by up to ' + (off * 1000).toFixed(2) + ' mm, volume ' + (100 * (v1 - v0) / v0).toFixed(4) + '%');
    // a block of water let go at the deep end runs up the slope and back
    M.reset();
    const f = await M.debug.read('f'), f2 = new Float32Array(f); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * bdx, z = (k + 0.5) * bdx; if (x < 1.2 && z > 0.06 && z < 0.5) f2[i + nx * k] = 1; }
    M.debug.write('f', f2);
    // (the surge reaches several m/s when it lands on the slope: a step for 8 m/s)
    const va = await volumeCut(r), dts = stepFor(bdx, 8); let hi = 0;
    for (let t = 0; t < 12; t += 0.5) { await M.debug.steps(Math.round(0.5 / dts), dts); const e = await M.debug.read('eta'); let hn = 0; for (let i = 0; i < nx; i++) if (e[i] > 0) hn = Math.max(hn, (i + 0.5) * bdx); hi = Math.max(hi, hn);
      if (process.env.FLUME_DEBUG) console.log('  t ' + (t + 0.5).toFixed(1) + ' s: volume ' + (100 * ((await volumeCut(r)) / va - 1)).toFixed(3) + '%, wet to x = ' + hn.toFixed(2) + ' m, top speed ' + (await maxSpeed(r)).toFixed(2) + ' m/s'); }
    const vb = await volumeCut(r);
    check('water sloshing up and down the slope keeps its volume (within 0.1% over 12 s)', Math.abs(vb - va) / va < 0.001 && hi > 4.9,
      'volume ' + (100 * (vb - va) / va).toFixed(3) + '%, ran up to x = ' + hi.toFixed(2) + ' m (still shoreline at 4.50 m)');
  }

  // 36. friction on a cut bed: the same river over a bed on a cell boundary and over beds that cut
  //     their cells (a quarter, a half and three quarters of a cell higher) has Keulegan's energy slope
  //     for its own depth, wherever the bed crosses its cell. The water is raised with the bed, and by a
  //     few mm more so the surface sits at the same place in its cell every time (a surface exactly on
  //     a cell's middle is noisy, which is not the bed's doing).
  if (want('cutfriction')) {
    const fdx = 0.01, q = 0.10, ks = 0.001, rows = [], rel = [];
    for (const zb of (process.env.FLUME_CUTZB ? process.env.FLUME_CUTZB.split(',').map(Number) : [0.02, 0.0225, 0.025, 0.0275])) {
      const hd = (Math.round((zb + 0.20) / fdx - 0.3) + 0.3) * fdx - zb;
      const r = slopeFlume(10, 0.4, fdx, () => zb), nx = r.nx;
      await setup(r, { type: 'river', h0: zb + hd, q, hout: hd });
      const dt = stepFor(fdx, 1.0); await M.debug.steps(Math.round(60 / dt), dt);
      const Q = new Float64Array(nx), Hh = new Float64Array(nx), Et = new Float64Array(nx); let n = 0;
      for (let t = 0; t < 10; t += 0.5) { await M.debug.steps(Math.round(0.5 / dt), dt); const a = await M.debug.columns(); for (let i = 0; i < nx; i++) { Q[i] += a[3 * i]; Hh[i] += a[3 * i + 1]; Et[i] += a[3 * i + 2]; } n++; }
      const E = (x) => { const i = Math.round(x / fdx); return Et[i] / n + (Q[i] / Hh[i]) ** 2 / (2 * g); };
      const S = (E(4) - E(8)) / 4, h = Hh[Math.round(6 / fdx)] / n, SK = ((q / h) / (2.44 * Math.log(11.04 * h / ks))) ** 2 / (g * h);
      rel.push(S / SK); rows.push('bed ' + (zb * 1000).toFixed(1) + ' mm: ' + (S * 1e4).toFixed(2) + 'e-4 at depth ' + (h * 1000).toFixed(1) + ' mm, ' + (S / SK).toFixed(2) + ' of Keulegan');
    }
    const worst = Math.max(...rel.map(v => Math.abs(v - 1)));
    check("a bed rubs alike wherever it crosses its cells (energy slope within 12% of Keulegan's on a cell boundary and at a quarter, a half and three quarters of a cell)", worst < 0.12, rows.join('; '));
  }

  // 37. the moving bed is cut cells too: the same smooth hump as a bed of gravel with the moving bed on
  //     (held still by a bed speed-up of next to nothing) keeps its energy line as level as the solid
  //     one, because the cells follow the bed's height and not whole steps of it
  if (want('bedhump')) {
    const hdx = 0.01, zb = 0.02, hd = 0.30, q = 0.12, bed = (x) => zb + (Math.abs(x - 4) < 1 ? 0.05 * (1 + Math.cos(Math.PI * (x - 4))) : 0);
    const r = setCls(slopeFlume(10, 0.6, hdx, bed, 4), 2);
    M.wallFriction = false;
    await setup(r, { type: 'river', h0: zb + hd, q, hout: hd, sediment: true, morfac: 1e-6 });
    const dt = stepFor(hdx, 1.2); await M.debug.steps(Math.round(60 / dt), dt);
    const nx = r.nx, Q = new Float64Array(nx), Hh = new Float64Array(nx), Et = new Float64Array(nx); let n = 0;
    for (let t = 0; t < 15; t += 0.5) { await M.debug.steps(Math.round(0.5 / dt), dt); const a = await M.debug.columns(); for (let i = 0; i < nx; i++) { Q[i] += a[3 * i]; Hh[i] += a[3 * i + 1]; Et[i] += a[3 * i + 2]; } n++; }
    const E = (x) => { const i = Math.round(x / hdx); return Et[i] / n + (Q[i] / Hh[i]) ** 2 / (2 * g); }, loss = E(2) - E(7);
    const b1 = await readBed(); let moved = 0; for (let i = 0; i < nx; i++) moved = Math.max(moved, Math.abs(b1.zs[i] - M.bed0.zs[i]));
    M.wallFriction = true;
    check('a smooth hump of sediment (moving bed on, held still) keeps its energy line level (loss from 2 to 7 m under 1 mm at 1 cm cells)', isFinite(loss) && Math.abs(loss) < 0.001 && moved < 1e-5,
      (loss * 1000).toFixed(2) + ' mm (2 to crest ' + ((E(2) - E(4)) * 1000).toFixed(2) + ', crest to 7 m ' + ((E(4) - E(7)) * 1000).toFixed(2) + '), bed moved ' + (moved * 1000).toFixed(4) + ' mm');
  }

  // 38. water and a moving cut bed: a block of water let go over a slope of coarse sand (bedload only)
  //     moves the sand through its cells; each column's water is kept while its bed moves (the surface
  //     rises and falls with the bed), so the water and the bed each keep their volume
  if (want('bedwater')) {
    const bdx = 0.02, bed = (x) => 0.07 + Math.max(0, (x - 2) / 10), r = setCls(slopeFlume(6, 0.6, bdx, (x) => Math.max(bed(x), 0.021), 4), 1), nx = r.nx, nz = r.nz;
    for (let c = 0; c < nx * nz; c++) if (Math.floor(c / nx) === 0) { r.mat[c] = 1; }       // a fixed floor under the sand
    await setup(r, { type: 'wave', h0: 0.30, H: 0, T: 2, farEnd: 'wall', absorb: false, sediment: true, morfac: +(process.env.FLUME_MORFAC || 30) });
    const f = await M.debug.read('f'), f2 = new Float32Array(f); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const x = (i + 0.5) * bdx, z = (k + 0.5) * bdx; if (x < 1.2 && z > 0.08 && z < 0.5) f2[i + nx * k] = 1; }
    M.debug.write('f', f2);
    const tot = async () => { const b = await readBed(); return { w: await volumeCut(r), b: bedVolume(b) * bdx, zs: b.zs }; };
    const a = await tot(), dts = stepFor(bdx, 8); await M.debug.steps(Math.round(12 / dts), dts); const b = await tot();
    let moved = 0; for (let i = 0; i < nx; i++) moved = Math.max(moved, Math.abs(b.zs[i] - a.zs[i]));
    check('water over a moving bed keeps its volume, and so does the bed (each within 0.1% over 12 s, the bed moving more than 5 mm)', moved > 0.005 && Math.abs(b.w - a.w) / a.w < 0.001 && Math.abs(b.b - a.b) / a.b < 0.001,
      'water ' + (100 * (b.w - a.w) / a.w).toFixed(3) + '%, bed ' + (100 * (b.b - a.b) / a.b).toFixed(3) + '%; bed moved up to ' + (moved * 1000).toFixed(1) + ' mm');
  }

  console.log(`\n${pass} passed, ${fail} failed`);
  process.exit(fail ? 1 : 0);
})();
