// section.js: a section cut from a modelled surface becomes the flume's bed (2026-12-11).
//
// 'import section' reads a surface modelled in Rhino or Blender (an OBJ file in metres, read in the browser
// by surface.js, which is loaded when first needed) and shows it from above. A line drawn across it, from the
// end the water comes from to the end it goes to, is the section: the ground along the line becomes the bed
// of the flume at its real length and real heights, as a new scene. The flume takes the lab scale for a
// section up to 30 m and the field scale beyond; its floor lies under the lowest ground of the section, and
// the water level asked for becomes the still water and the tailwater.
// What stands on the ground in the model (structures) and its inflow markers are not part of the section.
'use strict';
const FLUME_SECTION = (() => {
  const MAX_CELLS = 2400;                     // across the flume; a longer section takes a coarser resolution, or is refused
  // Douglas-Peucker: the fewest points that keep the line within tol of the profile
  function simplify(pts, tol) {
    if (pts.length < 3) return pts.slice();
    const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1;
    const stack = [[0, pts.length - 1]];
    while (stack.length) {
      const [a, b] = stack.pop(); let far = -1, dmax = tol;
      const [x0, z0] = pts[a], [x1, z1] = pts[b], len = Math.hypot(x1 - x0, z1 - z0) || 1;
      for (let k = a + 1; k < b; k++) { const d = Math.abs((pts[k][0] - x0) * (z1 - z0) - (pts[k][1] - z0) * (x1 - x0)) / len; if (d > dmax) { dmax = d; far = k; } }
      if (far > 0) { keep[far] = 1; stack.push([a, far], [far, b]); }
    }
    return pts.filter((p, k) => keep[k]);
  }
  // The scene for a section. sec: { s, z, length } from SURFACE.section; level: the water level on the model's
  // own heights (null: 60% of the way up the section's relief); cur: the model's present state, kept but for
  // its levels; dx: the cell size each scale works at ({ lab, field }), res: the resolution factors.
  function toScene(sec, opts = {}) {
    const pts = [];
    for (let k = 0; k < sec.z.length; k++) if (sec.z[k] === sec.z[k]) pts.push([sec.s[k], sec.z[k]]);
    if (pts.length < 2) return { error: 'The line does not cross any ground.' };
    const s0 = pts[0][0], L = pts[pts.length - 1][0] - s0;
    if (!(L > 0.5)) return { error: 'The section is too short.' };
    let lo = Infinity, hi = -Infinity; for (const p of pts) { if (p[1] < lo) lo = p[1]; if (p[1] > hi) hi = p[1]; }
    const level = opts.level == null ? lo + 0.6 * (hi - lo) : +opts.level;
    if (!(level > lo + 0.02)) return { error: `The water level (${level.toFixed(2)} m) is under the lowest ground of the section (${lo.toFixed(2)} m).` };
    const scale = L > 30 ? 'field' : 'lab';      // the lab scale's finest grid reaches 48 m; past 30 m the field scale resolves a section well
    const top = Math.max(level, hi), floor = lo - Math.max(scale === 'field' ? 0.5 : 0.05, 0.12 * (top - lo)), H = (top - floor) * 1.2;
    // the resolution: the finest that keeps the flume under MAX_CELLS across
    const base = (opts.dx && opts.dx[scale]) || (scale === 'field' ? 0.2 : 0.01), RES = opts.res || { draft: 2, normal: 1.4, fine: 1 };
    let res = null;
    for (const r of [opts.resNow || 'normal', 'normal', 'draft']) if (RES[r] && L / (base * RES[r]) <= MAX_CELLS) { res = r; break; }
    if (!res) return { error: `The section is ${L.toFixed(0)} m long; the flume can take up to about ${(MAX_CELLS * base * RES.draft).toFixed(0)} m at this scale. Draw a shorter line.` };
    const cellNow = base * RES[res];
    const bed = simplify(pts.map(p => [p[0] - s0, p[1] - floor]), Math.max(cellNow * 0.5, 0.002 * (top - lo))).map(p => [+p[0].toFixed(3), +p[1].toFixed(4)]);
    bed[0][0] = 0; bed[bed.length - 1][0] = +L.toFixed(3);
    const h = +(level - floor).toFixed(3);
    // the model's settings carry over, but for what has a size when the scale changes: the discharge and the waves
    // take the new scale's own values (a lab discharge of 0.1 m2/s in 4 m of water is no river)
    const keep = Object.assign({}, opts.cur || {});
    if (opts.scaleNow && opts.scaleNow !== scale) for (const k of ['q', 'H', 'T', 'speed']) delete keep[k];
    return { scene: { app: 'flume-interface', version: 1, domain: { scale, L: +L.toFixed(3), H: +H.toFixed(3), res }, bed: { pts: bed, cls: opts.cls | 0 }, shapes: [], gauges: [],
                      model: Object.assign({}, keep, { h0: h, hout: h }), history: [] },
             info: { length: L, floor, level, lowest: lo, highest: hi, points: bed.length, scale, res, depth: level - lo,
                     startDry: pts[0][1] >= level, endDry: pts[pts.length - 1][1] >= level } };
  }

  // ── the page: the surface from above, a line drawn on it, the profile under it ──
  let ui = null;
  function colour(z, level, out, k) {
    if (!(z === z)) { out[k] = 26; out[k + 1] = 27; out[k + 2] = 34; out[k + 3] = 255; return; }
    if (z < level) { const t = Math.min(1, (level - z) / 6); out[k] = 22 - 10 * t; out[k + 1] = 150 - 95 * t; out[k + 2] = 215 - 95 * t; }
    else { const t = Math.min(1, (z - level) / 3); out[k] = 122 + 110 * t; out[k + 1] = 108 + 95 * t; out[k + 2] = 78 + 70 * t; }
    out[k + 3] = 255;
  }
  function loadLib(then, fail) {
    if (typeof SURFACE !== 'undefined') return then();
    const sc = document.createElement('script'); sc.src = 'surface.js'; sc.onload = then; sc.onerror = fail; document.head.appendChild(sc);
  }
  function open(mesh, name, hooks) {
    close();
    const b = mesh.bounds, sx = b.max[0] - b.min[0], sy = b.max[1] - b.min[1], n = 520;
    const pnx = sx >= sy ? n : Math.max(8, Math.round(n * sx / sy)), pny = sx >= sy ? Math.max(8, Math.round(n * sy / sx)) : n;
    const ov = SURFACE.heightGrid(mesh, { cx: (b.min[0] + b.max[0]) / 2, cy: (b.min[1] + b.max[1]) / 2, length: sx, width: sy, rotation: 0 }, pnx, pny);
    const hs = Array.from(ov.z).filter(v => v === v).sort((p, q) => p - q);
    const el = document.createElement('div'); el.id = 'section-pick';
    el.style.cssText = 'position:fixed;inset:0;z-index:200;background:rgba(6,7,12,0.97);display:flex;flex-direction:column;font:12px "Courier New",monospace;color:#d8d4cc';
    el.innerHTML = '<div style="padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap">' +
      '<b style="color:#f2c14e">section from ' + name.replace(/[<>&]/g, '') + '</b>' +
      '<span>Drag a line across the surface, from the end the water comes from to the end it goes to.</span>' +
      '<label>water level (m) <input id="sec-level" type="number" step="0.05" style="width:7em;background:#12131c;color:#f2c14e;border:1px solid #333;padding:2px 4px"></label>' +
      '<button id="sec-use" disabled>use this section</button><button id="sec-cancel">cancel</button><span id="sec-note" style="color:#9a968c"></span></div>' +
      '<canvas id="sec-map" style="flex:1;min-height:0;cursor:crosshair"></canvas><canvas id="sec-prof" height="150" style="height:150px;border-top:1px solid #222"></canvas>';
    document.body.appendChild(el);
    ui = { el, mesh, name, ov, hooks, a: null, b: null, level: hs.length ? Math.round(hs[Math.floor(hs.length * 0.5)] * 100) / 100 : 0, img: document.createElement('canvas'), imgLevel: NaN, drag: false,
           x0: b.min[0], y1: b.max[1], sx, sy, result: null };
    const lv = el.querySelector('#sec-level'); lv.value = String(ui.level);
    lv.addEventListener('change', () => { const v = parseFloat(lv.value); if (isFinite(v)) { ui.level = v; update(); } });
    el.querySelector('#sec-cancel').addEventListener('click', close);
    el.querySelector('#sec-use').addEventListener('click', use);
    const map = el.querySelector('#sec-map');
    const at = (ev) => { const r = map.getBoundingClientRect(), v = view(); return [ui.x0 + (ev.clientX - r.left - v.ox) / v.s, ui.y1 - (ev.clientY - r.top - v.oy) / v.s]; };
    map.addEventListener('pointerdown', (ev) => { ui.a = at(ev); ui.b = ui.a; ui.drag = true; map.setPointerCapture(ev.pointerId); draw(); });
    map.addEventListener('pointermove', (ev) => { if (ui && ui.drag) { ui.b = at(ev); update(); } });
    map.addEventListener('pointerup', () => { if (ui) { ui.drag = false; update(); } });
    ui.onKey = (ev) => { if (ev.key === 'Escape') close(); }; window.addEventListener('keydown', ui.onKey, true);
    ui.onSize = () => draw(); window.addEventListener('resize', ui.onSize);
    update();
  }
  function view() { const map = ui.el.querySelector('#sec-map'), w = map.clientWidth, h = map.clientHeight, s = 0.94 * Math.min(w / ui.sx, h / ui.sy); return { s, ox: (w - ui.sx * s) / 2, oy: (h - ui.sy * s) / 2, w, h }; }
  function update() {
    if (!ui) return;
    ui.result = null;
    const note = ui.el.querySelector('#sec-note'), useBtn = ui.el.querySelector('#sec-use');
    if (ui.a && ui.b && Math.hypot(ui.b[0] - ui.a[0], ui.b[1] - ui.a[1]) > 0.5) {
      const sec = SURFACE.section(ui.mesh, ui.a, ui.b, 600), o = ui.hooks.options ? ui.hooks.options() : {};
      const r = toScene(sec, Object.assign({}, o, { level: ui.level }));
      ui.sec = sec; ui.result = r;
      note.textContent = r.error ? r.error : `${r.info.length.toFixed(1)} m long, ground ${r.info.lowest.toFixed(2)} to ${r.info.highest.toFixed(2)} m, water up to ${r.info.depth.toFixed(2)} m deep · ${r.info.scale} scale, ${r.info.points} bed points`;
      // a river flume lets its water in at the start of the line and out at the end: on dry ground it floods over it
      if (!r.error && (r.info.startDry || r.info.endDry)) note.textContent += ` · the line ${r.info.startDry && r.info.endDry ? 'starts and ends' : r.info.startDry ? 'starts' : 'ends'} on dry ground: for a river flume draw it from water to water, along the flow`;
      note.style.color = r.error ? '#f08080' : ((r.info.startDry || r.info.endDry) ? '#f2c14e' : '#9a968c');
    } else { ui.sec = null; note.textContent = ''; }
    useBtn.disabled = !(ui.result && ui.result.scene);
    draw();
  }
  function draw() {
    if (!ui) return;
    const map = ui.el.querySelector('#sec-map'), prof = ui.el.querySelector('#sec-prof'), v = view(), dpr = window.devicePixelRatio || 1;
    map.width = Math.max(1, Math.round(v.w * dpr)); map.height = Math.max(1, Math.round(v.h * dpr));
    const g = map.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (ui.imgLevel !== ui.level) {
      ui.img.width = ui.ov.nx; ui.img.height = ui.ov.ny; const c = ui.img.getContext('2d'), im = c.createImageData(ui.ov.nx, ui.ov.ny);
      for (let q = 0; q < ui.ov.z.length; q++) colour(ui.ov.z[q], ui.level, im.data, q * 4);
      c.putImageData(im, 0, 0); ui.imgLevel = ui.level;
    }
    g.imageSmoothingEnabled = true; g.drawImage(ui.img, v.ox, v.oy, ui.sx * v.s, ui.sy * v.s);
    const C = (p) => [v.ox + (p[0] - ui.x0) * v.s, v.oy + (ui.y1 - p[1]) * v.s];
    if (ui.a && ui.b) {
      const A = C(ui.a), B = C(ui.b), d = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1, ux = (B[0] - A[0]) / d, uy = (B[1] - A[1]) / d;
      g.strokeStyle = 'rgba(8,8,16,0.8)'; g.lineWidth = 5; g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
      g.strokeStyle = '#f04a8c'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
      g.fillStyle = '#f04a8c'; g.beginPath(); g.arc(A[0], A[1], 5, 0, 6.2832); g.fill();
      g.beginPath(); g.moveTo(B[0] + ux * 10, B[1] + uy * 10); g.lineTo(B[0] - uy * 6, B[1] + ux * 6); g.lineTo(B[0] + uy * 6, B[1] - ux * 6); g.fill();
    }
    // the profile: the ground along the line, the water at its level, heights stretched to fill the strip
    const pw = prof.clientWidth, ph = 150; prof.width = Math.round(pw * dpr); prof.height = Math.round(ph * dpr);
    const p2 = prof.getContext('2d'); p2.setTransform(dpr, 0, 0, dpr, 0, 0); p2.fillStyle = '#080910'; p2.fillRect(0, 0, pw, ph);
    if (ui.sec) {
      const z = ui.sec.z; let lo = Infinity, hi = -Infinity; for (const q of z) if (q === q) { if (q < lo) lo = q; if (q > hi) hi = q; }
      hi = Math.max(hi, ui.level); const X = (k) => 14 + (pw - 28) * k / (z.length - 1), Y = (q) => ph - 14 - (ph - 34) * (q - lo) / Math.max(hi - lo, 1e-6);
      p2.fillStyle = 'rgba(40,120,190,0.45)'; p2.fillRect(14, Y(ui.level), pw - 28, ph - 14 - Y(ui.level));
      p2.fillStyle = '#080910'; p2.beginPath(); p2.moveTo(14, ph); let on = false;
      for (let k = 0; k < z.length; k++) if (z[k] === z[k]) p2.lineTo(X(k), Y(z[k])); p2.lineTo(pw - 14, ph); p2.fill();
      p2.strokeStyle = '#f04a8c'; p2.lineWidth = 1.5; p2.beginPath();
      for (let k = 0; k < z.length; k++) { if (z[k] === z[k]) { on ? p2.lineTo(X(k), Y(z[k])) : p2.moveTo(X(k), Y(z[k])); on = true; } else on = false; }
      p2.stroke();
      p2.fillStyle = '#9a968c'; p2.font = '11px "Courier New",monospace'; p2.fillText(`0 m`, 14, 14); p2.textAlign = 'right'; p2.fillText(`${ui.sec.length.toFixed(0)} m`, pw - 14, 14); p2.textAlign = 'left';
    }
  }
  function use() { if (!ui || !ui.result || !ui.result.scene) return; const r = ui.result, h = ui.hooks; close(); h.apply(r.scene, r.info); }
  function close() { if (!ui) return; window.removeEventListener('keydown', ui.onKey, true); window.removeEventListener('resize', ui.onSize); ui.el.remove(); ui = null; }
  // hooks: { options() -> { cur, dx, res, resNow, cls }, apply(scene, info), note(text) }
  function importFile(file, hooks) {
    if (hooks.note) hooks.note('reading ' + file.name + ' ...');
    loadLib(() => { const rd = new FileReader();
      rd.onload = () => { try { const m = SURFACE.parseOBJ(String(rd.result)); if (!SURFACE.terrainGroups(m).length) { if (hooks.note) hooks.note('No surface found in that file.'); return; } if (hooks.note) hooks.note(''); open(m, file.name, hooks); } catch (e) { if (hooks.note) hooks.note('That file could not be read: ' + e.message); } };
      rd.readAsText(file); }, () => { if (hooks.note) hooks.note('surface.js did not load'); });
  }
  return { toScene, simplify, importFile, open, close, get picking() { return !!ui; }, get state() { return ui; } };
})();
if (typeof module !== 'undefined') module.exports = FLUME_SECTION;
