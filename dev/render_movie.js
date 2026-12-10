// Render a scene on the GPU (Dawn) to PNG frames and an MP4, for reviewing the look on real hardware.
//   node dev/render_movie.js <scene: jump|block|waves|beach|sandbeach|hump> <out dir> [seconds] [fps]
//   env: PSCALE (strokes and lines that many times wider), DTV (speed the fixed step is sized for, default 1.5 m/s), W (output width, default 1600; 3840 for 4K), DXF (factor on the cell size), PAGE=1 (step as the page does),
//   LOOKFILE (JSON [old, new] swaps in model.js, for look studies), WARM (s of spin-up, default 4), STREAK=<exposure s> (long exposure on), COMB=1|<x m> (smoke comb on, at x), SWITCH=<s> (change to the scene's second design at s: ghosts), WIRES=x1,x2 (bubble wires), LIGHT, GAIN (its tuning), PARTS=tracers|foam|none (draw one kind only, for tuning), FRAMES=a,b (stills only), CUT=0 (whole cells instead of cut cells), SED=1|<bed speed-up> (the moving bed on)
// Water and particles come from model.js's renderer (offscreen); solids and sediment are drawn on the
// CPU the way the page draws them (black background, sand, grey solids), then ffmpeg makes the MP4.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), zlib = require('zlib'), cp = require('child_process');

function png(file, W, H, rgba) {
  const raw = Buffer.alloc((W * 4 + 1) * H);
  for (let y = 0; y < H; y++) { raw[y * (W * 4 + 1)] = 0; rgba.copy ? rgba.copy(raw, y * (W * 4 + 1) + 1, y * W * 4, (y + 1) * W * 4) : raw.set(rgba.subarray(y * W * 4, (y + 1) * W * 4), y * (W * 4 + 1) + 1); }
  const crcT = []; for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; crcT[n] = c >>> 0; }
  const crc = (b) => { let c = 0xFFFFFFFF; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
  const chunk = (t, d) => { const len = Buffer.alloc(4); len.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([len, td, c]); };
  const ih = Buffer.alloc(13); ih.writeUInt32BE(W, 0); ih.writeUInt32BE(H, 4); ih[8] = 8; ih[9] = 6; ih[10] = 0; ih[11] = 0; ih[12] = 0;
  fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', zlib.deflateSync(raw, { level: 3 })), chunk('IEND', Buffer.alloc(0))]));
}

const SCENES = {
  // a sluice gate and a hydraulic jump, then a sill downstream
  jump: { L: 8, H: 0.6, dx: 0.01, p: { type: 'river', h0: 0.07, q: 0.10, hout: 0.19, sediment: false },
    paint: (x, z) => (z < 0.02 ? 1 : (x < 0.15 && z > 0.06) ? 1 : (x > 5.6 && x < 5.9 && z < 0.10) ? 1 : 0), view: { x0: -0.12, z0: -0.025, L: 4.8, ve: 3, H: 440 }, crests: [[5.6, 5.9, 0.10]] },
  // subcritical flow over a block: lift over the crest and the separation eddy behind it
  block: { L: 6, H: 0.5, dx: 0.008, p: { type: 'river', h0: 0.30, q: 0.07, hout: 0.27, sediment: false },
    paint: (x, z) => (z < 0.02 ? 1 : (x > 2.4 && x < 2.7 && z < 0.16) ? 1 : 0), view: { x0: 0.6, z0: -0.01, L: 4.2, ve: 2, H: 420 }, crests: [[2.4, 2.7, 0.16]],
    paint2: (x, z) => (z < 0.02 ? 1 : (x > 3.0 && x < 3.3 && z < 0.21) ? 1 : 0), crests2: [[3.0, 3.3, 0.21]] },
  // waves over a submerged reef breaking on a sand beach
  waves: { L: 20, H: 1.0, dx: 0.0125, p: { type: 'wave', h0: 0.45, H: 0.12, T: 2.2, farEnd: 'beach', absorb: true, sediment: false },
    paint: (x, z) => { const bed = x < 9 ? 0.06 : 0.06 + (x - 9) * 0.07; if (z < bed) return 4; if (x > 6.5 && x < 7.8 && z < 0.32 - Math.abs(x - 7.15) * 0.3) return 1; return 0; }, view: { x0: 5.2, z0: -0.04, L: 10.8, ve: 3, H: 400 }, crests: [[6.5, 7.8, 0.32]] },
  // waves running up a plain 1:8 beach (a solid slope): the swash tongue on the slope
  beach: { L: 10, H: 0.7, dx: 0.01, p: { type: 'wave', h0: 0.30, H: 0.07, T: 1.8, farEnd: 'wall', absorb: true, sediment: false },
    paint: (x, z) => (z < Math.max(0.02, 0.02 + (x - 5.5) / 8) ? 1 : 0), view: { x0: 5.0, z0: 0.0, L: 4.0, ve: 2, H: 440 } },
  // the same beach as a bed of coarse sand (with SED=<bed speed-up>: the waves reshape it)
  sandbeach: { L: 10, H: 0.7, dx: 0.01, cls: 1, p: { type: 'wave', h0: 0.30, H: 0.07, T: 1.8, farEnd: 'wall', absorb: true, sediment: false },
    paint: (x, z) => (z < 0.02 ? 1 : z < 0.02 + Math.max(0.03, (x - 5.5) / 8) ? 4 : 0), view: { x0: 5.0, z0: 0.0, L: 4.0, ve: 2, H: 440 } },
  // the export video's case (2026-12-05): the walkthrough's sill and jump as exported, 20 m flume, sand bed to 0.1 m,
  // a solid sill 8-8.5 m to 0.2 m, 0.06 m2/s in at 0.30 m, 0.15 m tailwater; the case's own cell size
  exported: { L: 20, H: 1.0, dx: 0.0139958, cls: 1, p: { type: 'river', h0: 0.30, q: 0.06, hout: 0.15, sediment: false },
    paint: (x, z) => (z < 0.1 ? 4 : (x > 8 && x < 8.5 && z < 0.2) ? 1 : 0), view: { x0: 6.5, z0: 0.05, L: 7, ve: 4, H: 420 }, crests: [[8, 8.5, 0.2]] },
  // a dam break: 0.6 m of water released into 5 cm, against a far wall (the frameloop check's case)
  dambreak: { L: 6, H: 1.0, dx: 0.01, p: { type: 'wave', h0: 0.05, H: 0, T: 2.0, farEnd: 'wall', absorb: false, sediment: false },
    paint: () => 0, water: (x, z) => z < 0.05 || (x < 1.5 && z < 0.6), view: { x0: 0, z0: 0, L: 6, ve: 1, H: 280 } },
  // the susmass and shoaling checks' flume as a fixed bed: 12 cm waves, 2 s, on 1:40 (they lose height from 3 m)
  slope: { L: 12, H: 0.8, dx: 0.01, p: { type: 'wave', h0: 0.42, H: 0.12, T: 2.0, farEnd: 'wall', absorb: true, sediment: false },
    paint: (x, z) => (z < 0.08 + 0.025 * x ? 1 : 0), view: { x0: 1.0, z0: 0.05, L: 6.0, ve: 3, H: 420 } },
  // the check's smooth hump: a river over a cosine hump 0.1 m high
  hump: { L: 10, H: 0.6, dx: 0.01, p: { type: 'river', h0: 0.32, q: 0.12, hout: 0.30, sediment: false },
    paint: (x, z) => (z < 0.02 + (Math.abs(x - 4) < 1 ? 0.05 * (1 + Math.cos(Math.PI * (x - 4))) : 0) ? 1 : 0), view: { x0: 2.4, z0: -0.01, L: 3.6, ve: 2, H: 420 } },
};

(async () => {
  const which = process.argv[2] || 'jump', out = process.argv[3], secs = +(process.argv[4] || 12), fps = +(process.argv[5] || 30);
  // SCENEFILE: a scene.json saved from the page (or made by section.js from an imported section), as scene 'file':
  // its bed as sediment, its domain, scale and model settings, the whole flume in view
  if (which === 'file') {
    const sc = JSON.parse(fs.readFileSync(process.env.SCENEFILE, 'utf8')), pts = sc.bed.pts, field = sc.domain.scale === 'field';
    const bedAt = (x) => { for (let j = 1; j < pts.length; j++) if (x <= pts[j][0]) { const a = pts[j - 1], b = pts[j]; return a[1] + (x - a[0]) / Math.max(b[0] - a[0], 1e-9) * (b[1] - a[1]); } return pts[pts.length - 1][1]; };
    const ve = Math.max(1, Math.round(sc.domain.L / sc.domain.H / 4));
    SCENES.file = { L: sc.domain.L, H: sc.domain.H, dx: (field ? 0.2 : 0.01) * ({ draft: 2, normal: 1.4, fine: 1 }[sc.domain.res] || 1.4), cls: sc.bed.cls | 0, scale: field ? 'field' : 'lab',
      p: Object.assign({}, sc.model || {}), paint: (x, z) => (z < bedAt(x) ? 4 : 0), view: { x0: 0, z0: 0, L: sc.domain.L, ve, H: Math.round(1600 * sc.domain.H * ve / sc.domain.L) } };
  }
  const S = SCENES[which]; fs.mkdirSync(out, { recursive: true });
  if (process.env.VIEWJSON) fs.writeFileSync(process.env.VIEWJSON, JSON.stringify(Object.assign({ crests: S.crests || [] }, S.view)));
  const { create, globals } = await import('webgpu'); Object.assign(globalThis, globals);
  let M = null; globalThis.registerModel = (m) => { M = m; };
  // LOOKFILE: a JSON list of [old, new] text swaps applied to model.js before it runs (look studies:
  // trying colours and line weights without touching the model); each old text must occur exactly once
  let src = fs.readFileSync(path.join(__dirname, '..', 'model.js'), 'utf8');
  if (process.env.LOOKFILE) for (const [a, b] of JSON.parse(fs.readFileSync(process.env.LOOKFILE, 'utf8'))) {
    const n = src.split(a).length - 1; if (n !== 1) { console.log('LOOKFILE: ' + n + ' matches for ' + a); process.exit(1); } src = src.replace(a, b); }
  vm.runInThisContext(src, { filename: 'model.js' });
  const res = await M.init({ gpu: create(['adapter=' + (process.env.FLUME_ADAPTER || '4070'), 'backend=' + (process.env.FLUME_BACKEND || 'vulkan')]) }); if (!res.ok) { console.log(res.reason); process.exit(1); }
  const sdx = S.dx * +(process.env.DXF || 1);     // DXF: a factor on the scene's cell size (0.5: cells half as big)
  const nx = Math.round(S.L / sdx), nz = Math.round(S.H / sdx), N = nx * nz, dx = sdx;
  const r = { nx, nz, dx, mat: new Uint8Array(N), p1: new Float32Array(N), p2: new Float32Array(N), p3: new Float32Array(N), p4: new Float32Array(N), cls: new Uint8Array(N), frac: new Float32Array(N) };
  // material by the cell centre, coverage of every cell by 8x8 samples (as the page's painter: smooth
  // outlines, and the fractions the model cuts its cells by); CUT=0 keeps whole cells, for comparison
  const cover = (paint, rr) => { for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const m = paint((i + 0.5) * dx, (k + 0.5) * dx); let n = 0;
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) { const pm = paint((i + (a + 0.5) / 8) * dx, (k + (b + 0.5) / 8) * dx); if (pm === 1 || pm === 4) n++; }
    if (m) { rr.mat[i + nx * k] = m; if (m === 4 && S.cls != null) rr.cls[i + nx * k] = S.cls; } rr.frac[i + nx * k] = n / 64;
  } };
  cover(S.paint, r);
  if (process.env.CUT === '0') M.cutCells = false;
  if (process.env.BUB === '1') M.bubbles = true;   // closed air pockets rise out as bubbles (off by default)
  M.setScale(S.scale || 'lab'); Object.assign(M.p, S.p);
  if (process.env.SED) { M.p.sediment = process.env.SED !== '0'; if (+process.env.SED > 1) M.p.morfac = +process.env.SED; }   // the moving bed on (SED=1), or on with this bed speed-up
  M.setGrid({ nx, nz, dx }, r); M.reset();
  // a scene may start from its own water (the dam break: a column held behind a wall that is not there)
  if (S.water) { const f = new Float32Array(N); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) f[i + nx * k] = S.water((i + 0.5) * dx, (k + 0.5) * dx) ? 1 : 0; M.debug.write('f', f); }
  // VIEW=x0,z0,L,ve,H: another framing of the scene (close-ups, the reel's vertical crops; H in px at 1600 wide)
  if (process.env.VIEW) { const [x0, z0, L, ve, Hh] = process.env.VIEW.split(',').map(Number); S.view = Object.assign({}, S.view, { x0, z0, L, ve, H: Hh }); }
  // W: output width (1600 by default; 3840 for 4K), the height and line weights scale with it
  const W = +(process.env.W || 1600), up = W / 1600, H = Math.round(up * +(process.env.H || S.view.H || 480)), v = S.view, sc = W / v.L, ps = up * +(process.env.PSCALE || 1), view = { x0: v.x0, z0: v.z0, s: sc / ps, ve: v.ve, cw: W / ps, ch: H / ps, dpr: ps };   // the renderer takes CSS pixels and multiplies by dpr; PSCALE draws strokes and lines that many times wider (a close-up meeting an enlarged wide shot)
  const lw = Math.max(1, Math.round(ps));      // the cut line's half width in pixels
  // the section cut, as the page draws it: nothing inside solids and sediment (black), a pink line on
  // their edge; a ghost (an earlier design's cut, after SWITCH) as a fainter dashed pink line
  const maskOf = (paint) => { const m = new Uint8Array(W * H); for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) m[px + W * py] = paint(v.x0 + (px + 0.5) / sc, v.z0 + (H - py - 0.5) / (sc * v.ve)) ? 1 : 0; return m; };
  const edgeOf = (m, px, py) => { const me = m[px + W * py]; for (let dy = -lw; dy <= lw; dy++) for (let dx2 = -lw; dx2 <= lw; dx2++) { const qx = px + dx2, qy = py + dy; if (qx >= 0 && qy >= 0 && qx < W && qy < H && m[qx + W * qy] !== me) return true; } return false; };
  let inS = maskOf(S.paint), ghostMask = null;
  const mat = new Uint8ClampedArray(W * H * 4);
  const drawMat = () => {
    mat.fill(0);
    for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
      const o = 4 * (px + W * py), me = inS[px + W * py];
      if (edgeOf(inS, px, py)) { mat[o] = 255; mat[o + 1] = 46; mat[o + 2] = 147; mat[o + 3] = 255; }
      else if (ghostMask && edgeOf(ghostMask, px, py) && ((px + py) >> 2) % 2 === 0) { mat[o] = 255; mat[o + 1] = 46; mat[o + 2] = 147; mat[o + 3] = me ? 255 : 110; }
      else if (me) { mat[o + 3] = 255; }
    }
  };
  drawMat();
  let ghostWater = null, switched = false;
  // offscreen target and readback
  const fmt = 'rgba8unorm', tex = M.device.createTexture({ size: [W, H], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const bpr = Math.ceil(W * 4 / 256) * 256, rb = M.device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  M.format = fmt; M.render_ = null;
  const parts = process.env.PARTS; if (parts === 'none') M.particles = false;
  if (process.env.WIRES) { M.wires.on = true; M.setWires(process.env.WIRES.split(',').map(Number)); }
  if (process.env.COMB) { M.comb.on = true; if (process.env.COMB !== '1') M.setComb(+process.env.COMB); }
  if (process.env.STREAK) { M.streak = true; M.exposure = +process.env.STREAK; if (process.env.LIGHT) M.expLight = +process.env.LIGHT; if (process.env.GAIN) M.expGain = +process.env.GAIN; }
  else if (parts) M.drawKinds = parts;
  // DTV: the speed the fixed step is sized for (fixed steps repeat exactly from run to run, so a close-up
  // rendered in a second run shows the same flow; the page's own stepping follows the GPU's timing)
  const dt = 0.4 * dx / +(process.env.DTV || 1.5), perFrame = 1 / fps, warm = +(process.env.WARM || 4), pageStep = process.env.PAGE === '1';
  if (pageStep) M.settle = 10;
  let frame = 0;
  for (let t = -warm; t < secs; t += perFrame) {
    if (process.env.SWITCH && S.paint2 && !switched && t >= +process.env.SWITCH) {
      // the design changes, as on the page: the old cut and mean water line become the ghost
      switched = true; ghostWater = M.meanSurface(); ghostMask = inS;
      const r2 = { nx, nz, dx, mat: new Uint8Array(N), p1: new Float32Array(N), p2: new Float32Array(N), p3: new Float32Array(N), p4: new Float32Array(N), cls: new Uint8Array(N), frac: new Float32Array(N) };
      cover(S.paint2, r2);
      M.setRaster(r2); inS = maskOf(S.paint2); drawMat();
      if (S.crests2) S.view.crests = S.crests2;
    }
    if (pageStep) {
      // PAGE=1: stepped as the page steps (every-frame time step from the fastest water; breaking and
      // impact jets outrun a fixed step), M.frame moving the particles; until the model reaches t
      let guard = 0; while (M.t < (t + warm + perFrame) - 1e-9 && guard++ < 400) { M.frame(perFrame, true); await M.device.queue.onSubmittedWorkDone(); await new Promise(res => setTimeout(res, 1)); }
    } else {
      const n = Math.max(1, Math.round(perFrame / dt));
      await M.debug.steps(n, dt);
      M.stepParticles(n * dt);                     // the particles move by this frame's model time
    }
    if (t < 0) { if (process.env.SECTION && frame % 1 === 0) await M.debug.readColumns(); continue; }
    const skip = process.env.FRAMES && !process.env.FRAMES.split(',').includes(String(frame));
    if (skip && !M.streak) { frame++; continue; }
    if (process.env.SECTION) { M.wantSection = true; await M.debug.readColumns(); fs.writeFileSync(path.join(out, 's' + String(frame).padStart(5, '0') + '.json'), JSON.stringify(Object.assign({ ghost: ghostWater, crests: S.view.crests || [] }, M.sectionLines()))); }
    M.render(Object.assign({}, view, { target: tex, _rb: true }));
    // a moving bed is drawn where it is now: under each column's bed height (between column centres: a line)
    if (!skip && M.p.sediment) {
      const b = await M.debug.read('bed'), zAt = (x) => { const g = x / dx - 0.5, i0 = Math.min(Math.max(Math.floor(g), 0), nx - 1), i1 = Math.min(i0 + 1, nx - 1), a = Math.min(Math.max(g - i0, 0), 1), z0 = b[3 * i0], z1 = b[3 * i1]; return z0 < 0 || z1 < 0 ? -1 : z0 + a * (z1 - z0); };
      const m = new Uint8Array(W * H);
      for (let px = 0; px < W; px++) { const x = v.x0 + (px + 0.5) / sc, zb = zAt(x); for (let py = 0; py < H; py++) { const z = v.z0 + (H - py - 0.5) / (sc * v.ve); m[px + W * py] = (S.paint(x, z) === 1 || (zb >= 0 && z < zb)) ? 1 : 0; } }
      inS = m; drawMat();
    }
    if (skip) { await M.device.queue.onSubmittedWorkDone(); frame++; continue; }
    const e = M.device.createCommandEncoder(); e.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [W, H]); M.device.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ); const src = new Uint8Array(rb.getMappedRange());
    const img = Buffer.alloc(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const so = y * bpr + x * 4, o = 4 * (x + W * y), a = src[so + 3] / 255;
      // black, then water and particles (premultiplied), then solids on top
      let R = src[so], G = src[so + 1], B = src[so + 2];
      const ma = mat[o + 3] / 255; R = R * (1 - ma) + mat[o] * ma; G = G * (1 - ma) + mat[o + 1] * ma; B = B * (1 - ma) + mat[o + 2] * ma;
      img[o] = R; img[o + 1] = G; img[o + 2] = B; img[o + 3] = 255;
    }
    rb.unmap();
    png(path.join(out, 'f' + String(frame++).padStart(5, '0') + '.png'), W, H, img);
  }
  if (!process.env.FRAMES && !process.env.NOVIDEO) cp.execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-framerate', String(fps), '-i', path.join(out, 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', path.join(out, which + '.mp4')]);
  console.log('wrote', frame, 'frames and', path.join(out, which + '.mp4'));
  process.exit(0);
})();
