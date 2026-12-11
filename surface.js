// Vendored from bradcantrell/sediment-interface (surface.js), where it is changed and checked (dev/surface_checks.js).
// Written by dev/sync_surface.sh. Do not edit. The flume uses parseOBJ, heightGrid and section.
// Imported surfaces: a mesh modelled in Rhino or Blender, read from an OBJ file and turned into a grid of
// heights the models can run on (Brad 2026-12-10). Stage 1: this file stands alone, no page loads it yet.
//
//   const model = SURFACE.parseOBJ(text, { up: 'auto' | 'z' | 'y', scale: 1 })
//     -> { groups: [{ name, tris: Float64Array (9 numbers a triangle: x y z, three times), bounds,
//                     edges: Uint8Array (a triangle's edges that are edges of the modelled face) }],
//          bounds: { min: [x, y, z], max: [x, y, z] }, up: 'z' | 'y' (what the file was read as),
//          counts: { vertices, triangles, skipped } }
//   const grid = SURFACE.heightGrid(model, window, nx, ny, { groups: ['terrain'] })
//     -> { z: Float32Array(nx * ny) (NaN where the surface has nothing), nx, ny, cellL, cellW (m),
//          covered (share of cells with a height), zMin, zMax }
//
// Units are metres: a model drawn at real size stays at real size (scale is for files in other units,
// 0.001 for millimetres). Coordinates come out Z-up, as Rhino has them: x east, y north, z up. A Y-up
// file (Blender's OBJ export by default) is turned so its y becomes z. 'auto' reads the axis with the
// smaller extent of y and z as up, which is right for terrain (wider than it is tall) and is reported
// in model.up so the page can show it and let it be changed.
//
// Named objects and groups stay apart ('o' and 'g' lines; a Rhino layer exports as a group), so a later
// stage can make each one a structure that moves. The first face before any name goes in 'default'.
//
// Curves come through too ('l' lines: Rhino and Blender write curves and loose edges so), as each group's
// pts, the points along them. A group whose name starts with inflow, inlet, outflow or outlet marks where
// water comes in or goes out (SURFACE.openings): it is left out of the ground, and where it lies along an
// edge of the site window it becomes an opening there, as long as the stretch of edge it covers. A number
// at the end of an inflow's name is its discharge in m3/s (inflow_30, 'inflow 12.5').
//
// The ground and what stands on it (stage 5). The ground is the groups named for it (terrain, ground, topo,
// site, land, bed, dem, surface, anywhere in the name) or, with none so named, the group that covers the
// most ground. Every other group with faces that is not a marker is a structure (SURFACE.structures): its
// outline seen from above (the convex hull of its points, so a hooked or hollow shape is filled in) and its
// top and base, for the page to make an object of that can be moved. Structures are not part of the
// height grid: the ground under them is the ground's own.
//
// The site window is a rectangle on the model, in metres: { cx, cy (its centre), length (along the
// flow, the grid's x), width, rotation (radians, anticlockwise seen from above) }. Seen from above with
// north up and no rotation, column 0 is its west edge and row 0 its north edge, as on the screen.
// Each cell takes the surface's height at its centre, and where surfaces overlap the highest one: a
// grid of heights has no overhangs. A feature narrower than a cell can fall between centres.
'use strict';
const SURFACE = (() => {
  function parseOBJ(text, opts = {}) {
    const scale = opts.scale || 1;
    const V = [];                                  // x, y, z as written
    const groups = new Map(), curves = new Map();
    let cur = null, curName = null, skipped = 0;
    const group = (name) => { if (!groups.has(name)) { const a = []; a.fl = []; groups.set(name, a); curves.set(name, []); } cur = groups.get(name); curName = name; };
    const lines = text.split(/\r?\n/);
    for (let n = 0; n < lines.length; n++) {
      let ln = lines[n];
      while (ln.endsWith('\\') && n + 1 < lines.length) ln = ln.slice(0, -1) + ' ' + lines[++n];   // continued line
      const c0 = ln.charCodeAt(0);
      if (c0 === 118 && ln.charCodeAt(1) === 32) {                 // 'v '
        const p = ln.split(/\s+/);
        V.push(+p[1] * scale, +p[2] * scale, +p[3] * scale);
      } else if (c0 === 102 && ln.charCodeAt(1) === 32) {          // 'f '
        const p = ln.trim().split(/\s+/), idx = [];
        for (let q = 1; q < p.length; q++) {
          let i = parseInt(p[q], 10);                              // 'v', 'v/vt', 'v//vn', 'v/vt/vn'
          if (i < 0) i = V.length / 3 + i + 1;                     // counted back from the last vertex
          if (!(i >= 1 && i <= V.length / 3)) { idx.length = 0; break; }
          idx.push(i - 1);
        }
        if (idx.length < 3) { skipped++; continue; }
        if (!cur) group('default');
        // a fan: quads and n-gons. Which of each triangle's three edges are edges of the face as it was modelled
        // (bit 1 the first, 2 the second, 4 the third): the fan's own diagonals are not, and are left out of the wireframe.
        for (let q = 1; q + 1 < idx.length; q++) { cur.push(idx[0], idx[q], idx[q + 1]); cur.fl.push((q === 1 ? 1 : 0) | 2 | (q + 2 === idx.length ? 4 : 0)); }
      } else if (c0 === 108 && ln.charCodeAt(1) === 32) {          // 'l ': a curve, as the vertices along it
        const p = ln.trim().split(/\s+/);
        if (!cur) group('default');
        for (let q = 1; q < p.length; q++) { let i = parseInt(p[q], 10); if (i < 0) i = V.length / 3 + i + 1; if (i >= 1 && i <= V.length / 3) curves.get(curName).push(i - 1); }
      } else if ((c0 === 111 || c0 === 103) && ln.charCodeAt(1) === 32) {   // 'o ' or 'g '
        group(ln.slice(2).trim() || 'default');
      }
    }
    // which way is up
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let q = 0; q < V.length; q += 3) for (let a = 0; a < 3; a++) { const v = V[q + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
    let up = opts.up || 'auto';
    if (up === 'auto') up = (hi[1] - lo[1]) < (hi[2] - lo[2]) ? 'y' : 'z';
    const X = (q) => V[q], Y = up === 'y' ? (q) => -V[q + 2] : (q) => V[q + 1], Z = up === 'y' ? (q) => V[q + 1] : (q) => V[q + 2];
    const out = [], all = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
    let nTri = 0;
    for (const [name, idx] of groups) {
      const cv = curves.get(name);
      if (!idx.length && !cv.length) continue;
      const pts = new Float64Array(cv.length * 3);
      for (let q = 0; q < cv.length; q++) { const t = cv[q] * 3; pts[q * 3] = X(t); pts[q * 3 + 1] = Y(t); pts[q * 3 + 2] = Z(t); }
      if (!idx.length) { out.push({ name, tris: new Float64Array(0), edges: new Uint8Array(0), pts, bounds: null }); continue; }     // curves only: not ground, and not in the model's bounds
      const tris = new Float64Array(idx.length * 3), b = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
      for (let q = 0; q < idx.length; q++) {
        const s = idx[q] * 3, p = [X(s), Y(s), Z(s)];
        tris[q * 3] = p[0]; tris[q * 3 + 1] = p[1]; tris[q * 3 + 2] = p[2];
        for (let a = 0; a < 3; a++) { if (p[a] < b.min[a]) b.min[a] = p[a]; if (p[a] > b.max[a]) b.max[a] = p[a]; }
      }
      for (let a = 0; a < 3; a++) { if (b.min[a] < all.min[a]) all.min[a] = b.min[a]; if (b.max[a] > all.max[a]) all.max[a] = b.max[a]; }
      nTri += idx.length / 3;
      out.push({ name, tris, edges: Uint8Array.from(idx.fl), pts, bounds: b });
    }
    return { groups: out, bounds: all, up, counts: { vertices: V.length / 3, triangles: nTri, skipped } };
  }

  // The whole model seen from above, as a window of the given proportions (length : width) around it.
  function fitWindow(model, aspect = 16 / 9) {
    const b = model.bounds, sx = b.max[0] - b.min[0], sy = b.max[1] - b.min[1];
    const length = Math.max(sx, sy * aspect);
    return { cx: (b.min[0] + b.max[0]) / 2, cy: (b.min[1] + b.max[1]) / 2, length, width: length / aspect, rotation: 0 };
  }

  function heightGrid(model, win, nx, ny, opts = {}) {
    const z = new Float32Array(nx * ny).fill(NaN);
    const cellL = win.length / nx, cellW = win.width / ny;
    const co = Math.cos(win.rotation || 0), si = Math.sin(win.rotation || 0);
    // world (x, y) -> grid (column, row), continuous; cell (i, j) has its centre at (i + 0.5, j + 0.5)
    const gi = (x, y) => (((x - win.cx) * co + (y - win.cy) * si) + win.length / 2) / cellL;
    const gj = (x, y) => (win.width / 2 - (-(x - win.cx) * si + (y - win.cy) * co)) / cellW;
    const want = new Set(opts.groups || terrainGroups(model));           // by default the ground alone: no markers, no structures
    for (const g of model.groups) {
      if (!want.has(g.name)) continue;
      const T = g.tris;
      for (let q = 0; q < T.length; q += 9) {
        const ax = gi(T[q], T[q + 1]), ay = gj(T[q], T[q + 1]), az = T[q + 2];
        const bx = gi(T[q + 3], T[q + 4]), by = gj(T[q + 3], T[q + 4]), bz = T[q + 5];
        const cx = gi(T[q + 6], T[q + 7]), cy = gj(T[q + 6], T[q + 7]), cz = T[q + 8];
        const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (Math.abs(area) < 1e-12) continue;                       // seen edge-on from above: a vertical face
        const i0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)), i1 = Math.min(nx - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
        const j0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)), j1 = Math.min(ny - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
        for (let j = j0; j <= j1; j++) {
          const py = j + 0.5;
          for (let i = i0; i <= i1; i++) {
            const px = i + 0.5;
            const wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
            const wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
            const wc = 1 - wa - wb;
            if (wa < -1e-9 || wb < -1e-9 || wc < -1e-9) continue;   // on an edge counts, so neighbours leave no gap
            const h = wa * az + wb * bz + wc * cz, k = i + nx * j;
            if (!(z[k] >= h)) z[k] = h;                             // the highest surface; NaN gives way
          }
        }
      }
    }
    let n = 0, zMin = Infinity, zMax = -Infinity;
    for (let k = 0; k < z.length; k++) if (z[k] === z[k]) { n++; if (z[k] < zMin) zMin = z[k]; if (z[k] > zMax) zMax = z[k]; }
    return { z, nx, ny, cellL, cellW, covered: n / z.length, zMin: n ? zMin : NaN, zMax: n ? zMax : NaN };
  }

  // inflow, inlet, outflow, outlet (any case, anything after): { kind: 'in' | 'out', q }
  function openingName(name) {
    const m = /^\s*(inflow|inlet|outflow|outlet)/i.exec(name || '');
    if (!m) return null;
    const out = /^out/i.test(m[1]), n = /(\d+(?:\.\d+)?)\s*(?:m3\/?s|cms)?\s*$/i.exec(name);
    return { kind: out ? 'out' : 'in', q: !out && n ? +n[1] : 0 };
  }
  // The openings the model marks on a window: [{ edge, a, b, kind, q, name }], a and b in metres along the
  // edge (from its north end on W and E, from its west end on N and S). A marker counts for the edge its
  // points lie nearest on average, if that is within reach (a tenth of the window's width by default).
  function openings(model, win, opts = {}) {
    const reach = opts.reach == null ? 0.1 * win.width : opts.reach, out = [];
    const co = Math.cos(win.rotation || 0), si = Math.sin(win.rotation || 0), L = win.length, Wd = win.width;
    for (const g of model.groups) {
      const what = openingName(g.name); if (!what) continue;
      const P = g.pts && g.pts.length ? g.pts : g.tris, n = P.length / 3; if (!n) continue;
      const us = [], vs = [], dist = { W: 0, E: 0, N: 0, S: 0 };
      for (let q = 0; q < n; q++) {
        const x = P[q * 3] - win.cx, y = P[q * 3 + 1] - win.cy, u = x * co + y * si + L / 2, v = Wd / 2 - (-x * si + y * co);   // u from the west edge, v from the north edge
        us.push(u); vs.push(v);
        dist.W += Math.abs(u); dist.E += Math.abs(u - L); dist.N += Math.abs(v); dist.S += Math.abs(v - Wd);
      }
      let edge = 'W'; for (const e of ['E', 'N', 'S']) if (dist[e] < dist[edge]) edge = e;
      if (dist[edge] / n > reach) continue;
      const along = (edge === 'W' || edge === 'E') ? vs : us, len = (edge === 'W' || edge === 'E') ? Wd : L;
      const a = Math.max(0, Math.min(...along)), b = Math.min(len, Math.max(...along));
      if (b - a <= 0) continue;
      out.push({ edge, a, b, kind: what.kind, q: what.q, name: g.name });
    }
    return out;
  }

  // The mesh as it was modelled, seen from above inside a site window: the edges of its faces as line segments
  // in the window's own metres (u from the west edge, v from the north edge), four numbers a segment. The ground
  // groups by default. An edge two faces share comes twice. Past opts.max segments (2 million) it stops and
  // says so (tooMany): a mesh that fine is not drawn line by line.
  function wireframe(model, win, opts) {
    opts = opts || {};
    const names = new Set(opts.groups || terrainGroups(model)), max = opts.max || 2e6;
    const co = Math.cos(win.rotation || 0), si = Math.sin(win.rotation || 0), L = win.length, Wd = win.width;
    let cap = 4096, segs = new Float32Array(cap * 4), n = 0, sum = 0, tooMany = false;
    const P = [0, 0, 0, 0, 0, 0];
    outer: for (const g of model.groups) {
      if (!names.has(g.name) || !g.tris.length) continue;
      const T = g.tris, E = g.edges, nt = T.length / 9;
      for (let t = 0; t < nt; t++) {
        const fl = E && E.length === nt ? E[t] : 7; if (!fl) continue;
        let lo = 0, hi = 0, no = 0, so = 0;
        for (let k = 0; k < 3; k++) {
          const dx = T[t * 9 + k * 3] - win.cx, dy = T[t * 9 + k * 3 + 1] - win.cy;
          const u = dx * co + dy * si + L / 2, v = Wd / 2 - (-dx * si + dy * co);
          P[k * 2] = u; P[k * 2 + 1] = v;
          if (u < 0) lo++; else if (u > L) hi++; if (v < 0) no++; else if (v > Wd) so++;
        }
        if (lo === 3 || hi === 3 || no === 3 || so === 3) continue;          // wholly off one side of the window
        for (let k = 0; k < 3; k++) {
          if (!(fl & (1 << k))) continue;
          const a = k * 2, b = ((k + 1) % 3) * 2;
          if (n >= max) { tooMany = true; break outer; }
          if (n === cap) { cap *= 2; const s2 = new Float32Array(cap * 4); s2.set(segs); segs = s2; }
          segs[n * 4] = P[a]; segs[n * 4 + 1] = P[a + 1]; segs[n * 4 + 2] = P[b]; segs[n * 4 + 3] = P[b + 1];
          sum += Math.hypot(P[b] - P[a], P[b + 1] - P[a + 1]); n++;
        }
      }
    }
    return { segs: segs.subarray(0, n * 4), n, meanLength: n ? sum / n : 0, tooMany };
  }

  // the names of the groups that are the ground
  function terrainGroups(model) {
    const solid = model.groups.filter(g => g.tris.length && !openingName(g.name));
    const named = solid.filter(g => /terrain|ground|topo|site|land|bed|dem|surface/i.test(g.name));
    if (named.length) return named.map(g => g.name);
    let best = null, area = -1;
    for (const g of solid) { const a = (g.bounds.max[0] - g.bounds.min[0]) * (g.bounds.max[1] - g.bounds.min[1]); if (a > area) { area = a; best = g; } }
    return best ? [best.name] : [];
  }
  // the convex hull of points [[x, y], ...], anticlockwise (Andrew's monotone chain)
  function hull(pts) {
    const P = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (P.length < 3) return P;
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo = [], up = [];
    for (const p of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let k = P.length - 1; k >= 0; k--) { const p = P[k]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    lo.pop(); up.pop(); return lo.concat(up);
  }
  // What stands on the ground: [{ name, outline: [[x, y], ...] in model metres, top, base, centre: [x, y] }]
  function structures(model) {
    const ground = new Set(terrainGroups(model)), out = [];
    for (const g of model.groups) {
      if (!g.tris.length || ground.has(g.name) || openingName(g.name)) continue;
      const pts = [], seen = new Set();
      for (let q = 0; q < g.tris.length; q += 3) { const k = g.tris[q].toFixed(3) + ',' + g.tris[q + 1].toFixed(3); if (!seen.has(k)) { seen.add(k); pts.push([g.tris[q], g.tris[q + 1]]); } }
      const h = hull(pts); if (h.length < 3) continue;
      let cx = 0, cy = 0; for (const p of h) { cx += p[0]; cy += p[1]; }
      out.push({ name: g.name, outline: h, top: g.bounds.max[2], base: g.bounds.min[2], centre: [cx / h.length, cy / h.length] });
    }
    return out;
  }

  // A section cut through the ground from a to b ([x, y] in model metres): n heights at even steps along the
  // line, the first half a step from a. { s: Float64Array (metres from a), z: Float32Array (NaN where the
  // model has no ground), length }. For the flume, which runs on a section.
  function section(model, a, b, n = 400, opts = {}) {
    const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy);
    const g = heightGrid(model, { cx: (a[0] + b[0]) / 2, cy: (a[1] + b[1]) / 2, length, width: Math.max(length / n, 1e-6), rotation: Math.atan2(dy, dx) }, n, 1, opts);
    const s = new Float64Array(n); for (let k = 0; k < n; k++) s[k] = (k + 0.5) * length / n;
    return { s, z: g.z, length };
  }

  return { parseOBJ, fitWindow, heightGrid, openings, openingName, terrainGroups, structures, section, wireframe };
})();
if (typeof module !== 'undefined') module.exports = SURFACE;
