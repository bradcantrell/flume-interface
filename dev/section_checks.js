// Checks for section.js (a section cut from a modelled surface becomes the flume's bed): node dev/section_checks.js
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');
const ROOT = path.join(__dirname, '..');
const SURFACE = require(path.join(ROOT, 'surface.js')), SEC = require(path.join(ROOT, 'section.js'));

// The importer is sediment-interface's file, vendored by dev/sync_surface.sh: the copy must match its lock.
{
  const fs = require('fs'), crypto = require('crypto');
  const lock = fs.existsSync(path.join(ROOT, 'dev', 'surface.lock')) ? fs.readFileSync(path.join(ROOT, 'dev', 'surface.lock'), 'utf8') : '';
  const want = (lock.match(/^sha256 ([0-9a-f]{64})/m) || [])[1], commit = ((lock.match(/^commit (\w+)/m) || [])[1] || '').slice(0, 7);
  const body = fs.readFileSync(path.join(ROOT, 'surface.js'), 'utf8').split('\n').slice(2).join('\n');
  const got = crypto.createHash('sha256').update(body).digest('hex');
  const ok = !!want && got === want;
  console.log((ok ? '  PASS  ' : '  FAIL  ') + 'the vendored importer matches dev/surface.lock  — ' + (ok ? 'sediment-interface ' + commit : 'edited here or no lock: change it in sediment-interface, then bash dev/sync_surface.sh'));
  if (!ok) process.exitCode = 1;
}
let failures = 0, passes = 0;
const check = (ok, label, detail) => { console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  — ' + detail : ''}`); ok ? passes++ : failures++; };
// the interface's own test of a scene, taken from index.html
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const validScene = vm.runInNewContext('(' + html.match(/function validScene\(s\) \{[\s\S]*?\n\}/)[0] + ')');
// a valley: z = 2 + 0.01 x - 3 exp(-((y - 100) / 20)^2), 300 m by 200 m, as a mesh
const f = (x, y) => 2 + 0.01 * x - 3 * Math.exp(-Math.pow((y - 100) / 20, 2));
const L = ['o terrain']; const n = 150, m = 100;
for (let b = 0; b <= m; b++) for (let a = 0; a <= n; a++) L.push(`v ${a * 2} ${b * 2} ${f(a * 2, b * 2)}`);
for (let b = 0; b < m; b++) for (let a = 0; a < n; a++) { const i = 1 + a + (n + 1) * b; L.push(`f ${i} ${i + 1} ${i + n + 2} ${i + n + 1}`); }
const mesh = SURFACE.parseOBJ(L.join('\n'));
const opts = { cur: { type: 'river', h0: 6, q: 6, hout: 6, sediment: true }, dx: { lab: 0.01, field: 0.2 }, res: { draft: 2, normal: 1.4, fine: 1 }, resNow: 'normal', cls: 1 };
const bedAt = (pts, x) => { for (let j = 1; j < pts.length; j++) if (x <= pts[j][0]) { const a = pts[j - 1], b = pts[j], t = (x - a[0]) / Math.max(b[0] - a[0], 1e-9); return a[1] + t * (b[1] - a[1]); } return pts[pts.length - 1][1]; };

console.log('=== a section becomes the flume\'s bed ===');
// 1. across the valley, 200 m: field scale, real length, the bed the ground's own shape, the water at its level
{
  const sec = SURFACE.section(mesh, [50, 0], [50, 200], 600), r = SEC.toScene(sec, Object.assign({}, opts, { level: 1.0 })), sc = r.scene, i = r.info;
  let worst = 0; for (let x = 2; x < sc.domain.L - 2; x += 1.7) worst = Math.max(worst, Math.abs(bedAt(sc.bed.pts, x) + i.floor - f(50, x + sec.s[0])));
  check(!r.error && validScene(sc) && sc.domain.scale === 'field' && Math.abs(sc.domain.L - 200) < 0.7 && sc.bed.pts[0][0] === 0 && Math.abs(sc.bed.pts[sc.bed.pts.length - 1][0] - sc.domain.L) < 1e-9
        && worst < 0.2 && sc.bed.pts.length < 80 && Math.abs(sc.model.h0 - (1.0 - i.floor)) < 1e-3 && sc.model.hout === sc.model.h0 && sc.model.q === 6 && sc.bed.cls === 1
        && i.floor < i.lowest - 0.4 && sc.domain.H > sc.model.h0 && sc.domain.H > i.highest - i.floor && sc.shapes.length === 0,
    'a section across a valley becomes a field-scale flume of its real length, its bed the ground along the line, the water at the level asked for',
    `${sc.domain.L} m long, ${sc.domain.H} m high, ${sc.domain.scale} scale, ${sc.bed.pts.length} bed points within ${worst.toFixed(3)} m of the ground; floor ${i.floor.toFixed(2)} m under ground ${i.lowest.toFixed(2)}..${i.highest.toFixed(2)} m; water ${sc.model.h0} m above the floor (${i.depth.toFixed(2)} m deep)`);
  // the valley's sides stand above 1 m of water: the picker is told the line starts and ends on dry ground; along the channel it does not
  const along = SEC.toScene(SURFACE.section(mesh, [20, 100], [180, 100], 600), Object.assign({}, opts, { level: 1.0 })).info;
  check(i.startDry && i.endDry && !along.startDry && !along.endDry && Math.abs(along.length - 160) < 0.7, 'the section knows when its ends are on dry ground, across a valley, and not along its channel',
    `across: start dry ${i.startDry}, end dry ${i.endDry}; along the channel, ${along.length.toFixed(0)} m: ${along.startDry}, ${along.endDry}`);
  // from a lab flume the discharge is the field scale's own, not the lab's 0.1; from a field flume it is kept
  const fromLab = SEC.toScene(sec, Object.assign({}, opts, { level: 1.0, scaleNow: 'lab', cur: { type: 'wave', q: 0.1, H: 0.08, sediment: false } })).scene.model;
  const fromField = SEC.toScene(sec, Object.assign({}, opts, { level: 1.0, scaleNow: 'field' })).scene.model;
  check(fromLab.q === undefined && fromLab.H === undefined && fromLab.type === 'wave' && fromLab.sediment === false && fromField.q === 6,
    'changing scale, the discharge and the waves take the new scale\'s own values; the kind of flume and its switches carry over', `from a lab flume: q ${fromLab.q}, type ${fromLab.type}; from a field flume: q ${fromField.q}`);
  // drawn the other way, the section is mirrored: the water comes from the other end
  const back = SEC.toScene(SURFACE.section(mesh, [50, 200], [50, 0], 600), Object.assign({}, opts, { level: 1.0 })).scene;
  const a = bedAt(sc.bed.pts, 60), b = bedAt(back.bed.pts, back.domain.L - 60);
  check(Math.abs(a - b) < 0.05, 'the line\'s direction is the flume\'s: drawn the other way the bed is mirrored', `bed 60 m from the start ${a.toFixed(2)} m, and 60 m from the end of the reversed section ${b.toFixed(2)} m`);
}
// 2. a short section is a lab flume; a line that runs off the model keeps only the ground; one that is too long is refused; so is water under the ground
{
  const lab = SEC.toScene(SURFACE.section(mesh, [100, 90], [100, 110], 400), Object.assign({}, opts, { level: 0.5 }));
  const off = SEC.toScene(SURFACE.section(mesh, [250, 100], [350, 100], 400), Object.assign({}, opts, { level: 2.5 }));
  const flat = SURFACE.parseOBJ('o terrain\nv 0 0 0\nv 9000 0 0\nv 9000 50 -4\nv 0 50 -4\nf 1 2 3 4');
  const long = SEC.toScene(SURFACE.section(flat, [0, 25], [9000, 25], 600), Object.assign({}, opts, { level: -1 }));
  const coarse = SEC.toScene(SURFACE.section(flat, [0, 25], [800, 25], 600), Object.assign({}, opts, { level: -1 }));
  const dry = SEC.toScene(SURFACE.section(mesh, [50, 0], [50, 200], 600), Object.assign({}, opts, { level: -5 }));
  const none = SEC.toScene(SURFACE.section(mesh, [400, 0], [500, 0], 100), opts);
  check(lab.scene && lab.scene.domain.scale === 'lab' && Math.abs(lab.scene.domain.L - 20) < 0.1 && validScene(lab.scene)
        && off.scene && Math.abs(off.scene.domain.L - 50) < 0.6
        && long.error && /Draw a shorter line/.test(long.error) && coarse.scene && coarse.scene.domain.res === 'draft'
        && dry.error && /under the lowest ground/.test(dry.error) && none.error && /does not cross any ground/.test(none.error),
    'a short section is a lab flume, a line off the model\'s edge keeps the ground it crosses, a long one takes a coarser grid or is refused, and each refusal says why',
    `20 m: ${lab.scene.domain.scale}; off the edge: ${off.scene.domain.L} m of ground; 800 m: ${coarse.scene.domain.res}; 9 km: "${long.error}"; "${dry.error}"; "${none.error}"`);
}
console.log(failures ? `\nSECTION FAIL — ${failures} check(s)` : `\nSECTION PASS — ${passes} checks`);
process.exit(failures ? 1 : 0);
