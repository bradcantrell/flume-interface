// Flume model: how the water moves, on the GPU (WebGPU).
//
// A 2D section (x along the flume, z up) on a staggered MAC grid. Each step:
//   extrapolate velocity into the air, semi-Lagrangian advection (RK2) + gravity,
//   boundaries (river inflow/outflow or wave paddle), sponge (wave flume),
//   pressure: CG preconditioned by a geometric multigrid V-cycle (red-black Gauss-Seidel),
//   projection, conservative directional-split PLIC volume of fluid (Weymouth-Yue).
//
// The interface hands the model a material raster (see MODEL EXTENSION POINT in index.html).
// Solid and sediment are walls, cut along the drawn outline where the raster says how much of each
// cell they cover (cut cells: see CUT below); the sediment bed moves. Porous and plant cells are
// water with drag: Darcy-Forchheimer for porous (van Gent coefficients, superficial velocity,
// as OpenFOAM's porosityForce), 1/2 Cd a |u| u on horizontal flow for plants. Turbulence is a
// Smagorinsky eddy viscosity; walls and the bed have log-law friction with ks = 2.5 d50.
// Porous cells keep full volume for water (no porosity in storage), as in the OpenFOAM export.
// Everything here runs in a browser or in Node (Dawn).
(function () {
  'use strict';

  const G = 9.81;
  // depth-scale mixing in river flow (audit C1): K(z) = KPAR kappa u* z (1 - z/h), shielded where the flow
  // resolves its own eddies; KPAR scales it (tuned against Keulegan's law)
  const KPAR_DEFAULT = 1.0;
  // column-and-row sweep pairs that find air open to the sky (see skyInit)
  const SKY_SWEEPS = 4;
  // the bubble pass (see skyInit) runs every BUB_EVERY steps, with that many steps' worth of rise
  const BUB_EVERY = 8;
  // momentum near the surface (audit I1): flux form all the way to the surface, less u div(u), instead of
  // the semi-Lagrangian band where any air is in the stencil; M.fluxSurf / M.divc switch it for tests
  // velocity just above the surface: continue the profile linearly from the two faces below (M.exlin 0: the average)
  const EXCU = () => ({ EXLINU: M.exlinU != null ? M.exlinU : 0 }), EXCW = () => ({ EXLINW: M.exlinW != null ? M.exlinW : 1 });
  const ADVC = () => ({ FLUXSURF: M.fluxSurf != null ? M.fluxSurf : 1, DIVC: M.divc != null ? M.divc : 1 });
  const COMB = { S: 14, M: 600, P: 10, te: 1 / 60 };
  const WIRE = { W: 4, R: 16, K: 48 };                     // bubble wires: wires, timelines kept per wire, marks per timeline     // smoke comb: release points, ring length, pulse every P, release interval (s)
  const K_CG = 8;            // CG iterations per step (8 reaches the single-precision floor, see spike)
  const CFL = 0.4;
  const NU_WATER = 1e-6;     // m2/s
  const CS_SMAG = 0.17;      // Smagorinsky constant
  const CS_ROLL = 0.17;      // ... within two cells of air (stage 9: tuned against the jump roller)
  // k-omega (stage 10): limiter coefficients, buoyancy coefficient, floors for k (m2/s2) and omega (1/s)
  // diffU/diffW in k-omega mode take the eddy viscosity on each face (the mean of the two velocity cells):
  // nu times the Laplacian with a viscosity varying in height is not d/dz(nu du/dz), and for a log profile
  // it is a spurious braking -u*^2/z through the whole depth (the river lost 6 times its bed friction)
  const FU = 'fn fu(nu:f32, a:f32, b:f32) -> f32 { if (FS0 == 0u) { return 1.0; } return 0.5*(nu + prm.nu + 0.5*(a + b))/nu; }\n';
  const KWC = 'const KW_L1: f32 = 0.2;\nconst KW_L2: f32 = 0.05;\noverride KW_AB: f32 = 1.36;\nconst KW_K0: f32 = 1e-8;\nconst KW_W0: f32 = 0.05;\n';
  // velocity gradients at a cell centre: (p0 = 2 S_ij S_ij, p_Omega = 2 Omega_ij Omega_ij), as the Smagorinsky kernel takes them
  const KWG = `fn grads(i:u32, k:u32) -> vec2f { let N = prm.nx; let W = prm.nx + 1u; let dx = prm.dx;
  let dudx = (u[i+1u+W*k] - u[i+W*k])/dx; let dwdz = (w[i+N*(k+1u)] - w[i+N*k])/dx;
  let kd = select(k, k - 1u, k > 0u); let ku = min(k + 1u, prm.nz - 1u); let id = select(i, i - 1u, i > 0u); let iu = min(i + 1u, prm.nx - 1u);
  let ucu = 0.5*(u[i+W*ku] + u[i+1u+W*ku]); let ucd = 0.5*(u[i+W*kd] + u[i+1u+W*kd]);
  let wcr = 0.5*(w[iu+N*k] + w[iu+N*(k+1u)]); let wcl = 0.5*(w[id+N*k] + w[id+N*(k+1u)]);
  let dudz = (ucu - ucd)/(f32(ku - kd)*dx + 1e-9); let dwdx = (wcr - wcl)/(f32(iu - id)*dx + 1e-9);
  return vec2f(2.0*dudx*dudx + 2.0*dwdz*dwdz + (dudz + dwdx)*(dudz + dwdx), (dudz - dwdx)*(dudz - dwdx)); }
`;
  const POROUS_ALPHA = 1000, POROUS_BETA = 1.1;     // van Gent (1995) coefficients
  const GRAIN_D = [0.0002, 0.001, 0.01];            // m: fine sand, coarse sand, gravel (as the interface's GRAIN)
  const SED = { s: 2.65, porosity: 0.4, repose: 32, slope: 1.5 };   // quartz; angle of repose in degrees
  // critical Shields stress (Soulsby & Whitehouse 1997) and fall velocity (Ferguson & Church 2004)
  function grainProps(d) {
    const R = SED.s - 1, Ds = d * Math.cbrt(R * G / (NU_WATER * NU_WATER));
    const thc = 0.30 / (1 + 1.2 * Ds) + 0.055 * (1 - Math.exp(-0.020 * Ds));
    const ws = R * G * d * d / (18 * NU_WATER + Math.sqrt(0.75 * 1.0 * R * G * d * d * d));
    return { thc, ws };
  }

  // ───────────────────────── WGSL ─────────────────────────
  const HEAD = `
struct P { nx:u32, nz:u32, cnx:u32, cnz:u32, dx:f32, dt:f32, g:f32, mode:f32,
           uin:f32, hin:f32, uout:f32, hout:f32, S:f32, om:f32, sx0:f32, srate:f32,
           zin:f32, zout:f32, q:f32, nu:f32, cs:f32, amp:f32, absorb:f32, pad3:f32 };
@group(0) @binding(0) var<uniform> prm: P;
`;
  // Cut cells (audit I2). A drawn slope crosses the cells at any height; with whole cells it becomes
  // stair steps, and each step sheds an eddy that costs the flow energy a smooth slope would not.
  // Instead each cell knows how much of it is solid (sf, from the drawing's coverage raster.frac),
  // and the solid's edge in the cell is rebuilt as a straight line (Youngs normal from the 3 x 3
  // neighbours, placed so the area matches: the same reconstruction the water surface uses). From it:
  //   th      open fraction of the cell's volume (f is the water's share of the open volume);
  //   AU, AW  open fraction of each face (the pressure operator, the divergence and the water
  //           fluxes take the open part of a face; the velocity on a face is the velocity in its
  //           open part, so the volume flux is aperture x velocity);
  //   zU      where the opening of a side face starts (a bed covers the lower part of a face,
  //           a ceiling the upper part), so water below a bed's lip does not pass;
  //   lam     the water level in the cell as a fraction of its height (the level a flat surface
  //           holding the cell's water would have). In a whole cell lam = f.
  // A cell is water when its centre is under its water level (lam > 0.5): the same rule as f > 0.5
  // in whole cells, and it is what keeps still water still on a slope, because neighbours at the
  // same level then hold the same hydrostatic pressure whatever their shape.
  // Small cells: a cell less than CUT.close open is closed (solid), a face less than CUT.amin open
  // is closed; water fluxes never take more than the donor holds or a nearly dry sliver has room
  // for, and momentum in a sliver falls back to the semi-Lagrangian scheme. So a sliver cannot blow up.
  // Whole cells (a raster without frac, or M.cutCells = false) give th = AU = AW = 1 and lam = f,
  // and every kernel then computes exactly what it did before.
  const CUT = { close: 0.05, amin: 0.02, dry: 1e-3 };
  const PLICG = `
fn unitArea(c1i:f32, c2i:f32, bi:f32) -> f32 {
  var c1 = c1i; var c2 = c2i; var b = bi;
  if (c1 < 0.0) { b -= c1; c1 = -c1; }
  if (c2 < 0.0) { b -= c2; c2 = -c2; }
  let s = c1 + c2;
  if (s < 1e-12) { return select(0.0, 1.0, b >= 0.0); }
  c1 /= s; c2 /= s; b /= s;
  if (b <= 0.0) { return 0.0; } if (b >= 1.0) { return 1.0; }
  let m1 = min(c1, c2); let m2 = max(c1, c2);
  if (m1 < 1e-7) { return b; }
  if (b < m1) { return b*b/(2.0*m1*m2); }
  if (b <= m2) { return (b - m1*0.5)/m2; }
  let r = 1.0 - b; return 1.0 - r*r/(2.0*m1*m2);
}
fn alphaFor(n1:f32, n2:f32, f:f32) -> f32 {
  let c1 = abs(n1); let c2 = abs(n2); let s = c1 + c2;
  let m1 = min(c1, c2)/s; let m2 = max(c1, c2)/s;
  var b: f32;
  if (m1 < 1e-7) { b = f; } else {
    let V1 = m1/(2.0*m2);
    if (f <= V1) { b = sqrt(2.0*m1*m2*f); } else if (f <= 1.0 - V1) { b = f*m2 + m1*0.5; } else { b = 1.0 - sqrt(2.0*m1*m2*(1.0 - f)); }
  }
  return b*s + min(n1, 0.0) + min(n2, 0.0);
}
`;
  const PLIC = PLICG + `
fn fAt(i:i32, k:i32) -> f32 {
  let ii = u32(clamp(i, 0, i32(prm.nx) - 1)); let kk = u32(clamp(k, 0, i32(prm.nz) - 1));
  return f[ii + prm.nx*kk];
}
fn flux1(di:i32, dk:i32, vel:f32, s:f32, dir:u32) -> f32 {
  let fd = f[u32(di) + prm.nx*u32(dk)];
  if (fd <= 1e-6) { return 0.0; }
  if (fd >= 1.0 - 1e-6) { return s; }
  let gx = (fAt(di+1,dk+1) + 2.0*fAt(di+1,dk) + fAt(di+1,dk-1)) - (fAt(di-1,dk+1) + 2.0*fAt(di-1,dk) + fAt(di-1,dk-1));
  let gz = (fAt(di+1,dk+1) + 2.0*fAt(di,dk+1) + fAt(di-1,dk+1)) - (fAt(di+1,dk-1) + 2.0*fAt(di,dk-1) + fAt(di-1,dk-1));
  let n1 = -gx; let n2 = -gz;
  if (abs(n1) + abs(n2) < 1e-9) { return fd*s; }
  let al = alphaFor(n1, n2, fd);
  if (dir == 0u) {
    if (vel > 0.0) { return s*unitArea(n1*s, n2, al - n1*(1.0 - s)); }
    return s*unitArea(n1*s, n2, al);
  }
  if (vel > 0.0) { return s*unitArea(n1, n2*s, al - n2*(1.0 - s)); }
  return s*unitArea(n1, n2*s, al);
}
`;
  const SAMPLE = `
fn sU(x:f32, z:f32) -> f32 {
  let fx = clamp(x/prm.dx, 0.0, f32(prm.nx)); let fz = clamp(z/prm.dx - 0.5, 0.0, f32(prm.nz) - 1.0);
  let i = min(u32(fx), prm.nx - 1u); let k = min(u32(fz), max(prm.nz, 2u) - 2u);
  let a = fx - f32(i); let b = fz - f32(k); let W = prm.nx + 1u; let k1 = min(k + 1u, prm.nz - 1u);
  return (1.0-b)*((1.0-a)*u[i+W*k] + a*u[i+1u+W*k]) + b*((1.0-a)*u[i+W*k1] + a*u[i+1u+W*k1]);
}
fn sW(x:f32, z:f32) -> f32 {
  let fx = clamp(x/prm.dx - 0.5, 0.0, f32(prm.nx) - 1.0); let fz = clamp(z/prm.dx, 0.0, f32(prm.nz));
  let i = min(u32(fx), prm.nx - 2u); let k = min(u32(fz), prm.nz - 1u);
  let a = fx - f32(i); let b = fz - f32(k); let i1 = min(i + 1u, prm.nx - 1u); let N = prm.nx;
  return (1.0-b)*((1.0-a)*w[i+N*k] + a*w[i1+N*k]) + b*((1.0-a)*w[i+N*(k+1u)] + a*w[i1+N*(k+1u)]);
}
`;
  const SAMPLE2U = `
fn sU2(x:f32, z:f32) -> f32 {
  let fx = clamp(x/prm.dx, 0.0, f32(prm.nx)); let fz = clamp(z/prm.dx - 0.5, 0.0, f32(prm.nz) - 1.0);
  let i = min(u32(fx), prm.nx - 1u); let k = min(u32(fz), max(prm.nz, 2u) - 2u);
  let a = fx - f32(i); let b = fz - f32(k); let W = prm.nx + 1u; let k1 = min(k + 1u, prm.nz - 1u);
  return (1.0-b)*((1.0-a)*u2[i+W*k] + a*u2[i+1u+W*k]) + b*((1.0-a)*u2[i+W*k1] + a*u2[i+1u+W*k1]);
}
`;
  const SAMPLE2W = `
fn sW2(x:f32, z:f32) -> f32 {
  let fx = clamp(x/prm.dx - 0.5, 0.0, f32(prm.nx) - 1.0); let fz = clamp(z/prm.dx, 0.0, f32(prm.nz));
  let i = min(u32(fx), prm.nx - 2u); let k = min(u32(fz), prm.nz - 1u);
  let a = fx - f32(i); let b = fz - f32(k); let i1 = min(i + 1u, prm.nx - 1u); let N = prm.nx;
  return (1.0-b)*((1.0-a)*w2[i+N*k] + a*w2[i1+N*k]) + b*((1.0-a)*w2[i+N*(k+1u)] + a*w2[i1+N*(k+1u)]);
}
`;
  const NB = `
fn nbr(c:u32, i:u32, k:u32, x: ptr<function, f32>) -> f32 {
  var d = 0.0; var s = 0.0; let N = prm.nx;
  if (i > 0u)        { let t = typ[c-1u]; if (t != 0u) { d += 1.0; if (t == 1u) { s += X[c-1u]; } } }
  if (i < prm.nx-1u) { let t = typ[c+1u]; if (t != 0u) { d += 1.0; if (t == 1u) { s += X[c+1u]; } } }
  if (k > 0u)        { let t = typ[c-N];  if (t != 0u) { d += 1.0; if (t == 1u) { s += X[c-N]; } } }
  if (k < prm.nz-1u) { let t = typ[c+N];  if (t != 0u) { d += 1.0; if (t == 1u) { s += X[c+N]; } } }
  *x = s; return d;
}
`;
  // Level 0 of the pressure operator places the free surface where it is (ghost fluid): an air
  // neighbour adds 1/theta to the diagonal, theta = fraction of a cell from this centre to the
  // surface (from the volume fractions; clamped at 0.1). Coarse levels keep theta = 1.
  // The level-0 pressure operator carries two corrections:
  //  - ghost fluid: an air neighbour adds 1/theta, theta = fraction of a cell from this centre to
  //    the surface (from the volume fractions, clamped at 0.1), so the surface sits where it is;
  //  - drag inside the solve: each face has beta = 1/(1 + dt K) (K = drag + wall friction), and the
  //    projection is u = beta (u* - dt grad p), so steady flow feels the full drag at any dt.
  // Coarse multigrid levels keep theta = beta = 1 (they only precondition).
  const NBG = `
fn theta(c:u32, n:u32) -> f32 { return clamp(F[c] + F[n] - 0.5, 0.1, 1.0); }
fn nbr(c:u32, i:u32, k:u32, x: ptr<function, f32>) -> f32 {
  var d = 0.0; var s = 0.0; let N = prm.nx; let W = prm.nx + 1u;
  if (i > 0u)        { let t = typ[c-1u]; let b = BU[i+W*k];      if (t == 1u) { d += b; s += b*X[c-1u]; } else if (t == 2u) { d += b/theta(c, c-1u); } }
  if (i < prm.nx-1u) { let t = typ[c+1u]; let b = BU[i+1u+W*k];   if (t == 1u) { d += b; s += b*X[c+1u]; } else if (t == 2u) { d += b/theta(c, c+1u); } }
  if (k > 0u)        { let t = typ[c-N];  let b = BW[i+N*k];      if (t == 1u) { d += b; s += b*X[c-N]; }  else if (t == 2u) { d += b/theta(c, c-N); } }
  if (k < prm.nz-1u) { let t = typ[c+N];  let b = BW[i+N*(k+1u)]; if (t == 1u) { d += b; s += b*X[c+N]; }  else if (t == 2u) { d += b/theta(c, c+N); } }
  *x = s; return d;
}
`;
  const AIR = `fn isAir(i:i32, k:i32) -> bool { if (i < 0 || k < 0 || i >= i32(prm.nx) || k >= i32(prm.nz)) { return false; } return typ[u32(i) + prm.nx*u32(k)] == 2u; }\n`;
  // cut cells in the momentum kernels: the open volume of a velocity cell (half of each of its two cells; a
  // sliver's small volume raises its Courant number, which sends it to the semi-Lagrangian path), and
  // whether any cell around the velocity cell is cut
  const CUTVU = `fn cutV(i:u32, k:u32) -> f32 { return max(0.5*(th[i-1u+prm.nx*k] + th[i+prm.nx*k]), 0.02); }
`;
  const CUTVW = `fn cutV(i:u32, k:u32) -> f32 { return max(0.5*(th[i+prm.nx*(k-1u)] + th[i+prm.nx*k]), 0.02); }
`;
  const ISCUT = `fn isCut(i:i32, k:i32) -> bool { if (i < 0 || k < 0 || i >= i32(prm.nx) || k >= i32(prm.nz)) { return false; } let t = th[u32(i) + prm.nx*u32(k)]; return t > 0.0 && t < 1.0; }
`;
  const CUTHU = CUTVU + ISCUT + `fn cutNear(i:u32, k:u32) -> bool { for (var dk = -1; dk <= 1; dk++) { for (var di = -2; di <= 1; di++) { if (isCut(i32(i) + di, i32(k) + dk)) { return true; } } } return false; }
`;
  const CUTHW = CUTVW + ISCUT + `fn cutNear(i:u32, k:u32) -> bool { for (var dk = -2; dk <= 1; dk++) { for (var di = -1; di <= 1; di++) { if (isCut(i32(i) + di, i32(k) + dk)) { return true; } } } return false; }
`;
  const MM = `fn mm(a:f32, b:f32) -> f32 { if (a*b <= 0.0) { return 0.0; } return select(b, a, abs(a) < abs(b)); }
`;
  function K(binds, body, extra = '', wg = 64) {
    let decl = '';
    binds.forEach(([n, t], j) => {
      if (t === 'U') decl += `@group(0) @binding(${j + 1}) var<uniform> ${n}: array<vec4f, 4>;\nfn spv(i: u32) -> f32 { return ${n}[i / 4u][i % 4u]; }\n`;
      else decl += `@group(0) @binding(${j + 1}) var<storage, read_write> ${n}: array<${t === 'u' ? 'u32' : 'f32'}>;\n`;
    });
    return HEAD + decl + extra + `\n@compute @workgroup_size(${wg}) fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {\n let c = gid.x; _ = prm.nx;\n${body}\n}`;
  }
  const SRC = {
    // ── cut cells: geometry from the solid fraction sf (see CUT above) ──
    // per cell: the solid's edge as a line (normal m, offset al: solid where m.x < al, in cell units),
    // the open volume th, the length of wall in the cell, and for each face the solid's length on it
    // as this cell sees it (fa: left, right, bottom, top; + when the solid sits at the low end of the
    // face, - at the high end). geo: m1, m2, al, wall length.
    geoC: K([['sf', 'f'], ['geo', 'f'], ['th', 'f'], ['fa', 'f'], ['solid', 'u']], `if (c >= prm.nx*prm.nz) {return;}
      let i = i32(c % prm.nx); let k = i32(c / prm.nx); let s = sf[c];
      if (s >= 1.0 - CLOSE) {      // closed: solid, or so nearly that the sliver left is not worth a cell
        th[c] = 0.0; solid[c] = 1u; geo[4u*c] = 0.0; geo[4u*c+1u] = 1.0; geo[4u*c+2u] = 2.0; geo[4u*c+3u] = 0.0;
        fa[4u*c] = 1.0; fa[4u*c+1u] = 1.0; fa[4u*c+2u] = 1.0; fa[4u*c+3u] = 1.0; return; }
      solid[c] = 0u;
      if (s <= 1e-4) {
        th[c] = 1.0; geo[4u*c] = 0.0; geo[4u*c+1u] = 1.0; geo[4u*c+2u] = 0.0; geo[4u*c+3u] = 0.0;
        fa[4u*c] = 0.0; fa[4u*c+1u] = 0.0; fa[4u*c+2u] = 0.0; fa[4u*c+3u] = 0.0; return; }
      let gx = (sAt(i+1,k+1) + 2.0*sAt(i+1,k) + sAt(i+1,k-1)) - (sAt(i-1,k+1) + 2.0*sAt(i-1,k) + sAt(i-1,k-1));
      let gz = (sAt(i+1,k+1) + 2.0*sAt(i,k+1) + sAt(i-1,k+1)) - (sAt(i+1,k-1) + 2.0*sAt(i,k-1) + sAt(i-1,k-1));
      var m1 = -gx; var m2 = -gz; let nn = abs(m1) + abs(m2);
      if (nn < 1e-5) { m1 = 0.0; m2 = 1.0; } else { m1 /= nn; m2 /= nn; }      // no clear edge: lying on the floor of the cell
      let al = alphaFor(m1, m2, s);
      let sL = seg(m2, al); let sR = seg(m2, al - m1); let sB = seg(m1, al); let sT = seg(m1, al - m2);
      // the wall in the cell: between the two points where the line leaves it
      var p0 = vec2f(0.0); var p1 = vec2f(0.0); var np = 0u;
      if (abs(sL) > 1e-4 && abs(sL) < 0.9999) { p0 = vec2f(0.0, cut(sL)); np = 1u; }
      if (abs(sR) > 1e-4 && abs(sR) < 0.9999) { let q = vec2f(1.0, cut(sR)); if (np == 0u) { p0 = q; } else { p1 = q; } np++; }
      if (abs(sB) > 1e-4 && abs(sB) < 0.9999 && np < 2u) { let q = vec2f(cut(sB), 0.0); if (np == 0u) { p0 = q; } else { p1 = q; } np++; }
      if (abs(sT) > 1e-4 && abs(sT) < 0.9999 && np < 2u) { let q = vec2f(cut(sT), 1.0); if (np == 0u) { p0 = q; } else { p1 = q; } np++; }
      th[c] = 1.0 - s; geo[4u*c] = m1; geo[4u*c+1u] = m2; geo[4u*c+2u] = al; geo[4u*c+3u] = select(1.0, distance(p0, p1), np == 2u);
      fa[4u*c] = sL; fa[4u*c+1u] = sR; fa[4u*c+2u] = sB; fa[4u*c+3u] = sT;`, 'override CLOSE: f32 = 0.05;\n' + PLICG + `
fn sAt(i:i32, k:i32) -> f32 { let ii = u32(clamp(i, 0, i32(prm.nx) - 1)); let kk = u32(clamp(k, 0, i32(prm.nz) - 1)); return sf[ii + prm.nx*kk]; }
// along a face (t from 0 to 1) the solid is where cf*t < b: its length, signed + at the low end, - at the high end
fn seg(cf:f32, b:f32) -> f32 {
  if (abs(cf) < 1e-6) { return select(0.0, 1.0, b > 0.0); }
  let t = clamp(b/cf, 0.0, 1.0);
  if (cf > 0.0) { return t; }
  return t - 1.0;
}
// where the solid's edge crosses a face, from the signed length
fn cut(s:f32) -> f32 { return select(1.0 + s, s, s > 0.0); }
`),
    // per face: the open fraction. Two cut cells each have their own line, so they average; a cut cell
    // next to a whole open cell decides alone; any closed cell closes the face
    geoU: K([['fa', 'f'], ['th', 'f'], ['AU', 'f'], ['zU', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W; let N = prm.nx;
      var a = 1.0; var z = 0.0;
      if (i == 0u) { let r = i + N*k; let s = fa[4u*r]; a = select(1.0 - abs(s), 0.0, th[r] <= 0.0); z = max(s, 0.0); }
      else if (i == N) { let l = i - 1u + N*k; let s = fa[4u*l+1u]; a = select(1.0 - abs(s), 0.0, th[l] <= 0.0); z = max(s, 0.0); }
      else {
        let l = i - 1u + N*k; let r = i + N*k; let tl = th[l]; let tr = th[r]; let sl = fa[4u*l+1u]; let sr = fa[4u*r];
        if (tl <= 0.0 || tr <= 0.0) { a = 0.0; }
        else if (tl >= 1.0 && tr >= 1.0) { a = 1.0; }
        else if (tr >= 1.0) { a = 1.0 - abs(sl); z = max(sl, 0.0); }
        else if (tl >= 1.0) { a = 1.0 - abs(sr); z = max(sr, 0.0); }
        else { a = 1.0 - 0.5*(abs(sl) + abs(sr)); z = 0.5*(max(sl, 0.0) + max(sr, 0.0)); }
      }
      if (a < AMIN) { a = 0.0; z = 0.0; }
      AU[c] = a; zU[c] = z;`, 'override AMIN: f32 = 0.02;\n'),
    geoW: K([['fa', 'f'], ['th', 'f'], ['AW', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      var a = 1.0;
      if (k == 0u) { let t = i; a = select(1.0 - abs(fa[4u*t+2u]), 0.0, th[t] <= 0.0); }
      else if (k == prm.nz) { let b = i + N*(k-1u); a = select(1.0 - abs(fa[4u*b+3u]), 0.0, th[b] <= 0.0); }
      else {
        let b = i + N*(k-1u); let t = i + N*k; let tb = th[b]; let tt = th[t]; let sb = abs(fa[4u*b+3u]); let st = abs(fa[4u*t+2u]);
        if (tb <= 0.0 || tt <= 0.0) { a = 0.0; }
        else if (tb >= 1.0 && tt >= 1.0) { a = 1.0; }
        else if (tt >= 1.0) { a = 1.0 - sb; }
        else if (tb >= 1.0) { a = 1.0 - st; }
        else { a = 1.0 - 0.5*(sb + st); }
      }
      if (a < AMIN) { a = 0.0; }
      AW[c] = a;`, 'override AMIN: f32 = 0.02;\n'),
    // the water level in each cell, as a fraction of its height: the level y at which the open part
    // below y holds the cell's water (bisection; the open part below y is y less the solid's share of
    // that lower box). A whole cell has lam = f. A dry cut cell has lam = 0, so it is air.
    level: K([['f', 'f'], ['th', 'f'], ['geo', 'f'], ['lam', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let t = th[c]; let ff = f[c];
      if (t >= 1.0 || t <= 0.0) { lam[c] = ff; return; }
      if (ff < DRY) { lam[c] = 0.0; return; } if (ff >= 1.0 - 1e-6) { lam[c] = 1.0; return; }
      let m1 = geo[4u*c]; let m2 = geo[4u*c+1u]; let al = geo[4u*c+2u]; let tg = ff*t;
      var lo = 0.0; var hi = 1.0;
      for (var j = 0; j < 16; j++) { let y = 0.5*(lo + hi); if (y*(1.0 - unitArea(m1, m2*y, al)) <= tg) { lo = y; } else { hi = y; } }
      lam[c] = 0.5*(lo + hi);`, 'override DRY: f32 = 0.001;\n' + PLICG),
    // still water in the cut cells at a restart: the open part below the still level (tb[1])
    fillCut: K([['f', 'f'], ['th', 'f'], ['geo', 'f'], ['tb', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let t = th[c]; if (t >= 1.0 || t <= 0.0) { return; }
      let y = clamp(tb[1]/prm.dx - f32(c / prm.nx), 0.0, 1.0);
      var v = y*(1.0 - unitArea(geo[4u*c], geo[4u*c+1u]*y, geo[4u*c+2u]))/t;
      if (v < 1e-6) { v = 0.0; } if (v > 1.0 - 1e-6) { v = 1.0; } f[c] = v;`, PLICG),
    // the face coefficient of the pressure operator and the divergence: aperture x beta. A face
    // between water and air whose opening starts above the water's level is closed for this step
    // (water standing below a bed's lip does not push through it)
    apU: K([['typ', 'u'], ['lam', 'f'], ['AU', 'f'], ['zU', 'f'], ['BU', 'f'], ['CU', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      var a = AU[c];
      if (i > 0u && i < prm.nx && a > 0.0) {
        let cl = i-1u+prm.nx*k; let cr = i+prm.nx*k; let l = typ[cl]; let r = typ[cr];
        if (l == 1u && r == 2u && lam[cl] <= zU[c] + 1e-4) { a = 0.0; }
        if (r == 1u && l == 2u && lam[cr] <= zU[c] + 1e-4) { a = 0.0; }
      }
      CU[c] = a*BU[c];`),
    apW: K([['AW', 'f'], ['BW', 'f'], ['CW', 'f']], `if (c >= prm.nx*(prm.nz+1u)) {return;} CW[c] = AW[c]*BW[c];`),
    classify: K([['lam', 'f'], ['solid', 'u'], ['typ', 'u']], `if (c >= prm.nx*prm.nz) {return;}
      if (solid[c] != 0u) { typ[c] = 0u; } else if (lam[c] > 0.5) { typ[c] = 1u; } else { typ[c] = 2u; }`),
    // Voids become bubbles (audit stage 8; run every BUB_EVERY steps, as the sweeps are serial loops). Air that cannot reach the top of the flume through other air
    // is a pocket closed inside the water. Left alone it sits at p = 0 and the water falls into it like
    // a collapsing cavity (the 15-30 m/s jets of a dam break, research/fix-stage7). Here it rises out as
    // a bubble would: in each column the lowest closed air cell fills with water at BUB_RISE / dx per
    // second, and the same volume comes off the top of that column's water, so the volume is kept and
    // a pocket H tall is gone in about H / BUB_RISE. Air open to the sky (a breaker's tube) is left.
    // Reach is found by sweeps: down and up each column, left and right along each row, repeated; the
    // flag only goes 0 -> 1, so threads may read their neighbours' flags while they change.
    skyInit: K([['typ', 'u'], ['sky', 'u']], `if (c >= prm.nx*prm.nz) {return;}
      sky[c] = select(0u, 1u, typ[c] == 2u && c / prm.nx == prm.nz - 1u);`),
    skyCol: K([['typ', 'u'], ['sky', 'u']], `let i = c; if (i >= prm.nx) {return;} let N = prm.nx;
      for (var k = i32(prm.nz) - 2; k >= 0; k--) { let a = i + N*u32(k); if (sky[a] == 0u && typ[a] == 2u && sky[a + N] == 1u) { sky[a] = 1u; } }
      for (var k = 1u; k < prm.nz; k++) { let a = i + N*k; if (sky[a] == 0u && typ[a] == 2u && sky[a - N] == 1u) { sky[a] = 1u; } }`),
    skyRow: K([['typ', 'u'], ['sky', 'u']], `let k = c; if (k >= prm.nz) {return;} let r = prm.nx*k;
      for (var i = 1u; i < prm.nx; i++) { let a = r + i; if (sky[a] == 0u && typ[a] == 2u && sky[a - 1u] == 1u) { sky[a] = 1u; } }
      for (var i = i32(prm.nx) - 2; i >= 0; i--) { let a = r + u32(i); if (sky[a] == 0u && typ[a] == 2u && sky[a + 1u] == 1u) { sky[a] = 1u; } }`),
    bubRise: K([['typ', 'u'], ['sky', 'u'], ['f', 'f'], ['th', 'f'], ['solid', 'u'], ['eta', 'f']], `let i = c; if (i >= prm.nx) {return;} let N = prm.nx;
      var kf = -1; for (var k = 0u; k < prm.nz; k++) { let a = i + N*k; if (typ[a] == 2u && sky[a] == 0u && th[a] > 0.0) { kf = i32(k); break; } }
      if (kf < 0) { return; }
      let cf = i + N*u32(kf); let tf = th[cf];
      var add = min((1.0 - f[cf])*tf, BE*prm.dt*BUB_RISE/prm.dx*tf); if (add <= 0.0) { return; }
      // take the same volume off the top of the column's connected water (not spray above it), from the
      // top down, above the filled cell
      let e = eta[i]; if (e <= 0.0) { return; }
      var rem = add; var k = min(i32(floor(e/prm.dx)), i32(prm.nz) - 1);
      while (k > kf && rem > 0.0) { let a = i + N*u32(k);
        if (solid[a] == 0u && !(typ[a] == 2u && sky[a] == 0u)) { let t = th[a]; let take = min(f[a]*t, rem); if (take > 0.0) { f[a] -= take/t; rem -= take; } }
        k--; }
      f[cf] += (add - rem)/tf;`, 'const BUB_RISE: f32 = 0.25;\noverride BE: f32 = 8.0;   // steps between bubble passes\n'),
    clearSolid: K([['f', 'f'], ['solid', 'u']], `if (c >= prm.nx*prm.nz) {return;} if (solid[c] != 0u) { f[c] = 0.0; }`),
    validU: K([['typ', 'u'], ['uv', 'u']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      var l = 0u; var r = 0u; if (i > 0u) { l = typ[i-1u+prm.nx*k]; } if (i < prm.nx) { r = typ[i+prm.nx*k]; }
      uv[c] = select(0u, 1u, l == 1u || r == 1u);`),
    validW: K([['typ', 'u'], ['wv', 'u']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      var b = 0u; var t = 0u; if (k > 0u) { b = typ[i+N*(k-1u)]; } if (k < prm.nz) { t = typ[i+N*k]; }
      wv[c] = select(0u, 1u, b == 1u || t == 1u);`),
    extrapU: K([['a', 'f'], ['av', 'u'], ['o', 'f'], ['ov', 'u'], ['f', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      var wetAdj = false; if (i > 0u && f[i-1u+prm.nx*k] > 1e-4) { wetAdj = true; } if (i < prm.nx && f[i+prm.nx*k] > 1e-4) { wetAdj = true; }
      if (av[c] >= 1u) { o[c] = a[c]; ov[c] = av[c]; return; }
      var s = 0.0; var n = 0.0;
      if (i > 0u && av[c-1u] >= 1u) { s += a[c-1u]; n += 1.0; }
      if (i < prm.nx && av[c+1u] >= 1u) { s += a[c+1u]; n += 1.0; }
      if (k > 0u && av[c-W] >= 1u) { s += a[c-W]; n += 1.0; }
      if (k < prm.nz-1u && av[c+W] >= 1u) { s += a[c+W]; n += 1.0; }
      // above the surface (first layer only: faces extrapolated in an earlier pass are marked 2), continue the
      // profile from the two water faces below, its step capped at half the face below (wave orbital velocity grows to
      // the surface, so a plain average under-carries a crest: audit C2); else the average
      if (EXLINU > 0.5 && k >= 2u && av[c-W] == 1u && av[c-2u*W] == 1u) { let a1 = a[c-W]; let st = clamp(a1 - a[c-2u*W], -0.5*abs(a1), 0.5*abs(a1)); o[c] = a1 + st; ov[c] = 2u; return; }
      if (n > 0.0) { o[c] = s/n; ov[c] = 2u; } else { o[c] = select(0.0, a[c], wetAdj); ov[c] = 0u; }`, 'override EXLINU: f32 = 1.0;\n'),
    extrapW: K([['a', 'f'], ['av', 'u'], ['o', 'f'], ['ov', 'u'], ['f', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      var wetAdj = false; if (k > 0u && f[i+N*(k-1u)] > 1e-4) { wetAdj = true; } if (k < prm.nz && f[i+N*k] > 1e-4) { wetAdj = true; }
      if (av[c] >= 1u) { o[c] = a[c]; ov[c] = av[c]; return; }
      var s = 0.0; var n = 0.0;
      if (i > 0u && av[c-1u] >= 1u) { s += a[c-1u]; n += 1.0; }
      if (i < N-1u && av[c+1u] >= 1u) { s += a[c+1u]; n += 1.0; }
      if (k > 0u && av[c-N] >= 1u) { s += a[c-N]; n += 1.0; }
      if (k < prm.nz && av[c+N] >= 1u) { s += a[c+N]; n += 1.0; }
      if (EXLINW > 0.5 && k >= 2u && av[c-N] == 1u && av[c-2u*N] == 1u) { let a1 = a[c-N]; let st = clamp(a1 - a[c-2u*N], -0.5*abs(a1), 0.5*abs(a1)); o[c] = a1 + st; ov[c] = 2u; return; }
      if (n > 0.0) { o[c] = s/n; ov[c] = 2u; } else { o[c] = select(0.0, a[c], wetAdj); ov[c] = 0u; }`, 'override EXLINW: f32 = 1.0;\n'),
    advectU: K([['u', 'f'], ['w', 'f'], ['o', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      if (i == 0u || i == prm.nx) { o[c] = u[c]; return; }
      let x = f32(i)*prm.dx; let z = (f32(k)+0.5)*prm.dx; let dt = prm.dt;
      let uu = u[c]; let ww = 0.25*(w[i-1u+N*k] + w[i+N*k] + w[i-1u+N*(k+1u)] + w[i+N*(k+1u)]);
      let xm = x - 0.5*dt*uu; let zm = z - 0.5*dt*ww;
      o[c] = sU(x - dt*sU(xm, zm), z - dt*sW(xm, zm));`, SAMPLE),
    advectW: K([['u', 'f'], ['w', 'f'], ['o', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      if (k == 0u || k == prm.nz) { o[c] = 0.0; return; }
      let x = (f32(i)+0.5)*prm.dx; let z = f32(k)*prm.dx; let dt = prm.dt;
      let ww = w[c]; let uu = 0.25*(u[i+W*(k-1u)] + u[i+1u+W*(k-1u)] + u[i+W*k] + u[i+1u+W*k]);
      let xm = x - 0.5*dt*uu; let zm = z - 0.5*dt*ww;
      o[c] = sW(x - dt*sU(xm, zm), z - dt*sW(xm, zm));`, SAMPLE),
    // Conservative momentum advection (finite volume on the staggered grid): fluxes through each
    // velocity cell's faces, second-order upwind with a minmod limiter, forward Euler (TVD at
    // CFL <= 0.5). It conserves momentum, which is what sets the depths across a hydraulic jump.
    // Cut cells: the fluxes through the faces of a velocity cell are aperture x velocity (what really
    // passes), and the change is divided by the velocity cell's open volume. Where a cut cell is near, a
    // closed face upstream of a flux says nothing about the water that arrives (it comes through the open
    // part next to it), so the flux brings the cell's own value: taking the closed face's zero is what made
    // every stair step of a slope shed an eddy. Whole cells keep the zero: there the wall is real.
    advFU: K([['u', 'f'], ['w', 'f'], ['o', 'f'], ['typ', 'u'], ['AU', 'f'], ['AW', 'f'], ['th', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      if (i == 0u || i == prm.nx) { o[c] = u[c]; return; }
      // fall back to semi-Lagrangian next to the free surface (any air cell in the stencil) and
      // wherever the local Courant number is above 0.45 (the flux form is only stable below 0.5)
      var nearAir = false;
      for (var dk = -1; dk <= 1; dk++) { for (var di = -2; di <= 1; di++) { if (isAir(i32(i) + di, i32(k) + dk)) { nearAir = true; } } }
      let cmax = max(max(abs(u[c-1u]), abs(u[c])), max(abs(u[c+1u]), max(abs(w[i-1u+N*k]), abs(w[i+N*(k+1u)])))) * prm.dt / prm.dx / cutV(i, k);
      if ((nearAir && FLUXSURF < 0.5) || cmax > 0.45) {
        let x = f32(i)*prm.dx; let z = (f32(k)+0.5)*prm.dx; let dt = prm.dt;
        let ww = 0.25*(w[i-1u+N*k] + w[i+N*k] + w[i-1u+N*(k+1u)] + w[i+N*(k+1u)]);
        let xm = x - 0.5*dt*u[c]; let zm = z - 0.5*dt*ww;
        o[c] = sU(x - dt*sU(xm, zm), z - dt*sW(xm, zm)); return;
      }
      let uc = u[c]; let near = cutNear(i, k);
      // east and west faces of the u-cell are cell centres i and i-1
      let ue = 0.5*(AU[c]*uc + AU[c+1u]*u[c+1u]); let uw = 0.5*(AU[c-1u]*u[c-1u] + AU[c]*uc);
      var qe: f32; if (ue > 0.0) { var d2 = 0.0; d2 = u[c+1u] - uc; qe = uc + 0.5*mm(uc - u[c-1u], d2); }
                   else { var d3 = 0.0; if (i + 2u <= prm.nx) { d3 = u[c+2u] - u[c+1u]; } qe = u[c+1u] - 0.5*mm(u[c+1u] - uc, d3); if (near && AU[c+1u] <= 0.0) { qe = uc; } }
      var qw: f32; if (uw > 0.0) { var d1 = 0.0; if (i >= 2u) { d1 = u[c-1u] - u[c-2u]; } qw = u[c-1u] + 0.5*mm(d1, uc - u[c-1u]); if (near && AU[c-1u] <= 0.0) { qw = uc; } }
                   else { qw = uc - 0.5*mm(uc - u[c-1u], u[c+1u] - uc); }
      // north and south faces are corners: w averaged over the two cells either side
      var fluxN = 0.0; var fluxS = 0.0; var dv = ue - uw;
      if (k + 1u < prm.nz) {
        let vn = 0.5*(AW[i-1u+N*(k+1u)]*w[i-1u+N*(k+1u)] + AW[i+N*(k+1u)]*w[i+N*(k+1u)]); dv += vn;
        var q: f32; if (vn > 0.0) { var dm = 0.0; if (k > 0u) { dm = uc - u[c-W]; } q = uc + 0.5*mm(dm, u[c+W] - uc); }
                    else { var dp = 0.0; if (k + 2u < prm.nz) { dp = u[c+2u*W] - u[c+W]; } q = u[c+W] - 0.5*mm(u[c+W] - uc, dp); if (near && AU[c+W] <= 0.0) { q = uc; } }
        fluxN = vn*q; }
      if (k > 0u) {
        let vs = 0.5*(AW[i-1u+N*k]*w[i-1u+N*k] + AW[i+N*k]*w[i+N*k]); dv -= vs;
        var q: f32; if (vs > 0.0) { var dm = 0.0; if (k >= 2u) { dm = u[c-W] - u[c-2u*W]; } q = u[c-W] + 0.5*mm(dm, uc - u[c-W]); if (near && AU[c-W] <= 0.0) { q = uc; } }
                    else { var dp = 0.0; if (k + 1u < prm.nz) { dp = u[c+W] - uc; } q = uc - 0.5*mm(uc - u[c-W], dp); }
        fluxS = vs*q; }
      // flux form all the way to the surface (FLUXSURF), less u div(u) (DIVC): at the surface the
      // face fluxes do not cancel as they would in a divergence-free interior
      o[c] = uc - prm.dt/prm.dx*(ue*qe - uw*qw + fluxN - fluxS - DIVC*uc*dv)/cutV(i, k);`, 'override FLUXSURF: f32 = 1.0;\noverride DIVC: f32 = 1.0;\n' + MM + SAMPLE + AIR + CUTHU),
    advFW: K([['u', 'f'], ['w', 'f'], ['o', 'f'], ['typ', 'u'], ['AU', 'f'], ['AW', 'f'], ['th', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      if (k == 0u || k == prm.nz) { o[c] = 0.0; return; }
      var nearAir = false;
      for (var dk = -2; dk <= 1; dk++) { for (var di = -1; di <= 1; di++) { if (isAir(i32(i) + di, i32(k) + dk)) { nearAir = true; } } }
      let cmax = max(max(abs(w[c-N]), abs(w[c])), max(abs(w[c+N]), max(abs(u[i+W*k]), abs(u[i+1u+W*(k-1u)])))) * prm.dt / prm.dx / cutV(i, k);
      if ((nearAir && FLUXSURF < 0.5) || cmax > 0.45) {
        let x = (f32(i)+0.5)*prm.dx; let z = f32(k)*prm.dx; let dt = prm.dt;
        let uu = 0.25*(u[i+W*(k-1u)] + u[i+1u+W*(k-1u)] + u[i+W*k] + u[i+1u+W*k]);
        let xm = x - 0.5*dt*uu; let zm = z - 0.5*dt*w[c];
        o[c] = sW(x - dt*sU(xm, zm), z - dt*sW(xm, zm)); return;
      }
      let wc = w[c]; let near = cutNear(i, k);
      // north and south faces of the w-cell are cell centres k and k-1
      let wn = 0.5*(AW[c]*wc + AW[c+N]*w[c+N]); let ws = 0.5*(AW[c-N]*w[c-N] + AW[c]*wc);
      var qn: f32; if (wn > 0.0) { qn = wc + 0.5*mm(wc - w[c-N], w[c+N] - wc); }
                   else { var d3 = 0.0; if (k + 2u <= prm.nz) { d3 = w[c+2u*N] - w[c+N]; } qn = w[c+N] - 0.5*mm(w[c+N] - wc, d3); if (near && AW[c+N] <= 0.0) { qn = wc; } }
      var qs: f32; if (ws > 0.0) { var d1 = 0.0; if (k >= 2u) { d1 = w[c-N] - w[c-2u*N]; } qs = w[c-N] + 0.5*mm(d1, wc - w[c-N]); if (near && AW[c-N] <= 0.0) { qs = wc; } }
                   else { qs = wc - 0.5*mm(wc - w[c-N], w[c+N] - wc); }
      // east and west faces are corners: u averaged over the two cells above and below
      var fluxE = 0.0; var fluxW = 0.0; var dv = wn - ws;
      if (i + 1u < N) {
        let ve = 0.5*(AU[i+1u+W*(k-1u)]*u[i+1u+W*(k-1u)] + AU[i+1u+W*k]*u[i+1u+W*k]); dv += ve;
        var q: f32; if (ve > 0.0) { var dm = 0.0; if (i > 0u) { dm = wc - w[c-1u]; } q = wc + 0.5*mm(dm, w[c+1u] - wc); }
                    else { var dp = 0.0; if (i + 2u < N) { dp = w[c+2u] - w[c+1u]; } q = w[c+1u] - 0.5*mm(w[c+1u] - wc, dp); if (near && AW[c+1u] <= 0.0) { q = wc; } }
        fluxE = ve*q; }
      if (i > 0u) {
        let vw = 0.5*(AU[i+W*(k-1u)]*u[i+W*(k-1u)] + AU[i+W*k]*u[i+W*k]); dv -= vw;
        var q: f32; if (vw > 0.0) { var dm = 0.0; if (i >= 2u) { dm = w[c-1u] - w[c-2u]; } q = w[c-1u] + 0.5*mm(dm, wc - w[c-1u]); if (near && AW[c-1u] <= 0.0) { q = wc; } }
                    else { var dp = 0.0; if (i + 1u < N) { dp = w[c+1u] - wc; } q = wc - 0.5*mm(wc - w[c-1u], dp); }
        fluxW = vw*q; }
      o[c] = wc - prm.dt/prm.dx*(wn*qn - ws*qs + fluxE - fluxW - DIVC*wc*dv)/cutV(i, k);`, 'override FLUXSURF: f32 = 1.0;\noverride DIVC: f32 = 1.0;\n' + MM + SAMPLE + AIR + CUTHW),
    // MacCormack correction for the faces that took the semi-Lagrangian path (next to the surface
    // or at a high local Courant number): trace forward from the new value, correct by half the
    // round-trip error, and clamp to the four values around the departure point.
    // Reads u (old), u2 (after advection); writes o.
    macU: K([['u', 'f'], ['w', 'f'], ['u2', 'f'], ['o', 'f'], ['typ', 'u'], ['th', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      if (i == 0u || i == prm.nx) { o[c] = u2[c]; return; }
      var nearAir = false;
      for (var dk = -1; dk <= 1; dk++) { for (var di = -2; di <= 1; di++) { if (isAir(i32(i) + di, i32(k) + dk)) { nearAir = true; } } }
      let cmax = max(max(abs(u[c-1u]), abs(u[c])), max(abs(u[c+1u]), max(abs(w[i-1u+N*k]), abs(w[i+N*(k+1u)])))) * prm.dt / prm.dx / cutV(i, k);
      if (!((nearAir && FLUXSURF < 0.5) || cmax > 0.45)) { o[c] = u2[c]; return; }      // the band follows advFU's (flux form to the surface: no band)
      let x = f32(i)*prm.dx; let z = (f32(k)+0.5)*prm.dx; let dt = prm.dt;
      let ww = 0.25*(w[i-1u+N*k] + w[i+N*k] + w[i-1u+N*(k+1u)] + w[i+N*(k+1u)]);
      let xm = x - 0.5*dt*u[c]; let zm = z - 0.5*dt*ww;
      let vx = sU(xm, zm); let vz = sW(xm, zm);
      let xd = x - dt*vx; let zd = z - dt*vz;
      // forward trace of the advected field from the departure point back to here
      let back = sU2(xd + dt*vx, zd + dt*vz);
      let corr = u2[c] + 0.5*(u[c] - back);
      // limiter: stay within the old values around the departure point
      let fx = clamp(xd/prm.dx, 0.0, f32(prm.nx)); let fz = clamp(zd/prm.dx - 0.5, 0.0, f32(prm.nz) - 1.0);
      let i0 = min(u32(fx), prm.nx - 1u); let k0 = min(u32(fz), max(prm.nz, 2u) - 2u); let k1 = min(k0 + 1u, prm.nz - 1u);
      let a = u[i0+W*k0]; let b = u[i0+1u+W*k0]; let cc = u[i0+W*k1]; let d = u[i0+1u+W*k1];
      o[c] = clamp(corr, min(min(a, b), min(cc, d)), max(max(a, b), max(cc, d)));`, 'override FLUXSURF: f32 = 1.0;\noverride DIVC: f32 = 1.0;\n' + SAMPLE + SAMPLE2U + AIR + CUTVU),
    macW: K([['u', 'f'], ['w', 'f'], ['w2', 'f'], ['o', 'f'], ['typ', 'u'], ['th', 'f']], `let W = prm.nx+1u; let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      if (k == 0u || k == prm.nz) { o[c] = w2[c]; return; }
      var nearAir = false;
      for (var dk = -2; dk <= 1; dk++) { for (var di = -1; di <= 1; di++) { if (isAir(i32(i) + di, i32(k) + dk)) { nearAir = true; } } }
      let cmax = max(max(abs(w[c-N]), abs(w[c])), max(abs(w[c+N]), max(abs(u[i+W*k]), abs(u[i+1u+W*(k-1u)])))) * prm.dt / prm.dx / cutV(i, k);
      if (!((nearAir && FLUXSURF < 0.5) || cmax > 0.45)) { o[c] = w2[c]; return; }
      let x = (f32(i)+0.5)*prm.dx; let z = f32(k)*prm.dx; let dt = prm.dt;
      let uu = 0.25*(u[i+W*(k-1u)] + u[i+1u+W*(k-1u)] + u[i+W*k] + u[i+1u+W*k]);
      let xm = x - 0.5*dt*uu; let zm = z - 0.5*dt*w[c];
      let vx = sU(xm, zm); let vz = sW(xm, zm);
      let xd = x - dt*vx; let zd = z - dt*vz;
      let back = sW2(xd + dt*vx, zd + dt*vz);
      let corr = w2[c] + 0.5*(w[c] - back);
      let fx = clamp(xd/prm.dx - 0.5, 0.0, f32(prm.nx) - 1.0); let fz = clamp(zd/prm.dx, 0.0, f32(prm.nz));
      let i0 = min(u32(fx), prm.nx - 2u); let k0 = min(u32(fz), prm.nz - 1u); let i1 = min(i0 + 1u, prm.nx - 1u);
      let a = w[i0+N*k0]; let b = w[i1+N*k0]; let cc = w[i0+N*(k0+1u)]; let d = w[i1+N*(k0+1u)];
      o[c] = clamp(corr, min(min(a, b), min(cc, d)), max(max(a, b), max(cc, d)));`, 'override FLUXSURF: f32 = 1.0;\noverride DIVC: f32 = 1.0;\n' + SAMPLE + SAMPLE2W + AIR + CUTVW),
    // ── sediment: the bed is a height zs per column over the erodible zone (zfix .. zcap) ──
    // sp: 0-2 grain d (m), 3-5 fall velocity (m/s), 6-8 critical Shields, 9 bed speed-up,
    //     10 porosity, 11 tan(angle of repose), 12 slope factor, 13 on, 14 feed, 15 s-1
    // per column: bed shear from the log law at the first water cell above the bed, and
    // Meyer-Peter & Mueller bedload per class, weighted by the mix of the top sediment cell
    sedShear: K([['u', 'f'], ['f', 'f'], ['solid', 'u'], ['bed', 'f'], ['cell', 'f'], ['qc', 'f'], ['ust', 'f'], ['SP', 'U']], `let i = c; if (i >= prm.nx) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let dx = prm.dx; let z = bed[3u*(i)];
      qc[3u*i] = 0.0; qc[3u*i+1u] = 0.0; qc[3u*i+2u] = 0.0; ust[i] = 0.0;
      if (z < 0.0 || spv(13u) < 0.5) { return; }
      let k1 = u32(clamp(ceil(z/dx - 0.5), 0.0, f32(prm.nz) - 1.0));
      let c1 = i + N*k1; if (solid[c1] != 0u || f[c1] < 0.5) { return; }
      // reference velocity: the first water cell, or the one above it when the first is less than half
      // a cell above the bed (a cell that has just opened has hardly any velocity yet, and reading it
      // stalls erosion at every cell boundary)
      var kr = k1; var y = (f32(k1) + 0.5)*dx - z;
      if (y < 0.5*dx && k1 + 1u < prm.nz && solid[c1+N] == 0u && f[c1+N] > 0.5) { kr = k1 + 1u; y = y + dx; }
      y = max(y, 0.3*dx);
      let uc = 0.5*(u[i+W*kr] + u[i+1u+W*kr]);
      var fr = vec3f(0.0); let thick = z - bed[3u*(i)+1u];
      if (k1 > 0u && thick > 1e-6) { let ct = i + N*(k1 - 1u); fr = vec3f(cell[4u*ct], cell[4u*ct+1u], cell[4u*ct+2u]); }
      let tot = fr.x + fr.y + fr.z; if (tot <= 1e-6) { return; }
      fr = fr/tot;
      let dm = fr.x*spv(0u) + fr.y*spv(1u) + fr.z*spv(2u);
      let ustar = 0.41*abs(uc)/max(log(30.0*y/max(2.5*dm, 1e-5)), 2.0);
      ust[i] = ustar;
      let R = spv(15u); let g = prm.g;
      for (var k = 0u; k < 3u; k++) {
        let d = spv(k); let th = ustar*ustar/(R*g*d); let ex = max(th - spv(6u+k), 0.0);
        qc[3u*i+k] = fr[k]*8.0*pow(ex, 1.5)*sqrt(R*g*d*d*d)*sign(uc);
      }`),
    // per face between columns: upwind bedload, slope correction, never more than the donor has
    sedFlux: K([['qc', 'f'], ['bed', 'f'], ['q', 'f'], ['SP', 'U']], `let j = c; if (j > prm.nx) {return;}
      let dtm = max(spv(9u)*prm.dt, 1e-9); let dx = prm.dx; let por = spv(10u);
      for (var k = 0u; k < 3u; k++) {
        var qf = 0.0;
        if (j == 0u) { if (spv(14u) > 0.5 && bed[3u*(0)] >= 0.0) { qf = max(qc[k], 0.0); } }
        else if (j == prm.nx) { if (bed[3u*(j-1u)] >= 0.0 && prm.mode < 0.5) { qf = max(qc[3u*(j-1u)+k], 0.0); } }   // a wave flume's far end is closed
        else {
          let za = bed[3u*(j-1u)]; let zb = bed[3u*(j)];
          if (za >= 0.0 && zb >= 0.0) {
            let a = qc[3u*(j-1u)+k]; let b = qc[3u*j+k];
            qf = select(b, a, a + b > 0.0);
            qf = qf*max(1.0 - spv(12u)*sign(qf)*(zb - za)/dx, 0.0);
            let dn = select(j, j - 1u, qf > 0.0);
            let avail = max(bed[3u*(dn)] - bed[3u*(dn)+1u], 0.0)*(1.0 - por)*dx/dtm;
            qf = clamp(qf, -0.5*avail, 0.5*avail);
          }
        }
        q[3u*j+k] = qf;
      }`),
    // per column: Exner (bedload divergence plus net deposition from suspension), and the mix of
    // what is arriving, for new deposits
    sedExner: K([['q', 'f'], ['bed', 'f'], ['colx', 'f'], ['cell', 'f'], ['SP', 'U']], `let i = c; if (i >= prm.nx) {return;}
      if (bed[3u*(i)] < 0.0 || spv(13u) < 0.5) { return; }
      let dtm = spv(9u)*prm.dt; let dx = prm.dx;
      var dV = 0.0; var inc = vec3f(0.0);
      for (var k = 0u; k < 3u; k++) {
        let qa = q[3u*i+k]; let qb = q[3u*(i+1u)+k]; let s2 = colx[6u*i+k];
        dV += -(qb - qa)/dx + s2;
        inc[k] = max(qa, 0.0) + max(-qb, 0.0) + max(s2*dx, 0.0);
      }
      let dz = clamp(dtm*dV/(1.0 - spv(10u)), -0.2*dx, 0.2*dx);
      let z0 = bed[3u*(i)];
      // active layer (Hirano): the top sediment cell's mix changes class by class with what leaves
      // and arrives, so selective transport sorts the bed (fines leave, gravel stays: armouring)
      if (z0 - bed[3u*(i)+1u] > 1e-6) {
        // the top sediment cell: the one under the first water cell (the lowest cell whose centre is at
        // or above the bed surface; cells below are sediment, as sedCells flips them), as in sedShear
        let k1 = u32(clamp(ceil(z0/dx - 0.5), 1.0, f32(prm.nz) - 1.0)); let ct = i + prm.nx*(k1 - 1u);
        var m = vec3f(cell[4u*ct], cell[4u*ct+1u], cell[4u*ct+2u]); let La = dx;
        for (var k = 0u; k < 3u; k++) {
          let dzk = dtm*(-(q[3u*(i+1u)+k] - q[3u*i+k])/dx + colx[6u*i+k])/(1.0 - spv(10u));
          m[k] = max(m[k]*La + dzk, 0.0);
        }
        let mt = m.x + m.y + m.z;
        if (mt > 1e-9) { cell[4u*ct] = m.x/mt; cell[4u*ct+1u] = m.y/mt; cell[4u*ct+2u] = m.z/mt; }
      }
      bed[3u*(i)] = clamp(z0 + dz, bed[3u*(i)+1u], max(bed[3u*(i)+2u] - 0.01*dx, bed[3u*(i)+1u]));
      let t = inc.x + inc.y + inc.z;
      if (t > 1e-12) { colx[6u*i+3u] = inc.x/t; colx[6u*i+4u] = inc.y/t; colx[6u*i+5u] = inc.z/t; }`),
    // slumping: where two columns differ by more than the angle of repose, move half the excess
    // (red-black over faces, so no column is touched twice in one pass)
    sedAval: K([['bed', 'f'], ['SP', 'U']], `let j = 2u*c + PAR + 1u; if (j >= prm.nx) {return;}
      if (spv(13u) < 0.5) { return; }
      let a = j - 1u; let b = j; let za = bed[3u*(a)]; let zb = bed[3u*(b)]; if (za < 0.0 || zb < 0.0) { return; }
      let d = za - zb; let mx = spv(11u)*prm.dx; if (abs(d) <= mx) { return; }
      var mv = 0.5*(abs(d) - mx);
      if (d > 0.0) { mv = min(mv, min(za - bed[3u*(a)+1u], bed[3u*(b)+2u] - 0.01*prm.dx - zb)); mv = max(mv, 0.0); bed[3u*(a)] = za - mv; bed[3u*(b)] = zb + mv; }
      else { mv = min(mv, min(zb - bed[3u*(b)+1u], bed[3u*(a)+2u] - 0.01*prm.dx - za)); mv = max(mv, 0.0); bed[3u*(b)] = zb - mv; bed[3u*(a)] = za + mv; }`, 'override PAR: u32;\n'),
    // the sediment's cells follow the bed: a cell holds sediment (sedm) when its centre is under the bed
    // surface, inside the erodible zone; new sediment records its mix, the time it was laid down, and
    // its roughness. What the water sees of the bed is bedCells' business (cut cells).
    sedCells: K([['sedm', 'u'], ['bed', 'f'], ['cell', 'f'], ['colx', 'f'], ['tb', 'f'], ['ks', 'f'], ['cs', 'f'], ['th', 'f'], ['SP', 'U']], `if (c >= prm.nx*prm.nz) {return;}
      if (spv(13u) < 0.5) { return; }
      let N = prm.nx; let i = c % N; let k = c / N; let z = bed[3u*(i)]; if (z < 0.0) { return; }
      let zc = (f32(k) + 0.5)*prm.dx;
      if (zc <= bed[3u*(i)+1u] || zc >= bed[3u*(i)+2u]) { return; }
      let want = zc < z; let isS = sedm[c] != 0u;
      if (want && !isS) {
        sedm[c] = 1u;
        // a new cell continues the active layer under it (which already took in what arrived);
        // only on a bare floor does it take the arriving mix
        var m = vec3f(colx[6u*i+3u], colx[6u*i+4u], colx[6u*i+5u]);
        if (k > 0u && sedm[c-N] != 0u) {
          let mb = vec3f(cell[4u*(c-N)], cell[4u*(c-N)+1u], cell[4u*(c-N)+2u]); let tb2 = mb.x + mb.y + mb.z;
          if (tb2 > 1e-6) { m = mb/tb2; }
        }
        cell[4u*c] = m.x; cell[4u*c+1u] = m.y; cell[4u*c+2u] = m.z; cell[4u*c+3u] = tb[0]*spv(9u);
        ks[c] = 2.5*(m.x*spv(0u) + m.y*spv(1u) + m.z*spv(2u));
        // the sand this cell held in suspension moves to the cell above (it was deleted, a leak that grew
        // with the suspension, audit I5); amounts follow the cells' open volumes
        if (k + 1u < prm.nz) { let ca = c + N; let r = th[c]/max(th[ca], 0.05);
          cs[3u*ca] += cs[3u*c]*r; cs[3u*ca+1u] += cs[3u*c+1u]*r; cs[3u*ca+2u] += cs[3u*c+2u]*r; }
        cs[3u*c] = 0.0; cs[3u*c+1u] = 0.0; cs[3u*c+2u] = 0.0;
      } else if (!want && isS) {
        // the half cell of sediment left under the surface merges into the new top cell below
        if (k > 0u && sedm[c-N] != 0u) {
          let ma = vec3f(cell[4u*c], cell[4u*c+1u], cell[4u*c+2u]); let mb = vec3f(cell[4u*(c-N)], cell[4u*(c-N)+1u], cell[4u*(c-N)+2u]);
          let ta = ma.x + ma.y + ma.z; let tbb = mb.x + mb.y + mb.z;
          if (ta > 1e-6 && tbb > 1e-6) { let mm2 = (ma/ta + 2.0*mb/tbb)/3.0; cell[4u*(c-N)] = mm2.x; cell[4u*(c-N)+1u] = mm2.y; cell[4u*(c-N)+2u] = mm2.z; }
        }
        sedm[c] = 0u;
        cs[3u*c] = 0.0; cs[3u*c+1u] = 0.0; cs[3u*c+2u] = 0.0;
      }`),
    // The bed as the water sees it: inside the erodible zone the solid fraction of each cell follows the
    // bed height (so the bed is cut cells, and moves smoothly through them), on top of whatever fixed
    // shape also covers the cell (sf0). The cut-cell geometry is then rebuilt from sf.
    // Water: f is the water's share of the open volume and stays as it is while the bed moves through a
    // cell, and a cell that opens (the bed has dropped out of a closed cell) starts as water if there is
    // water above it; colWater then puts the column's water right at its surface, so the water a rising
    // bed displaces lifts the surface and a falling bed lowers it. Suspended sand keeps its amount (its
    // concentration rises as the cell's open volume shrinks).
    // CUTB 0 keeps whole cells (the cell is solid when its centre is under the bed), for comparison.
    bedCells: K([['solid', 'u'], ['sf', 'f'], ['bed', 'f'], ['f', 'f'], ['cs', 'f'], ['th', 'f'], ['ks', 'f'], ['sf0', 'f'], ['SP', 'U']], `if (c >= prm.nx*prm.nz) {return;}
      if (spv(13u) < 0.5) { return; }
      let N = prm.nx; let i = c % N; let k = c / N; let z = bed[3u*i]; if (z < 0.0) { return; }
      let zc = (f32(k) + 0.5)*prm.dx;
      if (zc <= bed[3u*i+1u] || zc >= bed[3u*i+2u]) { return; }
      var sb = clamp(z/prm.dx - f32(k), 0.0, 1.0); if (CUTB < 0.5) { sb = select(0.0, 1.0, zc < z); }
      let sn = max(sb, sf0[c]); let closed = sn >= 1.0 - CLOSE; let told = th[c];
      if (solid[c] != 0u && !closed) {
        f[c] = select(0.0, 1.0, k + 1u < prm.nz && f[min(c + N, N*prm.nz - 1u)] > 0.5);
        cs[3u*c] = 0.0; cs[3u*c+1u] = 0.0; cs[3u*c+2u] = 0.0;
      } else if (!closed && told > 0.0) {
        let r = min(told/(1.0 - sn), 2.0); cs[3u*c] *= r; cs[3u*c+1u] *= r; cs[3u*c+2u] *= r;
      }
      // a cut cell whose centre is above the bed takes the roughness of the sediment under it; an open one has none
      if (zc >= z && sf0[c] <= 0.0) { if (sn > 1e-4 && k > 0u) { ks[c] = ks[c-N]; } else { ks[c] = 0.0; } }
      sf[c] = sn;`, 'override CLOSE: f32 = 0.05;\noverride CUTB: f32 = 1.0;\n'),
    // per column, after bedCells and before the geometry is rebuilt (th is still the old open volume, sf
    // the new solid fraction): the water the bed's move has made or taken (f kept while the open volume
    // changed) is taken from or given back to the column's surface, so the column keeps its water
    colWater: K([['f', 'f'], ['th', 'f'], ['sf', 'f'], ['bed', 'f'], ['SP', 'U']], `let i = c; if (i >= prm.nx) {return;}
      if (spv(13u) < 0.5 || bed[3u*i] < 0.0) { return; }
      let N = prm.nx; var dW = 0.0; var top = -1; var stop = -1; var started = false; var done = false;
      for (var k = 0u; k < prm.nz; k++) {
        let q = i + N*k; let tn = tnew(q); let to = th[q];
        if (tn != to) { dW += f[q]*(tn - to); }
        // the connected water from the bed up: top is its highest cell over half full, stop the cell above it
        if (!done && tn > 0.0) { started = true; if (f[q] > 0.5) { top = i32(k); } else { stop = i32(k); done = true; } }
        else if (!done && started && tn <= 0.0) { done = true; }
      }
      var need = -dW; if (abs(need) < 1e-9 || (top < 0 && stop < 0)) { return; }
      // add at the top water cell and upward; take from the highest cell that holds water and downward
      // (a column with only a film on its bed: the film's own cell)
      var k = top; if (top < 0 || (need < 0.0 && stop >= 0 && f[i + N*u32(stop)] > 0.0)) { k = stop; }
      for (var it = 0; it < 4; it++) {
        if (k < 0 || k >= i32(prm.nz)) { break; }
        let q = i + N*u32(k); let tn = tnew(q); if (tn <= 0.0) { break; }
        let d = min(abs(need), select(f[q], 1.0 - f[q], need > 0.0)*tn);
        f[q] = clamp(f[q] + sign(need)*d/tn, 0.0, 1.0); need -= sign(need)*d;
        if (abs(need) < 1e-9) { break; }
        k += select(-1, 1, need > 0.0);
      }`, 'override CLOSE: f32 = 0.05;\nfn tnew(q:u32) -> f32 { let s = sf[q]; return select(1.0 - s, 0.0, s >= 1.0 - CLOSE); }\n'),
    // suspended load per class: carried by the flow, settling at the fall velocity, mixed by
    // K = kappa u* z' (1 - z'/h) + nu (z' above the bed, h the local depth: the classic
    // parabolic profile behind the Rouse equation). First-order upwind, conservative; nothing
    // crosses into air, solids or the bed (the bed exchange is susBed). Clear water comes in.
    // In cut cells the concentration is per open volume: the fluxes pass through the faces' openings and
    // the change is divided by the open volume (cg: left, bottom, open volume, right). The smoothed u*
    // rides in the upper half of the eta buffer (a kernel may bind eight buffers).
    susAdv: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['cs', 'f'], ['co', 'f'], ['bed', 'f'], ['eta', 'f'], ['cg', 'f'], ['SP', 'U']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let i = c % N; let k = c / N; let dx = prm.dx;
      // sand is carried in water cells whose centre is above the bed; the sliver of a cut cell under it holds none
      if (!sand(c, i, k) || spv(13u) < 0.5) {
        // a cell that has drained (air above water) hands its sand to the water cell below, which takes it in
        // below (it stayed behind in the air and came back with the next crest: an upside-down mean profile
        // near the break, 2026-11-30)
        if (spv(13u) >= 0.5 && typ[c] == 2u && k > 0u && sand(c - N, i, k - 1u)) { co[3u*c] = 0.0; co[3u*c+1u] = 0.0; co[3u*c+2u] = 0.0; return; }
        co[3u*c] = cs[3u*c]; co[3u*c+1u] = cs[3u*c+1u]; co[3u*c+2u] = cs[3u*c+2u]; return; }
      let zb = max(bed[3u*i], 0.0); let h = max(eta[i] - zb, dx); let us = eta[prm.nx + i];
      let aW = cg[4u*c]; let aS = cg[4u*c+1u]; let aE = cg[4u*c+3u]; var aN = 0.0; if (k + 1u < prm.nz) { aN = cg[4u*(c+N)+1u]; } let to = cg[4u*c+2u];
      for (var q = 0u; q < 3u; q++) {
        let ws = spv(3u + q); let C = cs[3u*c+q];
        // second-order upwind with a minmod limiter (first order next to walls, air and the bed)
        var fe = 0.0;
        if (i + 1u < N) { let cn = c + 1u; if (sand(cn, i + 1u, k)) { let ue = u[i+1u+W*k];
          let ce = select(face(cv(i32(i)+2, i32(k), q, cs[3u*cn+q]), cs[3u*cn+q], C), face(cv(i32(i)-1, i32(k), q, C), C, cs[3u*cn+q]), ue > 0.0);
          fe = ue*ce - kmix(k, us, zb, h)*(cs[3u*cn+q] - C)/dx; } }
        else if (prm.mode < 0.5) { fe = max(u[i+1u+W*k], 0.0)*C; }
        var fw = 0.0;
        if (i > 0u) { let cn = c - 1u; if (sand(cn, i - 1u, k)) { let uw = u[i+W*k];
          let cw = select(face(cv(i32(i)+1, i32(k), q, C), C, cs[3u*cn+q]), face(cv(i32(i)-2, i32(k), q, cs[3u*cn+q]), cs[3u*cn+q], C), uw > 0.0);
          fw = uw*cw - kmix(k, us, zb, h)*(C - cs[3u*cn+q])/dx; } }
        else { fw = select(min(u[i+W*k], 0.0)*C, u[i+W*k]*C, prm.mode < 0.5 && spv(14u) > 0.5); }   // equilibrium supply: a river brings in what it carries (zero gradient, as for bedload); else clear water in
        var fN = 0.0;
        if (k + 1u < prm.nz) { let cn = c + N; if (sand(cn, i, k + 1u)) { let wn = w[i+N*(k+1u)] - ws;
          let cnf = select(face(cv(i32(i), i32(k)+2, q, cs[3u*cn+q]), cs[3u*cn+q], C), face(cv(i32(i), i32(k)-1, q, C), C, cs[3u*cn+q]), wn > 0.0);
          fN = wn*cnf - kmixz(k + 1u, us, zb, h)*(cs[3u*cn+q] - C)/dx; } }
        var fs = 0.0;
        if (k > 0u) { let cn = c - N; if (sand(cn, i, k - 1u)) { let wsf = w[i+N*k] - ws;
          let csf = select(face(cv(i32(i), i32(k)+1, q, C), C, cs[3u*cn+q]), face(cv(i32(i), i32(k)-2, q, cs[3u*cn+q]), cs[3u*cn+q], C), wsf > 0.0);
          fs = wsf*csf - kmixz(k, us, zb, h)*(C - cs[3u*cn+q])/dx; } }
        var gain = 0.0;
        if (k + 1u < prm.nz && typ[c + N] == 2u) { gain = cs[3u*(c + N)+q]*cg[4u*(c + N)+2u]/max(to, 0.05); }   // from a drained cell above (see above)
        co[3u*c+q] = max(C - prm.dt/dx*(aE*fe - aW*fw + aN*fN - aS*fs)/to, 0.0) + gain;
      }`, MM + `fn sand(cc:u32, i:u32, k:u32) -> bool { if (typ[cc] != 1u) { return false; } let z = bed[3u*i]; return !(z >= 0.0 && (f32(k) + 0.5)*prm.dx < z); }
// mixing height: the depth in a river; under waves the wave boundary layer, 2 kappa u* / omega (audit I5:
// the river's full-depth profile stirred sand through the whole column under every wave; above the layer
// the resolved eddies of breaking carry it)
fn hmix(us:f32, h:f32) -> f32 { if (prm.mode < 0.5 || WBL == 0u) { return h; } return clamp(2.0*0.41*us/max(prm.om, 1e-3), prm.dx, h); }
fn kmix(k:u32, us:f32, zb:f32, h:f32) -> f32 { let hm = hmix(us, h); let z = clamp((f32(k) + 0.5)*prm.dx - zb, 0.0, hm); return 0.41*us*z*(1.0 - z/hm) + 1e-6; }
fn kmixz(k:u32, us:f32, zb:f32, h:f32) -> f32 { let hm = hmix(us, h); let z = clamp(f32(k)*prm.dx - zb, 0.0, hm); return 0.41*us*z*(1.0 - z/hm) + 1e-6; }
override WBL: u32 = 1u;
// the concentration in cell (i, k), or the fallback where that cell is not water (zero gradient)
fn cv(i:i32, k:i32, q:u32, fb:f32) -> f32 { if (i < 0 || k < 0 || i >= i32(prm.nx) || k >= i32(prm.nz)) { return fb; } let c = u32(i) + prm.nx*u32(k); if (typ[c] != 1u) { return fb; } return cs[3u*c+q]; }
// limited face value from the cell upstream of the donor, the donor, and the receiver
// (van Leer limiter: minmod, which always takes the smaller slope, flattened the Rouse profile
// by about 18% in its exponent; van Leer's harmonic mean is less biased on smooth profiles)
fn vl(a:f32, b:f32) -> f32 { if (a*b <= 0.0) { return 0.0; } return 2.0*a*b/(a + b); }
fn face(cuu:f32, cu:f32, cd:f32) -> f32 { return cu + 0.5*vl(cu - cuu, cd - cu); }
`),
    // bed exchange per column: pickup E = ws c_a (van Rijn 1984 reference concentration, only
    // where u* > ws), settling D = ws C at the first water cell; the net (D - E) goes to Exner
    susBed: K([['typ', 'u'], ['bed', 'f'], ['cell', 'f'], ['cs', 'f'], ['colx', 'f'], ['ust', 'f'], ['ustK', 'f'], ['tho', 'f'], ['SP', 'U']], `let i = c; if (i >= prm.nx) {return;}
      colx[6u*i] = 0.0; colx[6u*i+1u] = 0.0; colx[6u*i+2u] = 0.0;
      let z = bed[3u*i]; if (z < 0.0 || spv(13u) < 0.5) { ustK[i] = 0.0; return; }
      let N = prm.nx; let dx = prm.dx;
      let k1 = u32(clamp(ceil(z/dx - 0.5), 0.0, f32(prm.nz) - 1.0)); let c1 = i + N*k1;
      if (typ[c1] != 1u) { ustK[i] = 0.0; return; }
      // mixing in the water column follows a smoothed u*, relaxed over one eddy turnover (h / u*,
      // kept between 1 and 30 s): depth-scale mixing does not follow every flicker of the bed shear,
      // and a profile that switches with it averages flatter than Rouse
      var kt = k1; while (kt + 1u < prm.nz && typ[i + N*(kt + 1u)] == 1u) { kt++; }
      let hl = max(f32(kt + 1u)*dx - z, dx);
      let tau = clamp(hl/max(ustK[i], 1e-3), 1.0, 30.0);
      ustK[i] = ustK[i] + (ust[i] - ustK[i])*min(prm.dt/tau, 1.0);
      var fr = vec3f(0.0);
      if (k1 > 0u && z - bed[3u*i+1u] > 1e-6) { let ct = c1 - N; fr = vec3f(cell[4u*ct], cell[4u*ct+1u], cell[4u*ct+2u]); }
      let tot = fr.x + fr.y + fr.z; if (tot > 1e-6) { fr = fr/tot; }
      let us = ust[i]; let a = max((f32(k1) + 0.5)*dx - z, 0.3*dx); let R = spv(15u);
      for (var q = 0u; q < 3u; q++) {
        let d = spv(q); let ws = spv(3u + q); let thc = spv(6u + q);
        var E = 0.0;
        if (us > ws && tot > 1e-6) {
          let th = us*us/(R*prm.g*d); let T = max(th/thc - 1.0, 0.0);
          let Ds = d*pow(R*prm.g/1e-12, 1.0/3.0);
          let ca = min(0.015*d*pow(T, 1.5)/(a*pow(Ds, 0.3)), 0.05);
          E = fr[q]*ws*ca;
        }
        let Cb = cs[3u*c1+q]; var D = ws*Cb; let t1 = max(tho[c1], 0.3);      // the cell's open share (the bed cuts it)
        // a cell cannot drop more than it holds, or pick up more than the bed can give
        D = min(D, Cb*t1*dx/prm.dt);
        cs[3u*c1+q] = max(Cb + prm.dt*(E - D)/(t1*dx), 0.0);
        colx[6u*i+q] = D - E;
      }`),
    // flexible plants (Luhar & Nepf 2011), per column: the Cauchy number Ca = (1/2) rho Cd d u^2 l^3 / EI
    // (their Eq. 8, read at the source 2026-11-29; the 1/2 was missing before, so plants bent too far)
    // from the mean velocity over the plants gives the effective length
    // l_e / l = 1 - (1 - 0.9 Ca^(-1/3)) / (1 + 8 Ca^(-3/2)) (their Eq. 16 without buoyancy, B = 0); bent plants drag only over their lower
    // l_e (pf = 1 below base + l_e, 0 above). Quasi-static: under waves the meadow sways with each wave.
    // pl per column: base (m), length (m), stem d (m), Cd, EI (N m2); out: l_e/l and flow direction
    plantBend: K([['u', 'f'], ['pl', 'f'], ['pf', 'f'], ['po', 'f']], `let i = c; if (i >= prm.nx) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let dx = prm.dx;
      let base = pl[5u*i]; let l = pl[5u*i+1u];
      if (l <= 0.0) { po[2u*i] = 1.0; po[2u*i+1u] = 0.0; return; }
      let k0 = u32(floor(base/dx)); let k1 = min(u32(ceil((base + l)/dx)), prm.nz);
      var us = 0.0; var n = 0.0;
      for (var k = k0; k < k1; k++) { us += 0.5*(u[i+W*k] + u[i+1u+W*k]); n += 1.0; }
      let U = select(0.0, us/n, n > 0.0);
      let Ca = 0.5*1000.0*pl[5u*i+3u]*pl[5u*i+2u]*U*U*l*l*l/max(pl[5u*i+4u], 1e-12);
      var r = 1.0;
      if (Ca > 1e-6) { r = 1.0 - (1.0 - 0.9*pow(Ca, -1.0/3.0))/(1.0 + 8.0*pow(Ca, -1.5)); }
      r = clamp(r, 0.05, 1.0);
      po[2u*i] = r; po[2u*i+1u] = select(0.0, sign(U), abs(U) > 1e-4);
      let top = base + r*l;
      for (var k = k0; k < k1; k++) { pf[i + N*k] = select(0.0, 1.0, (f32(k) + 0.5)*dx < top); }`),
    // dye: a passive tracer released by the dye tool, carried by the flow (van Leer upwind, the same
    // flux form as the suspended load) with a little diffusion; nothing crosses into air or solids
    dyeAdv: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['cs', 'f'], ['co', 'f'], ['cg', 'f'], ['nt', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let i = c % N; let k = c / N; let dx = prm.dx; let q = 0u;
      if (typ[c] != 1u) { co[c] = cs[c]*select(1.0, 0.0, typ[c] == 0u); return; }
      let C = cs[c];
      let aW = cg[4u*c]; let aS = cg[4u*c+1u]; let aE = cg[4u*c+3u]; var aN = 0.0; if (k + 1u < prm.nz) { aN = cg[4u*(c+N)+1u]; } let to = cg[4u*c+2u];
      var fe = 0.0;
      if (i + 1u < N) { let cn = c + 1u; if (typ[cn] == 1u) { let ue = u[i+1u+W*k];
        let ce = select(face(cv(i32(i)+2, i32(k), q, cs[cn]), cs[cn], C), face(cv(i32(i)-1, i32(k), q, C), C, cs[cn]), ue > 0.0);
        fe = ue*ce - kd(c, cn)*(cs[cn] - C)/dx; } }
      else { fe = max(u[i+1u+W*k], 0.0)*C; }
      var fw = 0.0;
      if (i > 0u) { let cn = c - 1u; if (typ[cn] == 1u) { let uw = u[i+W*k];
        let cw = select(face(cv(i32(i)+1, i32(k), q, C), C, cs[cn]), face(cv(i32(i)-2, i32(k), q, cs[cn]), cs[cn], C), uw > 0.0);
        fw = uw*cw - kd(c, cn)*(C - cs[cn])/dx; } }
      else { fw = min(u[i+W*k], 0.0)*C; }
      var fN = 0.0;
      if (k + 1u < prm.nz) { let cn = c + N; if (typ[cn] == 1u) { let wn = w[i+N*(k+1u)];
        let cf = select(face(cv(i32(i), i32(k)+2, q, cs[cn]), cs[cn], C), face(cv(i32(i), i32(k)-1, q, C), C, cs[cn]), wn > 0.0);
        fN = wn*cf - kd(c, cn)*(cs[cn] - C)/dx; } }
      var fS = 0.0;
      if (k > 0u) { let cn = c - N; if (typ[cn] == 1u) { let wsf = w[i+N*k];
        let cf = select(face(cv(i32(i), i32(k)+1, q, C), C, cs[cn]), face(cv(i32(i), i32(k)-2, q, cs[cn]), cs[cn], C), wsf > 0.0);
        fS = wsf*cf - kd(c, cn)*(C - cs[cn])/dx; } }
      co[c] = clamp(C - prm.dt/dx*(aE*fe - aW*fw + aN*fN - aS*fS)/to, 0.0, 1.0);`, MM + `fn cv(i:i32, k:i32, q:u32, fb:f32) -> f32 { if (i < 0 || k < 0 || i >= i32(prm.nx) || k >= i32(prm.nz)) { return fb; } let c = u32(i) + prm.nx*u32(k); if (typ[c] != 1u) { return fb; } return cs[c]; }
fn vl(a:f32, b:f32) -> f32 { if (a*b <= 0.0) { return 0.0; } return 2.0*a*b/(a + b); }
fn face(cuu:f32, cu:f32, cd:f32) -> f32 { return cu + 0.5*vl(cu - cuu, cd - cu); }
// dye spreads with the turbulence (audit stage 8): eddy viscosity over a turbulent Schmidt number of
// 0.7 plus a small floor, so filaments stay thin in calm flow and bloom in a roller (it was a fixed
// 2e-4 m2/s everywhere); held under the explicit limit
fn kd(a:u32, b:u32) -> f32 { return min(0.5*(nt[a] + nt[b])/0.7 + DYE_K0, 0.2*prm.dx*prm.dx/prm.dt); }
const DYE_K0: f32 = 2e-5;
`),
    // inject dye in a disc (x, z, r, amount) from the DI uniform
    dyeInject: K([['f', 'f'], ['solid', 'u'], ['dye', 'f'], ['DI', 'U']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let x = (f32(c % N) + 0.5)*prm.dx; let z = (f32(c / N) + 0.5)*prm.dx;
      let dx2 = x - spv(0u); let dz2 = z - spv(1u); let r = max(spv(2u), prm.dx);
      let d2 = (dx2*dx2 + dz2*dz2)/(r*r);
      if (d2 > 1.0 || solid[c] != 0u || f[c] < 0.5) { return; }
      dye[c] = max(dye[c], spv(3u)*(1.0 - d2*d2));`),
    // particles, for the look (abstract, like the sediment interface's grains). Each: x, z, -, -, vx,
    // vz, age, kind. Tracers (kind 0) ride the flow in the water and are reborn at random water cells.
    // Foam (kind 1) is born where the water is torn up (strong shear, or water thrown upward at the
    // surface); in the air it flies ballistically, in the water it rides the flow, rises, and fades.
    // PU: 0 dt (s of model time this frame), 1 time, 2 frame, 3 tracers, 4 foam, 5 still depth, 6 -, 7 -
    partStep: K([['u', 'f'], ['w', 'f'], ['f', 'f'], ['solid', 'u'], ['eta', 'f'], ['PT', 'f'], ['nt', 'f'], ['PU', 'U']], `let nT = u32(spv(3u)); let nF = u32(spv(4u)); if (c >= nT + nF) {return;}
      let dt = spv(0u); let o = 8u*c; let kind = select(0u, 1u, c >= nT);
      var x = PT[o]; var z = PT[o+1u]; var vx = PT[o+4u]; var vz = PT[o+5u]; var age = PT[o+6u];
      let px0 = x; let pz0 = z; var fresh = false;      // where it was; fresh = born this step (no line drawn)
      var sd = c*747796405u + u32(spv(2u))*2891336453u + 12345u + u32(spv(6u))*2654435761u;
      let life = select(2.5 + 3.5*rnd(&sd), 1.0 + 2.0*rnd(&sd), kind == 1u);
      let L = f32(prm.nx)*prm.dx; let Hd = f32(prm.nz)*prm.dx; let h0 = max(spv(5u), prm.dx);
      if (age >= 0.0) { age += dt; }
      let inside = x > 0.0 && x < L && z > 0.0 && z < Hd;
      let cl = cellOf(x, z); let wet = inside && solid[cl] == 0u && fAt2(x, z) >= 0.5; let dry = inside && solid[cl] == 0u && !wet;
      if (kind == 0u) {
        if (age < 0.0 || age > life || !wet) {
          // reborn at a random water cell (a few tries)
          age = -1.0; fresh = true;
          for (var t = 0u; t < 4u; t++) {
            let xi = rnd(&sd)*L; let zi = rnd(&sd)*Hd; let ci = cellOf(xi, zi);
            if (solid[ci] == 0u && fAt2(xi, zi) >= 0.5) { x = xi; z = zi; age = 0.0; break; }
          }
          let v = vel(x, z); vx = v.x; vz = v.y;
        } else if (dt > 0.0) {
          let v1 = vel(x, z); let v2 = vel(x + 0.5*dt*v1.x, z + 0.5*dt*v1.y);
          x += dt*v2.x; z += dt*v2.y; vx = v2.x; vz = v2.y;
        }
      } else {
        if (age < 0.0 || age > life || !inside || (inside && solid[cl] != 0u)) {
          age = -1.0; fresh = true;
          // try to be born: a random column, at its surface or somewhere in the water below it; one try per
          // 1/60 s of model time (up to four a step), so the foam does not depend on the frame rate
          let tries = min(4u, u32(ceil(dt*60.0 - 1e-4)));
          for (var tr = 0u; tr < tries; tr++) { if (age >= 0.0) { break; }
          let i = min(u32(rnd(&sd)*f32(prm.nx)), prm.nx - 1u); let e = eta[i];
          if (e > 0.0 && dt > 0.0) {
            let atSurf = rnd(&sd) < 0.6;
            let zb = select(rnd(&sd)*e, e - rnd(&sd)*2.0*prm.dx, atSurf);
            let xb = (f32(i) + rnd(&sd))*prm.dx;
            let cb = cellOf(xb, zb);
            if (solid[cb] == 0u && fAt2(xb, zb) >= 0.5) {
              let v = vel(xb, zb); let sh = shearAt(xb, zb);
              // the local depth (surface down to the first solid) sets the shear and speed scales
              var kd = u32(clamp(e/prm.dx, 0.0, f32(prm.nz) - 1.0)); while (kd > 0u && solid[i + prm.nx*kd] == 0u) { kd--; }
              let hl = max(e - f32(kd + 1u)*prm.dx, 2.0*prm.dx);
              let tsc = sqrt(prm.g/hl);
              // torn-up water (audit stage 8): births in proportion to the turbulent dissipation
              // eps = nu_t S^2, scaled by the flow's own (u^2 + g h)^1.5 / h, so foam marks where the energy
              // line drops: a jump roller or a breaking crest, not a smooth river, nor a fast thin jet whose
              // bed friction dissipates without tearing the surface; only in the upper part of the water,
              // where air gets in
              let near = smoothstep(0.55, 0.8, (zb - f32(kd + 1u)*prm.dx)/hl);
              let eps = nt[cb]*sh*sh; let ke = dot(v, v) + prm.g*hl;
              var m = near*min(eps*hl/(FOAM_EPS*ke*sqrt(ke)), 1.0);
              // and spray: water thrown upward at the surface, faster than a rising crest moves (a crest over
              // a reef rises at about 0.15 sqrt(g h) and stays clear until it breaks; a splash runs near 1)
              let up = smoothstep(0.25, 0.5, v.y/sqrt(prm.g*hl));
              if (atSurf) { m = max(m, up); }
              // born at a rate, not per frame: 1 - exp(-m dt / tau), tau = 1/60 s keeps the look at 60 frames a second
              if (rnd(&sd) < 1.0 - exp(-m*dt*60.0/f32(tries))) {
                x = xb; z = zb; age = 0.0; vx = v.x; vz = v.y;
                if (atSurf && up > 0.0) { vx = v.x*(1.0 + 0.3*rnd(&sd)); vz = v.y*(1.1 + 0.6*rnd(&sd)) + 0.1*sqrt(prm.g*h0)*rnd(&sd); }
              }
            }
          }
        }
        } else if (dt > 0.0) {
          if (dry) { vz -= prm.g*dt; vx *= (1.0 - 0.5*dt); x += vx*dt; z += vz*dt; }
          else if (wet) { let v = vel(x, z); let rise = 0.04*sqrt(prm.g*h0);
            // bubbles dragged a few cells under dissolve quickly, so foam stays a surface feature instead of
            // hanging in curtains or tracing the eddies of a breaker
            let sub = eta[min(u32(max(x/prm.dx, 0.0)), prm.nx - 1u)] - z; age += dt*(4.0*smoothstep(0.15, 0.5, sub/h0) + 8.0*smoothstep(2.0*prm.dx, 6.0*prm.dx, sub));
            vx = v.x; vz = v.y + rise; x += vx*dt; z += vz*dt; if (z > eta[min(u32(max(x/prm.dx, 0.0)), prm.nx - 1u)]) { z = eta[min(u32(max(x/prm.dx, 0.0)), prm.nx - 1u)] - 0.2*prm.dx; } }
        }
      }
      PT[o] = x; PT[o+1u] = z; PT[o+2u] = select(px0, x, fresh); PT[o+3u] = select(pz0, z, fresh); PT[o+4u] = vx; PT[o+5u] = vz; PT[o+6u] = age; PT[o+7u] = f32(kind);`,
      SAMPLE + `// dissipation (over (u^2 + g h)^1.5 / h) at which a foam try always succeeds
const FOAM_EPS: f32 = 0.05;
fn rnd(s: ptr<function, u32>) -> f32 { *s = *s*747796405u + 2891336453u; var r = ((*s >> ((*s >> 28u) + 4u)) ^ *s)*277803737u; r = (r >> 22u) ^ r; return f32(r)/4294967295.0; }
fn cellOf(x:f32, z:f32) -> u32 { let i = u32(clamp(x/prm.dx, 0.0, f32(prm.nx) - 1.0)); let k = u32(clamp(z/prm.dx, 0.0, f32(prm.nz) - 1.0)); return i + prm.nx*k; }
fn fAt2(x:f32, z:f32) -> f32 { return f[cellOf(x, z)]; }
fn vel(x:f32, z:f32) -> vec2f { return vec2f(sU(x, z), sW(x, z)); }
fn shearAt(x:f32, z:f32) -> f32 { let d = prm.dx; return abs(sU(x, z + d) - sU(x, z - d))/(2.0*d) + abs(sW(x + d, z) - sW(x - d, z))/(2.0*d); }
`),
    // Dye comb (after Marey's smoke machine, in water as dye): S release points spread over the depth at x = xc, each
    // a ring of M particles; every emission resets slot n of every ring to its release point, so each
    // ring traced in slot order is a streakline. Particles that reach air, a solid or the ends stop.
    // CU: 0 dt, 1 emit now, 2 slot n, 3 xc, 4 S, 5 M, 6 emission count
    combStep: K([['u', 'f'], ['w', 'f'], ['f', 'f'], ['solid', 'u'], ['eta', 'f'], ['CB', 'f'], ['CU', 'U']], `let S = u32(spv(4u)); let Mm = u32(spv(5u)); if (c >= S*Mm) {return;}
      let s = c / Mm; let j = c % Mm; let o = 4u*c; let dt = spv(0u);
      var x = CB[o]; var z = CB[o+1u]; var age = CB[o+2u]; var cnt = CB[o+3u];
      if (spv(1u) > 0.5 && j == u32(spv(2u))) {
        let i = u32(clamp(spv(3u)/prm.dx, 0.0, f32(prm.nx) - 1.0));
        var kb = 0u; while (kb < prm.nz && solid[i + prm.nx*kb] != 0u) { kb++; }
        let zb = f32(kb)*prm.dx; let e = eta[i];
        if (e > zb + 3.0*prm.dx) { x = spv(3u); z = zb + prm.dx + (f32(s) + 0.5)/f32(S)*(e - zb - 2.0*prm.dx); age = 0.0; cnt = spv(6u); } else { age = -1.0; }
      } else if (age >= 0.0 && dt > 0.0) {
        let v1 = vel(x, z); let v2 = vel(x + 0.5*dt*v1.x, z + 0.5*dt*v1.y); x += dt*v2.x; z += dt*v2.y; age += dt;
        let L = f32(prm.nx)*prm.dx; let Hd = f32(prm.nz)*prm.dx;
        if (!(x > 0.0 && x < L && z > 0.0 && z < Hd)) { age = -1.0; } else if (solid[cellOf(x, z)] != 0u || fAt2(x, z) < 0.5) { age = -1.0; }
      }
      CB[o] = x; CB[o+1u] = z; CB[o+2u] = age; CB[o+3u] = cnt;`,
      SAMPLE + `fn cellOf(x:f32, z:f32) -> u32 { let i = u32(clamp(x/prm.dx, 0.0, f32(prm.nx) - 1.0)); let k = u32(clamp(z/prm.dx, 0.0, f32(prm.nz) - 1.0)); return i + prm.nx*k; }
fn fAt2(x:f32, z:f32) -> f32 { return f[cellOf(x, z)]; }
fn vel(x:f32, z:f32) -> vec2f { return vec2f(sU(x, z), sW(x, z)); }
`),
    // Bubble wire (the hydrogen-bubble technique): at each release every wire puts out a row of K
    // marks across the depth at once; the row is a timeline whose bending is the velocity profile.
    // WU: 0 dt, 1 release now, 2 slot n, 3 -, 4 wires, 5 R, 6 K, 7 -, 8..11 wire x
    wireStep: K([['u', 'f'], ['w', 'f'], ['f', 'f'], ['solid', 'u'], ['eta', 'f'], ['WB', 'f'], ['WU', 'U']], `let nW = u32(spv(4u)); let R = u32(spv(5u)); let Kk = u32(spv(6u)); if (c >= nW*R*Kk) {return;}
      let wi = c / (R*Kk); let r = (c / Kk) % R; let k = c % Kk; let o = 4u*c; let dt = spv(0u);
      var x = WB[o]; var z = WB[o+1u]; var age = WB[o+2u];
      if (spv(1u) > 0.5 && r == u32(spv(2u))) {
        let xw = spv(8u + wi); let i = u32(clamp(xw/prm.dx, 0.0, f32(prm.nx) - 1.0));
        var kb = 0u; while (kb < prm.nz && solid[i + prm.nx*kb] != 0u) { kb++; }
        let zb = f32(kb)*prm.dx; let e = eta[i];
        if (e > zb + 3.0*prm.dx) { x = xw; z = zb + 0.5*prm.dx + (f32(k) + 0.5)/f32(Kk)*(e - zb - 1.5*prm.dx); age = 0.0; } else { age = -1.0; }
      } else if (age >= 0.0 && dt > 0.0) {
        let v1 = vel(x, z); let v2 = vel(x + 0.5*dt*v1.x, z + 0.5*dt*v1.y); x += dt*v2.x; z += dt*v2.y; age += dt;
        let L = f32(prm.nx)*prm.dx; let Hd = f32(prm.nz)*prm.dx;
        if (!(x > 0.0 && x < L && z > 0.0 && z < Hd)) { age = -1.0; } else if (solid[cellOf(x, z)] != 0u || fAt2(x, z) < 0.5) { age = -1.0; }
      }
      WB[o] = x; WB[o+1u] = z; WB[o+2u] = age; WB[o+3u] = f32(r);`,
      SAMPLE + `fn cellOf(x:f32, z:f32) -> u32 { let i = u32(clamp(x/prm.dx, 0.0, f32(prm.nx) - 1.0)); let k = u32(clamp(z/prm.dx, 0.0, f32(prm.nz) - 1.0)); return i + prm.nx*k; }
fn fAt2(x:f32, z:f32) -> f32 { return f[cellOf(x, z)]; }
fn vel(x:f32, z:f32) -> vec2f { return vec2f(sU(x, z), sW(x, z)); }
`),
    // river (mode 0): the discharge q comes in over the wet depth at the inlet; the outlet passes
    // q plus a radiating correction toward the tailwater level (hout), so long waves leave.
    // wave (mode 1): piston paddle at x = 0, closed far end (the sponge takes the waves out).
    bcU: K([['u', 'f'], ['solid', 'u'], ['tb', 'f'], ['eta', 'f'], ['ks', 'f'], ['lam', 'f'], ['AU', 'f'], ['zU', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      let z = (f32(k) + 0.5)*prm.dx; let ramp = min(tb[0]*prm.om, 1.0);
      if (i == 0u) {
        if (solid[prm.nx*k] != 0u || AU[c] <= 0.0) { u[c] = 0.0; return; }
        // every face with any part below the inlet surface e carries q / (e - zin); fluxX takes the
        // wet fraction of each face (of its opening, where the bed cuts it), so exactly q dt comes in per step
        // the river comes in with the log-law profile of its depth and the inlet bed's roughness (a
        // conditioned inflow, as in a laboratory flume; a plug overstated the bed shear, and with it the
        // pickup, at the inlet), scaled so the faces' wet parts carry exactly q
        if (prm.mode < 0.5) {
          let e = max(eta[0], prm.zin + prm.dx);
          if (f32(k)*prm.dx >= e) { u[c] = 0.0; return; }
          var kb = 0u; while (kb < prm.nz && solid[prm.nx*kb] != 0u) { kb++; }
          var kw = select(0.0, ks[prm.nx*(kb - 1u)], kb > 0u); if (kb < prm.nz && ks[prm.nx*kb] > 0.0) { kw = ks[prm.nx*kb]; }   // a cut bed cell carries its own roughness
          var S = 0.0;
          for (var kk = kb; kk < prm.nz; kk++) {
            if (solid[prm.nx*kk] != 0u) { continue; }
            if (clamp((e - f32(kk)*prm.dx)/prm.dx, 0.0, 1.0) <= 0.0) { break; }
            let wf = clamp((e - f32(kk)*prm.dx)/prm.dx - zU[W*kk], 0.0, AU[W*kk]);
            let zr = (f32(kk) + zU[W*kk] + 0.5*min(wf, 1.0))*prm.dx - prm.zin;
            S += select(1.0, max(log(30.0*max(zr, 1e-4)/kw), 1.0), kw > 0.0)*wf*prm.dx;
          }
          let zr0 = (f32(k) + zU[c] + 0.5*min(clamp((e - f32(k)*prm.dx)/prm.dx - zU[c], 0.0, AU[c]), 1.0))*prm.dx - prm.zin;
          let shp = select(1.0, max(log(30.0*max(zr0, 1e-4)/kw), 1.0), kw > 0.0);
          u[c] = prm.q*ramp*shp/max(S, 1e-6);
        }
        else {
          // piston paddle; with absorption it also corrects by the level it sees at its face, so
          // waves coming back from the flume are absorbed instead of re-reflected
          let t = tb[0]; let rw = min(t*prm.om/12.566371, 1.0);
          let h = max(prm.hin - prm.zin, prm.dx);
          var up = 0.5*prm.S*prm.om*sin(prm.om*t)*rw;
          // second-order generation (2026-11-30): a sinusoidal piston also sheds a free second harmonic that
          // beats with the wave and breaks it early (12 cm, 2 s waves broke at H/h 0.45 on 1:40). The board adds
          // X2 sin(2 wt + 2 delta), X2 = H^2/(32 h) (3 cosh kh / sinh^3 kh - 2/m1), m1 = H/S (Madsen 1971 via
          // Jiao et al. 2025 Eqs. 16-18 and Altomare et al. 2021 Eqs. 42-43; valid for H L^2/h^3 < 8 pi^2/3);
          // here delta = -pi/2, so its velocity is -2 w X2 cos 2wt. The absorbing correction expects the
          // wave's bound second harmonic too (Stokes: -B cos 2wt, B = k a^2/4 cosh kh (2 + cosh 2kh)/sinh^3 kh)
          var e2 = 0.0;
          if (WM2 == 1u && prm.S > 0.0) {
            var k = prm.om*prm.om/prm.g; for (var it = 0; it < 30; it++) { k = prm.om*prm.om/(prm.g*tanh(k*h)); }
            let kh = k*h; let sh = sinh(kh); let ch = cosh(kh); let Hh = 2.0*prm.amp; let m1 = Hh/prm.S;
            let X2 = Hh*Hh/(32.0*h)*(3.0*ch/(sh*sh*sh) - 2.0/m1);
            up -= 2.0*prm.om*X2*cos(2.0*prm.om*t)*rw*rw;
            e2 = -(k*prm.amp*prm.amp/4.0)*ch*(2.0 + cosh(2.0*kh))/(sh*sh*sh)*cos(2.0*prm.om*t)*rw*rw;
          }
          if (prm.absorb > 0.5 && eta[0] > 0.0) {
            up -= sqrt(prm.g/h)*((eta[0] - tb[1]) - prm.amp*sin(prm.om*t)*rw - e2);
          }
          // the face is fixed, so a crest's wet depth would carry more in than a trough takes out
          // (a Stokes flux with no return, audit I3): scale by still depth over wet depth, so the
          // paddle moves u_p h of water and has a zero mean
          // wet depth as the inflow flux sees it: the water in the first column (fluxX takes each face's
          // share from that column's cells), so the paddle moves exactly u_p hs
          let hs = max(prm.hin - prm.zin, prm.dx); var hw = 0.0;
          for (var kk = 0u; kk < prm.nz; kk++) { if (solid[prm.nx*kk] == 0u) { hw += clamp(lam[prm.nx*kk] - zU[W*kk], 0.0, AU[W*kk])*prm.dx; } }
          hw = max(hw, prm.dx);
          u[c] = up*hs/hw;
        }
        return; }
      if (i == prm.nx) {
        if (solid[prm.nx-1u+prm.nx*k] != 0u || prm.mode > 0.5 || AU[c] <= 0.0) { u[c] = 0.0; return; }
        let e = max(eta[prm.nx-1u], prm.zout + prm.dx); let dT = max(prm.hout - prm.zout, prm.dx);
        let uo = max(prm.q*ramp/dT + sqrt(prm.g/dT)*(e - prm.hout), 0.0);
        if (z >= e) { u[c] = 0.0; return; }
        // out with the log-law profile of the outlet's depth and bed (a plug overstated the bed shear
        // and the pickup there, as at the inlet), with the same total outflow as a plug of uo
        let io = prm.nx - 1u; var kb = 0u; while (kb < prm.nz && solid[io + prm.nx*kb] != 0u) { kb++; }
        var kw = select(0.0, ks[io + prm.nx*(kb - 1u)], kb > 0u); if (kb < prm.nz && ks[io + prm.nx*kb] > 0.0) { kw = ks[io + prm.nx*kb]; }
        if (kw <= 0.0) { u[c] = uo; return; }
        var S = 0.0; var Wt = 0.0;
        for (var kk = kb; kk < prm.nz; kk++) {
          if (solid[io + prm.nx*kk] != 0u) { continue; }
          if (clamp((e - f32(kk)*prm.dx)/prm.dx, 0.0, 1.0) <= 0.0) { break; }
          let fo = prm.nx + W*kk; let wf = clamp((e - f32(kk)*prm.dx)/prm.dx - zU[fo], 0.0, AU[fo]);
          let zr = (f32(kk) + zU[fo] + 0.5*wf)*prm.dx - prm.zout;
          S += max(log(30.0*max(zr, 1e-4)/kw), 1.0)*wf*prm.dx; Wt += wf*prm.dx;
        }
        let wf0 = clamp((e - f32(k)*prm.dx)/prm.dx - zU[c], 0.0, AU[c]);
        let shp = max(log(30.0*max((f32(k) + zU[c] + 0.5*wf0)*prm.dx - prm.zout, 1e-4)/kw), 1.0);
        u[c] = uo*Wt*shp/max(S, 1e-6); return; }
      if (solid[i-1u+prm.nx*k] != 0u || solid[i+prm.nx*k] != 0u || AU[c] <= 0.0) { u[c] = 0.0; }`, 'override WM2: u32 = 1u;   // second-order paddle (0: linear)\n'),
    bcW: K([['w', 'f'], ['solid', 'u'], ['AW', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      if (k == 0u || k == prm.nz) { w[c] = 0.0; return; }
      if (solid[i+N*(k-1u)] != 0u || solid[i+N*k] != 0u || AW[c] <= 0.0) { w[c] = 0.0; }`),
    spongeU: K([['u', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} if (prm.mode < 0.5) {return;}
      let x = f32(c % W)*prm.dx; let L = f32(prm.nx)*prm.dx; if (x <= prm.sx0) {return;}
      let r = (x - prm.sx0)/max(L - prm.sx0, 1e-6); u[c] = u[c]/(1.0 + prm.srate*prm.dt*r*r);`),
    spongeW: K([['w', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} if (prm.mode < 0.5) {return;}
      let x = (f32(c % N) + 0.5)*prm.dx; let L = f32(prm.nx)*prm.dx; if (x <= prm.sx0) {return;}
      let r = (x - prm.sx0)/max(L - prm.sx0, 1e-6); w[c] = w[c]/(1.0 + prm.srate*prm.dt*r*r);`),
    rhs: K([['typ', 'u'], ['u', 'f'], ['w', 'f'], ['r', 'f'], ['p', 'f'], ['BU', 'f'], ['BW', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx; let W = prm.nx+1u; let N = prm.nx;
      p[c] = 0.0;
      if (typ[c] != 1u) { r[c] = 0.0; return; }
      let a = i+W*k; let b = i+N*k;
      let div = (BU[a+1u]*u[a+1u] - BU[a]*u[a] + BW[b+N]*w[b+N] - BW[b]*w[b]) / prm.dx;
      r[c] = -div*prm.dx*prm.dx/prm.dt;`),
    applyA: K([['typ', 'u'], ['X', 'f'], ['q', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u) { q[c] = 0.0; return; } var s = 0.0; let d = nbr(c, i, k, &s); q[c] = d*X[c] - s;`, NB),
    applyA0: K([['typ', 'u'], ['X', 'f'], ['q', 'f'], ['F', 'f'], ['BU', 'f'], ['BW', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u) { q[c] = 0.0; return; } var s = 0.0; let d = nbr(c, i, k, &s); q[c] = d*X[c] - s;`, NBG),
    rbgs0: K([['typ', 'u'], ['X', 'f'], ['b', 'f'], ['F', 'f'], ['BU', 'f'], ['BW', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u || ((i + k) & 1u) != COLOR) { return; }
      var s = 0.0; let d = nbr(c, i, k, &s); if (d > 0.0) { X[c] = (b[c] + s)/d; }`, 'override COLOR: u32;\n' + NBG),
    resid0: K([['typ', 'u'], ['X', 'f'], ['b', 'f'], ['r', 'f'], ['F', 'f'], ['BU', 'f'], ['BW', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u) { r[c] = 0.0; return; } var s = 0.0; let d = nbr(c, i, k, &s); r[c] = b[c] - (d*X[c] - s);`, NBG),
    rbgs: K([['typ', 'u'], ['X', 'f'], ['b', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u || ((i + k) & 1u) != COLOR) { return; }
      var s = 0.0; let d = nbr(c, i, k, &s); if (d > 0.0) { X[c] = (b[c] + s)/d; }`, 'override COLOR: u32;\n' + NB),
    resid: K([['typ', 'u'], ['X', 'f'], ['b', 'f'], ['r', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (typ[c] != 1u) { r[c] = 0.0; return; } var s = 0.0; let d = nbr(c, i, k, &s); r[c] = b[c] - (d*X[c] - s);`, NB),
    coarsen: K([['tf', 'u'], ['tc', 'u']], `if (c >= prm.cnx*prm.cnz) {return;} let i = c % prm.cnx; let k = c / prm.cnx;
      var air = 0u; var liq = 0u;
      for (var dk = 0u; dk < 2u; dk++) { for (var di = 0u; di < 2u; di++) {
        let fi = 2u*i + di; let fk = 2u*k + dk; if (fi >= prm.nx || fk >= prm.nz) { continue; }
        let t = tf[fi + prm.nx*fk]; if (t == 2u) { air++; } else if (t == 1u) { liq++; } } }
      tc[c] = select(select(0u, 1u, liq > 0u), 2u, air > 0u);`),
    restrict: K([['tf', 'u'], ['rf', 'f'], ['tc', 'u'], ['bc', 'f']], `if (c >= prm.cnx*prm.cnz) {return;} let i = c % prm.cnx; let k = c / prm.cnx;
      if (tc[c] != 1u) { bc[c] = 0.0; return; }
      var s = 0.0;
      for (var dk = 0u; dk < 2u; dk++) { for (var di = 0u; di < 2u; di++) {
        let fi = 2u*i + di; let fk = 2u*k + dk; if (fi >= prm.nx || fk >= prm.nz) { continue; }
        let fc = fi + prm.nx*fk; if (tf[fc] == 1u) { s += rf[fc]; } } }
      bc[c] = s;`),
    prolong: K([['tf', 'u'], ['xf', 'f'], ['tc', 'u'], ['xc', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx;
      if (tf[c] != 1u) { return; } let cc = (i >> 1u) + prm.cnx*(k >> 1u); if (tc[cc] == 1u) { xf[c] += xc[cc]; }`),
    dot: K([['a', 'f'], ['b', 'f'], ['part', 'f']], `let n = prm.nx*prm.nz; var v = 0.0; if (c < n) { v = a[c]*b[c]; } sh[lid.x] = v; workgroupBarrier();
      for (var s = 128u; s > 0u; s >>= 1u) { if (lid.x < s) { sh[lid.x] += sh[lid.x+s]; } workgroupBarrier(); }
      if (lid.x == 0u) { part[wid.x] = sh[0]; }`, 'var<workgroup> sh: array<f32,256>;', 256),
    // OP 0: sum of a, OP 1: max of a
    red: K([['a', 'f'], ['part', 'f']], `let n = prm.nx*prm.nz; var v = 0.0; if (c < n) { v = a[c]; } sh[lid.x] = v; workgroupBarrier();
      for (var s = 128u; s > 0u; s >>= 1u) { if (lid.x < s) { if (OP == 0u) { sh[lid.x] += sh[lid.x+s]; } else { sh[lid.x] = max(sh[lid.x], sh[lid.x+s]); } } workgroupBarrier(); }
      if (lid.x == 0u) { part[wid.x] = sh[0]; }`, 'override OP: u32;\nvar<workgroup> sh: array<f32,256>;', 256),
    fin: K([['part', 'f'], ['scal', 'f']], `let np = (prm.nx*prm.nz + 255u)/256u; var v = 0.0;
      for (var j = lid.x; j < np; j += 256u) { if (OP == 0u) { v += part[j]; } else { v = max(v, part[j]); } } sh[lid.x] = v; workgroupBarrier();
      for (var s = 128u; s > 0u; s >>= 1u) { if (lid.x < s) { if (OP == 0u) { sh[lid.x] += sh[lid.x+s]; } else { sh[lid.x] = max(sh[lid.x], sh[lid.x+s]); } } workgroupBarrier(); }
      if (lid.x == 0u) { scal[SLOT] = sh[0]; }`, 'override SLOT: u32;\noverride OP: u32;\nvar<workgroup> sh: array<f32,256>;', 256),
    speed: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['o', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx; let W = prm.nx+1u;
      if (typ[c] != 1u) { o[c] = 0.0; return; }
      o[c] = max(max(abs(u[i+W*k]), abs(u[i+1u+W*k])), max(abs(w[i+prm.nx*k]), abs(w[i+prm.nx*(k+1u)])));`),
    alpha: K([['scal', 'f']], `if (c == 0u) { scal[2] = select(0.0, scal[0]/scal[1], abs(scal[1]) > 1e-30); }`),
    beta: K([['scal', 'f']], `if (c == 0u) { scal[3] = select(0.0, scal[4]/scal[0], abs(scal[0]) > 1e-30); scal[0] = scal[4]; }`),
    updPR: K([['p', 'f'], ['r', 'f'], ['s', 'f'], ['q', 'f'], ['scal', 'f']], `if (c >= prm.nx*prm.nz) {return;} let a = scal[2]; p[c] += a*s[c]; r[c] -= a*q[c];`),
    updS: K([['s', 'f'], ['z', 'f'], ['scal', 'f']], `if (c >= prm.nx*prm.nz) {return;} s[c] = z[c] + scal[3]*s[c];`),
    projU: K([['typ', 'u'], ['p', 'f'], ['u', 'f'], ['F', 'f'], ['BU', 'f'], ['CU', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W;
      if (i == 0u || i == prm.nx) { return; } let cl = i-1u+prm.nx*k; let cr = i+prm.nx*k; let l = typ[cl]; let r = typ[cr];
      if (l == 0u || r == 0u || (l != 1u && r != 1u)) { return; }
      if (CU[c] <= 0.0) { u[c] = 0.0; return; }      // closed for this step (see apU)
      var th = 1.0; if (l == 2u || r == 2u) { th = clamp(F[cl] + F[cr] - 0.5, 0.1, 1.0); }
      u[c] = BU[c]*(u[c] - prm.dt/prm.dx*(p[cr] - p[cl])/th);`),
    projW: K([['typ', 'u'], ['p', 'f'], ['w', 'f'], ['F', 'f'], ['BW', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      if (k == 0u || k == prm.nz) { return; } let cb = i+N*(k-1u); let ct = i+N*k; let b = typ[cb]; let t = typ[ct];
      if (b == 0u || t == 0u || (b != 1u && t != 1u)) { return; }
      var th = 1.0; if (b == 2u || t == 2u) { th = clamp(F[cb] + F[ct] - 0.5, 0.1, 1.0); }
      w[c] = BW[c]*(w[c] - prm.dt/prm.dx*(p[ct] - p[cb])/th);`),
    // Water fluxes through the faces, as volumes in units of a whole cell. In cut cells f is the water's
    // share of the open volume, so: a face passes only through its opening (a side face only the wet
    // part of the opening: water below a bed's lip stays, zU), the flux never exceeds what the donor
    // holds or what a nearly dry cut cell has room for, and the update divides by the open volume.
    fluxX: K([['f', 'f'], ['u', 'f'], ['fl', 'f'], ['eta', 'f'], ['AU', 'f'], ['zU', 'f'], ['lam', 'f'], ['th', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = i32(c % W); let k = i32(c / W);
      let vel = u[c]; if (vel == 0.0) { fl[c] = 0.0; return; } let s = abs(vel)*prm.dt/prm.dx;
      let di = select(i, i - 1, vel > 0.0);
      if (di < 0 && prm.mode < 0.5) {      // river inflow: the wet part of this face's opening, below the inlet surface
        let e = max(eta[0], prm.zin + prm.dx);
        fl[c] = s*clamp((e - f32(k)*prm.dx)/prm.dx - zU[c], 0.0, AU[c]); return; }
      if (di < 0 || di >= i32(prm.nx)) {   // the paddle's face and the outlet: the end cell's level against the opening
        let ec = u32(clamp(di, 0, i32(prm.nx) - 1)) + prm.nx*u32(k);
        fl[c] = sign(vel)*s*clamp(select(lam[ec], f[ec], th[ec] >= 1.0) - zU[c], 0.0, AU[c]); return; }
      let dc = u32(di) + prm.nx*u32(k); let ri = select(i - 1, i, vel > 0.0);      // the receiver; outside the flume at an end face
      var v = flux1(di, k, vel, s, 0u);
      let a = AU[c]; let td = th[dc];
      if (a < 1.0 || td < 1.0) {
        // the wet height at the face: from the water's own line in a whole donor, the level in a cut one
        let hw = select(v/s, lam[dc], td < 1.0);
        v = min(s*clamp(hw - zU[c], 0.0, a), td*f[dc]);
      }
      if (ri >= 0 && ri < i32(prm.nx)) { let rc = u32(ri) + prm.nx*u32(k); let tr = th[rc]; if (tr < 1.0 && f[rc] <= 0.5) { v = min(v, tr*(1.0 - f[rc])); } }
      fl[c] = sign(vel)*v;`, PLIC),
    fluxZ: K([['f', 'f'], ['w', 'f'], ['fl', 'f'], ['AW', 'f'], ['th', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = i32(c % N); let k = i32(c / N);
      let vel = w[c]; if (vel == 0.0) { fl[c] = 0.0; return; } let s = abs(vel)*prm.dt/prm.dx;
      let dk = select(k, k - 1, vel > 0.0); let rk = select(k - 1, k, vel > 0.0);
      if (dk < 0 || dk >= i32(prm.nz)) { fl[c] = 0.0; return; }
      let dc = u32(i) + N*u32(dk);
      let a = AW[c]; let td = th[dc];
      var v = 0.0;
      if (a < 1.0 || td < 1.0) {
        // what leaves is a share of the donor's open volume: the water's line is cut in that measure, so the
        // air layer on top of a cut cell's water is as thin as it really is
        if (td > 0.0) { let sd = min(a*s/td, 1.0); v = min(td*flux1(i, dk, vel, sd, 1u), td*f[dc]); }
      } else { v = flux1(i, dk, vel, s, 1u); }
      if (rk >= 0 && rk < i32(prm.nz)) { let rc = u32(i) + N*u32(rk); let tr = th[rc]; if (tr < 1.0 && f[rc] <= 0.5) { v = min(v, tr*(1.0 - f[rc])); } }
      fl[c] = sign(vel)*v;`, PLIC),
    // the dilation term (Weymouth-Yue) keeps full cells full while the sweeps are split; it belongs to
    // cells that are water in the pressure solve (their aperture-weighted divergence is zero) and more
    // than half full
    updX: K([['f', 'f'], ['f0', 'f'], ['u', 'f'], ['fl', 'f'], ['typ', 'u'], ['th', 'f'], ['AU', 'f']], `if (c >= prm.nx*prm.nz) {return;} let t = th[c]; if (typ[c] == 0u || t <= 0.0) {return;}
      let i = c % prm.nx; let k = c / prm.nx; let W = prm.nx+1u; let a = i + W*k;
      let cc = select(0.0, 1.0, f0[c] > 0.5 && typ[c] == 1u);
      var v = f[c] - (fl[a+1u] - fl[a])/t + cc*(AU[a+1u]*u[a+1u] - AU[a]*u[a])*prm.dt/prm.dx/t;
      if (v < 1e-6) { v = 0.0; } if (v > 1.0 - 1e-6) { v = 1.0; } f[c] = v;`),
    updZ: K([['f', 'f'], ['f0', 'f'], ['w', 'f'], ['fl', 'f'], ['typ', 'u'], ['th', 'f'], ['AW', 'f']], `if (c >= prm.nx*prm.nz) {return;} let t = th[c]; if (typ[c] == 0u || t <= 0.0) {return;}
      let N = prm.nx;
      let cc = select(0.0, 1.0, f0[c] > 0.5 && typ[c] == 1u);
      var v = f[c] - (fl[c+N] - fl[c])/t + cc*(AW[c+N]*w[c+N] - AW[c]*w[c])*prm.dt/prm.dx/t;
      if (v < 1e-6) { v = 0.0; } if (v > 1.0 - 1e-6) { v = 1.0; } f[c] = v;`),
    // water volume per cell (f x open volume), for the volume readout
    wvol: K([['f', 'f'], ['th', 'f'], ['o', 'f']], `if (c >= prm.nx*prm.nz) {return;} o[c] = f[c]*th[c];`),
    // the cells' apertures packed for the tracer kernels: left face, bottom face, open volume, right face
    packG: K([['AU', 'f'], ['AW', 'f'], ['th', 'f'], ['cg', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx; let W = prm.nx+1u;
      cg[4u*c] = AU[i+W*k]; cg[4u*c+1u] = AW[c]; cg[4u*c+2u] = th[c]; cg[4u*c+3u] = AU[i+1u+W*k];`),
    // the connected surface: up from the bed through water (and overhanging solids), stepping over air
    // pockets of up to two cells (an aerated roller still counts) but not over spray thrown higher
    surface: K([['f', 'f'], ['solid', 'u'], ['eta', 'f'], ['lam', 'f'], ['th', 'f']], `if (c >= prm.nx) {return;} let i = c; let N = prm.nx; let nz = i32(prm.nz);
      var k = 0; while (k < nz && solid[i + N*u32(k)] != 0u) { k++; }
      var top = -1;
      loop {
        if (k >= nz) { break; }
        let q = i + N*u32(k);
        if (solid[q] != 0u) { k++; continue; }
        if (lam[q] > 0.5) { top = k; k++; continue; }
        var more = false;
        for (var j = 1; j <= 2; j++) { if (k + j < nz) { let qj = i + N*u32(k + j); if (solid[qj] == 0u && lam[qj] > 0.5) { more = true; } } }
        if (more) { k++; continue; }
        break;
      }
      if (top < 0) { eta[i] = -1.0; return; }
      // the level in the top water cell, plus the water in the cell above it (as a thickness)
      var above = 0.0; if (top + 1 < nz && solid[i + N*u32(top + 1)] == 0u) { above = f[i + N*u32(top + 1)]*th[i + N*u32(top + 1)]; }
      eta[i] = (f32(top) + lam[i + N*u32(top)] + above)*prm.dx;`),
    // the model clock, and (waves) the running mean level at the paddle over about three periods, so
    // the absorbing paddle absorbs the waves and leaves the mean level (set-down) alone
    tick: K([['tb', 'f'], ['eta', 'f']], `if (c == 0u) { tb[0] += prm.dt;
      if (prm.mode > 0.5 && eta[0] > 0.0) { let Tm = 3.0*6.2831853/max(prm.om, 1e-3); tb[1] += (eta[0] - tb[1])*min(prm.dt/Tm, 1.0); } }`),
    // per column, for the measured section: discharge q (m2/s), water depth h (water volume per unit
    // width, so air pockets and overhangs count right) and the surface eta
    colQ: K([['u', 'f'], ['f', 'f'], ['solid', 'u'], ['eta', 'f'], ['egl', 'f'], ['AU', 'f'], ['th', 'f']], `if (c >= prm.nx) {return;} let i = c; let N = prm.nx; let W = prm.nx + 1u;
      var q = 0.0; var h = 0.0; var q3 = 0.0;
      for (var k = 0u; k < prm.nz; k++) { let cl = i + N*k; if (solid[cl] != 0u) { continue; } let fw = clamp(f[cl], 0.0, 1.0);
        let uc = 0.5*(AU[i + W*k]*u[i + W*k] + AU[i + 1u + W*k]*u[i + 1u + W*k]);
        q += uc*fw*prm.dx; h += fw*th[cl]*prm.dx; q3 += uc*uc*uc*fw*prm.dx; }
      egl[3u*i] = q; egl[3u*i + 1u] = h; egl[3u*i + 2u] = eta[i];
      // the kinetic-energy coefficient alpha = h^2 int u^3 dz / (int u dz)^3 (1 for a uniform profile),
      // after the three values per column
      var al = 1.0; if (abs(q) > 1e-5 && h > 0.0) { al = clamp(h*h*q3/(q*q*q), 1.0, 2.5); }
      egl[3u*prm.nx + i] = al;`),
    // Smagorinsky eddy viscosity per wet cell, capped for explicit stability
    nut: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['nt', 'f']], `if (c >= prm.nx*prm.nz) {return;} let i = c % prm.nx; let k = c / prm.nx; let W = prm.nx+1u; let N = prm.nx;
      if (typ[c] != 1u) { nt[c] = 0.0; return; }
      let dx = prm.dx;
      let dudx = (u[i+1u+W*k] - u[i+W*k])/dx; let dwdz = (w[i+N*(k+1u)] - w[i+N*k])/dx;
      let kd = select(k, k - 1u, k > 0u); let ku = min(k + 1u, prm.nz - 1u);
      let id = select(i, i - 1u, i > 0u); let iu = min(i + 1u, prm.nx - 1u);
      let ucu = 0.5*(u[i+W*ku] + u[i+1u+W*ku]); let ucd = 0.5*(u[i+W*kd] + u[i+1u+W*kd]);
      let wcr = 0.5*(w[iu+N*k] + w[iu+N*(k+1u)]); let wcl = 0.5*(w[id+N*k] + w[id+N*(k+1u)]);
      let dudz = (ucu - ucd)/(f32(ku - kd)*dx + 1e-9); let dwdx = (wcr - wcl)/(f32(iu - id)*dx + 1e-9);
      let S = sqrt(2.0*dudx*dudx + 2.0*dwdz*dwdz + (dudz + dwdx)*(dudz + dwdx));
      // a 2D roller keeps the eddy energy a 3D one sends down the cascade: within two cells of air (the
      // roller, a breaking crest) the constant is CS_ROLL; beds and walls keep prm.cs (stage 9, 2026-11-29)
      var cs = prm.cs; if (prm.cs > 0.0) { var nearAir = false;
        for (var dk = -2; dk <= 2; dk++) { for (var di = -2; di <= 2; di++) { let ii = i32(i) + di; let kk = i32(k) + dk;
          if (ii >= 0 && kk >= 0 && ii < i32(prm.nx) && kk < i32(prm.nz) && typ[u32(ii) + N*u32(kk)] == 2u) { nearAir = true; } } }
        if (nearAir) { cs = CS_ROLL; } }
      nt[c] = min(cs*cs*dx*dx*S, 0.2*dx*dx/prm.dt);`, 'override CS_ROLL: f32 = 0.17;\n'),
    // ── k-omega turbulence (stage 10, 2026-11-30; on with M.komega) ──
    // Larsen & Fuhrman 2018 (J. Fluid Mech. 853, read at the source): Wilcox (2006) k-omega with the stress
    // limiter (2.34) and their stabilising limiter (2.35), buoyancy production (2.7), constants alpha 0.52,
    // beta 0.0708 (2D), beta* 0.09, sigma 0.5, sigma* 0.6, sigma_do 0.125, alpha_b* 1.36, lambda1 0.2,
    // lambda2 0.05. In 2D the roller's eddies cannot break up across the width, so Smagorinsky left it far too
    // lively (research/fix-stage9); a RANS closure models that turbulence instead of resolving it.
    // kw: transport of k and omega (upwind advection, explicit diffusion, decay implicit); kwWall: log-law
    // values in the first cell at the bed and walls; kwNut: nu_T = k / omega-tilde into nt.
    kw: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['tk', 'f'], ['tw', 'f'], ['tk2', 'f'], ['tw2', 'f'], ['f', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let i = c % N; let k = c / N; let dx = prm.dx;
      if (typ[c] != 1u) { tk2[c] = KW_K0; tw2[c] = KW_W0; return; }
      let kc = tk[c]; let wc = tw[c];
      let uc = 0.5*(u[i+W*k] + u[i+1u+W*k]); let wv = 0.5*(w[i+N*k] + w[i+N*(k+1u)]);
      let g = grads(i, k); let p0 = g.x; let pO = g.y;
      // buoyancy: the water fraction's vertical gradient (rho_w f + rho_a (1 - f)); N^2 = -(g/rho) d rho/dz
      let fd = select(f[c], f[c-N], k > 0u); let fu = select(f[c], f[c+N], k + 1u < prm.nz);
      let rho = 1000.0*f[c] + 1.2*(1.0 - f[c]); let N2 = -prm.g/max(rho, 1.2)*998.8*(fu - fd)/(f32(select(1u, 2u, k > 0u && k + 1u < prm.nz))*dx);
      let pb = KW_AB*N2;
      let wtt = max(wc, KW_L1*sqrt(max(p0 - pb, 0.0)/0.09));
      let wt = max(max(wtt, KW_L2*(0.0708/(0.09*0.52))*(p0/(pO + 1e-12))*wc), KW_W0);
      let nuT = kc/wt;
      // upwind advection and diffusion with face eddy viscosities; neighbours that are not water give no flux
      var advK = 0.0; var advW = 0.0; var difK = 0.0; var difW = 0.0; var dkdx = 0.0; var dkdz = 0.0; var dwdx = 0.0; var dwdz = 0.0;
      for (var q = 0u; q < 4u; q++) {
        var ok = false; var cn = c; var vel = 0.0; var sgn = 1.0;
        if (q == 0u && i > 0u) { cn = c - 1u; vel = u[i+W*k]; sgn = -1.0; ok = true; }
        if (q == 1u && i + 1u < N) { cn = c + 1u; vel = u[i+1u+W*k]; ok = true; }
        if (q == 2u && k > 0u) { cn = c - N; vel = w[i+N*k]; sgn = -1.0; ok = true; }
        if (q == 3u && k + 1u < prm.nz) { cn = c + N; vel = w[i+N*(k+1u)]; ok = true; }
        // the river's inlet: what comes in carries the first column's turbulence (zero gradient; with none it
        // came in laminar and the flume never reached a developed flow, 2026-11-30)
        if (q == 0u && i == 0u && prm.mode < 0.5) { let vi = -u[W*k]; if (vi < 0.0) { advK += vi*kc; advW += vi*wc; } continue; }
        if (!ok || typ[cn] != 1u) { continue; }
        let kn = tk[cn]; let wn = tw[cn]; let vo = vel*sgn;          // outward velocity through this face
        advK += select(vo*kc, vo*kn, vo < 0.0); advW += select(vo*wc, vo*wn, vo < 0.0);
        let nf = 0.5*(nuT + tk[cn]/max(tw[cn], 1e-9));
        difK += (prm.nu + 0.6*nf)*(kn - kc); difW += (prm.nu + 0.5*nf)*(wn - wc);
        if (q < 2u) { dkdx += 0.5*sgn*(kn - kc); dwdx += 0.5*sgn*(wn - wc); } else { dkdz += 0.5*sgn*(kn - kc); dwdz += 0.5*sgn*(wn - wc); }
      }
      let cap = 0.2*dx*dx/prm.dt;
      difK = difK*min(1.0, cap/max(prm.nu + 0.6*nuT, 1e-12)); difW = difW*min(1.0, cap/max(prm.nu + 0.5*nuT, 1e-12));
      let cross = dkdx*dwdx + dkdz*dwdz;
      let sd = select(0.0, 0.125, cross > 0.0)*cross/(dx*dx)/max(wc, 1e-9);
      let Pk = (p0 - pb)*nuT; let Pw = 0.52*(wc/max(wtt, KW_W0))*p0;
      let kn2 = (kc + prm.dt*(Pk + (difK - advK*dx)/(dx*dx)))/(1.0 + prm.dt*0.09*wc);
      let wn2 = (wc + prm.dt*(Pw + sd + (difW - advW*dx)/(dx*dx)))/(1.0 + prm.dt*0.0708*wc);
      tk2[c] = max(kn2, KW_K0); tw2[c] = max(wn2, KW_W0);`, KWC + KWG),
    kwWall: K([['typ', 'u'], ['tk', 'f'], ['tw', 'f'], ['usw', 'f'], ['u', 'f'], ['w', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let i = c % N; let k = c / N; let dx = prm.dx;
      if (typ[c] != 1u) { return; }
      let bed = k > 0u && typ[c-N] == 0u; let side = (i > 0u && typ[c-1u] == 0u) || (i + 1u < N && typ[c+1u] == 0u) || (k + 1u < prm.nz && typ[c+N] == 0u);
      if (!bed && !side) { return; }
      var us = 0.0; var y = 0.5*dx;
      if (bed) { us = usw[3u*i]; y = max((f32(k) + 0.5)*dx - usw[3u*i + 1u], 0.25*dx); }
      if (!bed || us <= 0.0) { let uc = 0.5*(u[i+W*k] + u[i+1u+W*k]); let wv = 0.5*(w[i+N*k] + w[i+N*(k+1u)]); us = 0.41*length(vec2f(uc, wv))/log(max(30.0*y/0.0005, 2.0)); }
      // log-law values: k = u*^2 / sqrt(beta*), omega = u* / (sqrt(beta*) kappa y)
      tk[c] = max(us*us/0.3, KW_K0); tw[c] = max(us/(0.3*0.41*y), KW_W0);`, KWC),
    kwNut: K([['u', 'f'], ['w', 'f'], ['typ', 'u'], ['tk', 'f'], ['tw', 'f'], ['f', 'f'], ['nt', 'f']], `if (c >= prm.nx*prm.nz) {return;}
      let N = prm.nx; let i = c % N; let k = c / N; let dx = prm.dx;
      if (typ[c] != 1u) { nt[c] = 0.0; return; }
      let g = grads(i, k); let p0 = g.x; let pO = g.y; let wc = tw[c];
      let fd = select(f[c], f[c-N], k > 0u); let fu = select(f[c], f[c+N], k + 1u < prm.nz);
      let rho = 1000.0*f[c] + 1.2*(1.0 - f[c]); let N2 = -prm.g/max(rho, 1.2)*998.8*(fu - fd)/(f32(select(1u, 2u, k > 0u && k + 1u < prm.nz))*dx);
      let wtt = max(wc, KW_L1*sqrt(max(p0 - KW_AB*N2, 0.0)/0.09));
      let wt = max(max(wtt, KW_L2*(0.0708/(0.09*0.52))*(p0/(pO + 1e-12))*wc), KW_W0);
      nt[c] = min(tk[c]/wt, 0.2*dx*dx/prm.dt);`, KWC + KWG),
    wallUst: K([['u', 'f'], ['f', 'f'], ['solid', 'u'], ['ks', 'f'], ['eta', 'f'], ['usw', 'f'], ['w', 'f'], ['th', 'f']], `let i = c; if (i >= prm.nx) {return;}
      let N = prm.nx; let W = prm.nx + 1u; let dx = prm.dx;
      var kb = 0u; while (kb < prm.nz && solid[i + N*kb] != 0u) { kb++; }
      // a cut first cell holds the bed inside it: the bed is at the bottom of its open part
      var tb = 1.0; if (kb < prm.nz) { tb = th[i + N*kb]; } let isCut = tb < 1.0;
      var us = 0.0; let zb = (f32(kb) + 1.0 - tb)*dx; let h = max(eta[i] - zb, dx);
      if ((kb > 0u || isCut) && kb < prm.nz && f[i + N*kb] > 0.5 && prm.mode < 0.5) {
        var kw = 0.0; if (isCut) { kw = ks[i + N*kb]; } else { kw = ks[i + N*(kb - 1u)]; }
        if (kw > 0.0) {
          if (!isCut) { us = 0.41*abs(0.5*(u[i + W*kb] + u[i + 1u + W*kb]))/max(log(15.0*dx/kw), 2.0); }
          else {
            // the log law at the middle of the open part, or at the cell above when less than half the cell is open
            var kr = kb; var y = 0.5*tb*dx;
            if (tb < 0.5 && kb + 1u < prm.nz && solid[i + N*(kb + 1u)] == 0u && f[i + N*(kb + 1u)] > 0.5) { kr = kb + 1u; y = (tb + 0.5)*dx; }
            us = 0.41*abs(0.5*(u[i + W*kr] + u[i + 1u + W*kr]))/max(log(30.0*y/kw), 2.0);
          }
        }
        // shield: where the flow resolves its own eddies (vertical motion well above u*), the modelled
        // depth-scale mixing steps back
        var wm = 0.0; for (var k = kb; k < prm.nz; k++) { if (f[i + N*k] > 0.5) { wm = max(wm, abs(0.5*(w[i + N*k] + w[i + N*(k + 1u)]))); } }
        let r = wm/(3.0*us + 1e-3); us = us/(1.0 + r*r);
      }
      let old = usw[3u*i]; let tau = clamp(h/max(old, 1e-3), 0.2, 10.0);
      usw[3u*i] = old + (us - old)*min(prm.dt/tau, 1.0); usw[3u*i + 1u] = zb; usw[3u*i + 2u] = h;`),
    // viscous + eddy diffusion of u (walls are handled by the wall-friction kernels, not here)
    // Cut cells: what diffuses between two velocity cells passes through the opening between them, over
    // the distance between the middles of their open parts, and changes each by its own open volume
    // (never faster than a sliver can take in one step). Between a cut cell on the bed and the cell above
    // it the depth-scale mixing uses the log law's own resistance, ln(y2/y1)/(kappa u*), so the velocity
    // above a cut bed sits on the same log profile wherever the bed crosses its cell. Whole cells: as before.
    diffU: K([['u', 'f'], ['typ', 'u'], ['nt', 'f'], ['o', 'f'], ['usw', 'f'], ['AU', 'f'], ['AW', 'f'], ['th', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W; let N = prm.nx;
      if (i == 0u || i == prm.nx) { o[c] = u[c]; return; }
      let cl = i-1u+N*k; let cr = i+N*k; let l = typ[cl]; let r = typ[cr];
      if (l == 0u || r == 0u || (l != 1u && r != 1u)) { o[c] = u[c]; return; }
      let nu = prm.nu + 0.5*(nt[cl] + nt[cr]);
      var lap = 0.0; let uc = u[c];
      let kcap = 0.2*prm.dx*prm.dx/prm.dt; let tu = 0.5*(th[cl] + th[cr]); let gmax = max(kcap/nu, 1.0);
      // a neighbour face that is closed (a cut cell's wall) is left out like a solid cell's
      if (i > 1u && typ[i-2u+N*k] != 0u && AU[c-1u] > 0.0 && !(FS0 == 1u && typ[i-2u+N*k] != 1u && l != 1u)) { let tn = 0.5*(th[cl-1u] + th[cl]); lap += fu(nu, nt[cl-1u], nt[cl])*min(0.5*(AU[c-1u] + AU[c]), gmax*min(tu, tn))*(u[c-1u] - uc); }
      if (i < prm.nx-1u && typ[i+1u+N*k] != 0u && AU[c+1u] > 0.0 && !(FS0 == 1u && typ[i+1u+N*k] != 1u && r != 1u)) { let tn = 0.5*(th[cr] + th[cr+1u]); lap += fu(nu, nt[cr], nt[cr+1u])*min(0.5*(AU[c] + AU[c+1u]), gmax*min(tu, tn))*(u[c+1u] - uc); }
      var ext = 0.0;
      if (k > 0u && typ[cl-N] != 0u && typ[cr-N] != 0u && AU[c-W] > 0.0 && !(FS0 == 1u && typ[cl-N] != 1u && typ[cr-N] != 1u)) {
        let tn = 0.5*(th[cl-N] + th[cr-N]); let a = 0.5*(AW[cl] + AW[cr]); let tm = min(tu, tn); let g = a/(0.5*(tu + tn)); let z = f32(k)*prm.dx;
        lap += fu(nu, nt[cl-N], nt[cr-N])*min(g, gmax*tm)*(u[c-W] - uc);
        var kk = 0.5*(kpar(i-1u, z) + kpar(i, z))*g;
        if (tn < 1.0) { kk = 0.5*(kq(i-1u, z) + kq(i, z))*a*prm.dx/log(2.0 + tu/tn); }
        ext += min(kk, kcap*tm)*(u[c-W] - uc); }
      if (k < prm.nz-1u && typ[cl+N] != 0u && typ[cr+N] != 0u && AU[c+W] > 0.0 && !(FS0 == 1u && typ[cl+N] != 1u && typ[cr+N] != 1u)) {
        let tn = 0.5*(th[cl+N] + th[cr+N]); let a = 0.5*(AW[cl+N] + AW[cr+N]); let tm = min(tu, tn); let g = a/(0.5*(tu + tn)); let z = f32(k+1u)*prm.dx;
        lap += fu(nu, nt[cl+N], nt[cr+N])*min(g, gmax*tm)*(u[c+W] - uc);
        var kk = 0.5*(kpar(i-1u, z) + kpar(i, z))*g;
        if (tu < 1.0) { kk = 0.5*(kq(i-1u, z) + kq(i, z))*a*prm.dx/log(2.0 + tn/tu); }
        ext += min(kk, kcap*tm)*(u[c+W] - uc); }
      o[c] = uc + prm.dt*(nu*lap + KPAR*ext)/(prm.dx*prm.dx)/tu;`, 'override KPAR: f32 = 1.0;\noverride FS0: u32 = 0u;   // 1 (k-omega): no eddy stress across the free surface, and the viscosity taken on each face\n' + FU + 'fn kpar(i:u32, z:f32) -> f32 { let h = usw[3u*i + 2u]; let zz = z - usw[3u*i + 1u]; if (zz <= 0.0 || zz >= h) { return 0.0; } return 0.41*usw[3u*i]*zz*(1.0 - zz/h); }\n// the same mixing without its height above the bed: kappa u* (1 - z/h)\nfn kq(i:u32, z:f32) -> f32 { let h = usw[3u*i + 2u]; let zz = z - usw[3u*i + 1u]; if (zz <= 0.0 || zz >= h) { return 0.0; } return 0.41*usw[3u*i]*(1.0 - zz/h); }\n'),
    diffW: K([['w', 'f'], ['typ', 'u'], ['nt', 'f'], ['o', 'f'], ['AW', 'f'], ['AU', 'f'], ['th', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N; let W = prm.nx+1u;
      if (k == 0u || k == prm.nz) { o[c] = w[c]; return; }
      let cb = i+N*(k-1u); let ct = i+N*k; let b = typ[cb]; let t = typ[ct];
      if (b == 0u || t == 0u || (b != 1u && t != 1u)) { o[c] = w[c]; return; }
      let nu = prm.nu + 0.5*(nt[cb] + nt[ct]);
      var lap = 0.0; let wc = w[c];
      let tw = 0.5*(th[cb] + th[ct]); let gmax = max(0.2*prm.dx*prm.dx/prm.dt/nu, 1.0);
      if (k > 1u && typ[cb-N] != 0u && AW[c-N] > 0.0 && !(FS0 == 1u && typ[cb-N] != 1u && b != 1u)) { let tn = 0.5*(th[cb-N] + th[cb]); lap += fu(nu, nt[cb-N], nt[cb])*min(0.5*(AW[c-N] + AW[c]), gmax*min(tw, tn))*(w[c-N] - wc); }
      if (k < prm.nz-1u && typ[ct+N] != 0u && AW[c+N] > 0.0 && !(FS0 == 1u && typ[ct+N] != 1u && t != 1u)) { let tn = 0.5*(th[ct] + th[ct+N]); lap += fu(nu, nt[ct], nt[ct+N])*min(0.5*(AW[c] + AW[c+N]), gmax*min(tw, tn))*(w[c+N] - wc); }
      if (i > 0u && typ[cb-1u] != 0u && typ[ct-1u] != 0u && AW[c-1u] > 0.0 && !(FS0 == 1u && typ[cb-1u] != 1u && typ[ct-1u] != 1u)) { let tn = 0.5*(th[cb-1u] + th[ct-1u]); lap += fu(nu, nt[cb-1u], nt[ct-1u])*min(0.5*(AU[i+W*(k-1u)] + AU[i+W*k]), gmax*min(tw, tn))*(w[c-1u] - wc); }
      if (i < N-1u && typ[cb+1u] != 0u && typ[ct+1u] != 0u && AW[c+1u] > 0.0 && !(FS0 == 1u && typ[cb+1u] != 1u && typ[ct+1u] != 1u)) { let tn = 0.5*(th[cb+1u] + th[ct+1u]); lap += fu(nu, nt[cb+1u], nt[ct+1u])*min(0.5*(AU[i+1u+W*(k-1u)] + AU[i+1u+W*k]), gmax*min(tw, tn))*(w[c+1u] - wc); }
      o[c] = wc + prm.dt*nu*lap/(prm.dx*prm.dx)/tw;`, 'override FS0: u32 = 0u;\n' + FU),
    // implicit drag: porous (Darcy-Forchheimer) and plants (cell arrays A, B per direction),
    // plus log-law friction on faces that run along a wall: u /= 1 + dt (A + B |u|)
    // A cut cell holds its piece of wall inside it: its friction goes by the wall's length in the velocity
    // cell over the cell's open volume, with the log law at the middle of the open part, and by how
    // much of the wall runs along the flow (a bed rubs on u, a side wall on w)
    dragU: K([['u', 'f'], ['solid', 'u'], ['dg', 'f'], ['ks', 'f'], ['BU', 'f'], ['pf', 'f'], ['th', 'f'], ['geo', 'f']], `let W = prm.nx+1u; if (c >= W*prm.nz) {return;} let i = c % W; let k = c / W; let N = prm.nx;
      BU[c] = 1.0;
      if (i == 0u || i == prm.nx) { return; }
      let l = i-1u+N*k; let r = i+N*k; if (solid[l] != 0u || solid[r] != 0u) { return; }
      let A = 0.5*(dg[2u*l] + dg[2u*r]); var B = 0.5*(dg[2u*l+1u]*pf[l] + dg[2u*r+1u]*pf[r]);
      var kw = 0.0;
      if (k > 0u) { let a = l - N; let b = r - N; if (solid[a] != 0u) { kw = max(kw, ks[a]); } if (solid[b] != 0u) { kw = max(kw, ks[b]); } }
      if (k < prm.nz-1u) { let a = l + N; let b = r + N; if (solid[a] != 0u) { kw = max(kw, ks[a]); } if (solid[b] != 0u) { kw = max(kw, ks[b]); } }
      let tl = th[l]; let tr = th[r];
      if (tl < 1.0 || tr < 1.0) {
        var lw = 0.0; var kc = 0.0;
        for (var j = 0u; j < 2u; j++) { let q = select(r, l, j == 0u); let t = select(tr, tl, j == 0u);
          if (t < 1.0) { let m1 = geo[4u*q]; let m2 = geo[4u*q+1u]; lw += 0.5*geo[4u*q+3u]*m2*m2/(m1*m1 + m2*m2); kc = max(kc, ks[q]); }
          else {
            if (k > 0u && solid[q - N] != 0u) { lw += 0.5; kc = max(kc, ks[q - N]); }
            if (k < prm.nz-1u && solid[q + N] != 0u) { lw += 0.5; kc = max(kc, ks[q + N]); }
          } }
        let tu = 0.5*(tl + tr);
        if (kc > 0.0 && lw > 0.0) { let cf = 0.41/max(log(15.0*tu*prm.dx/kc), 2.0); B += cf*cf*lw/(tu*prm.dx); }
      }
      else if (kw > 0.0) { let cf = 0.41/max(log(15.0*prm.dx/kw), 2.0); B += cf*cf/prm.dx; }
      BU[c] = 1.0/(1.0 + prm.dt*(A + B*abs(u[c])));`),
    dragW: K([['w', 'f'], ['solid', 'u'], ['dg', 'f'], ['ks', 'f'], ['BW', 'f'], ['th', 'f'], ['geo', 'f']], `let N = prm.nx; if (c >= N*(prm.nz+1u)) {return;} let i = c % N; let k = c / N;
      BW[c] = 1.0;
      if (k == 0u || k == prm.nz) { return; }
      let b = i+N*(k-1u); let t = i+N*k; if (solid[b] != 0u || solid[t] != 0u) { return; }
      // gravity goes in after diffusion and drag: diffusing the gravity increment next to a wall
      // would leave a rotational part the pressure solve cannot remove (spurious currents)
      let A = 0.5*(dg[2u*b] + dg[2u*t]); var B = 0.5*(dg[2u*b+1u] + dg[2u*t+1u]);
      var kw = 0.0;
      if (i > 0u) { if (solid[b-1u] != 0u) { kw = max(kw, ks[b-1u]); } if (solid[t-1u] != 0u) { kw = max(kw, ks[t-1u]); } }
      if (i < N-1u) { if (solid[b+1u] != 0u) { kw = max(kw, ks[b+1u]); } if (solid[t+1u] != 0u) { kw = max(kw, ks[t+1u]); } }
      let tb = th[b]; let tt = th[t];
      if (tb < 1.0 || tt < 1.0) {
        var lw = 0.0; var kc = 0.0;
        for (var j = 0u; j < 2u; j++) { let q = select(t, b, j == 0u); let tq = select(tt, tb, j == 0u);
          if (tq < 1.0) { let m1 = geo[4u*q]; let m2 = geo[4u*q+1u]; lw += 0.5*geo[4u*q+3u]*m1*m1/(m1*m1 + m2*m2); kc = max(kc, ks[q]); }
          else {
            if (i > 0u && solid[q - 1u] != 0u) { lw += 0.5; kc = max(kc, ks[q - 1u]); }
            if (i < N-1u && solid[q + 1u] != 0u) { lw += 0.5; kc = max(kc, ks[q + 1u]); }
          } }
        let tw = 0.5*(tb + tt);
        if (kc > 0.0 && lw > 0.0) { let cf = 0.41/max(log(15.0*tw*prm.dx/kc), 2.0); B += cf*cf*lw/(tw*prm.dx); }
      }
      else if (kw > 0.0) { let cf = 0.41/max(log(15.0*prm.dx/kw), 2.0); B += cf*cf/prm.dx; }
      BW[c] = 1.0/(1.0 + prm.dt*(A + B*abs(w[c])));
      w[c] = w[c] - prm.g*prm.dt;`),
  };

  // Water renderer: a full-screen triangle; each pixel finds its world point and samples f.
  const RENDER = `
struct V { x0:f32, z0:f32, s:f32, ve:f32, cw:f32, ch:f32, dx:f32, L:f32, nx:f32, nz:f32, mode:f32, H:f32, time:f32, umax:f32, depthRef:f32, pad:f32 };
@group(0) @binding(0) var<uniform> V0: V;
@group(0) @binding(1) var<storage, read> f: array<f32>;
@group(0) @binding(2) var<storage, read> solid: array<u32>;
@group(0) @binding(3) var<storage, read> u: array<f32>;
@group(0) @binding(4) var<storage, read> w: array<f32>;
@group(0) @binding(5) var<storage, read> eta: array<f32>;
@group(0) @binding(6) var<storage, read> dye: array<f32>;
@group(0) @binding(7) var<storage, read> cs: array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
// local surface above row k in column i: (height, found) from the first non-solid air cell upward
// (eta is the topmost water in the column, so spray above would make the colour jump between columns)
fn surfAt(i:i32, k:i32) -> vec2f {
  let nx = i32(V0.nx); let nz = i32(V0.nz); var kk = k;
  // single cells for the first 16, then every second cell up to 64 (deep water changes colour slowly)
  for (var q = 0; q < 40; q++) {
    if (kk >= nz) { return vec2f(f32(nz)*V0.dx, 1.0); }
    let c = u32(i + nx*kk);
    // any air counts as a local surface (skipping one-cell pockets but not two-cell ones made neighbouring
    // columns under a broken roller alternate dark and light)
    if (solid[c] == 0u && f[c] < 0.5) { return vec2f((f32(kk) + clamp(f[c], 0.0, 0.5))*V0.dx, 1.0); }
    kk += select(2, 1, q < 16);
  }
  return vec2f(0.0, 0.0);
}
fn smp(i:i32, k:i32) -> f32 {
  let nx = i32(V0.nx); let nz = i32(V0.nz);
  let ii = clamp(i, 0, nx - 1); let kk = clamp(k, 0, nz - 1); let c = u32(ii + nx*kk);
  return select(f[c], -1.0, solid[c] != 0u);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = V0.x0 + pos.x / V0.s;
  let z = V0.z0 + (V0.ch - pos.y) / (V0.s * V0.ve);
  let nx = i32(V0.nx); let nz = i32(V0.nz);
  let gx = x / V0.dx - 0.5; let gz = z / V0.dx - 0.5;
  let i0 = i32(floor(gx)); let k0 = i32(floor(gz)); let a = gx - f32(i0); let b = gz - f32(k0);
  var s00 = smp(i0, k0); var s10 = smp(i0 + 1, k0); var s01 = smp(i0, k0 + 1); var s11 = smp(i0 + 1, k0 + 1);
  // a wall next to the water takes the water's value, so walls leave no dark seam
  var m = 0.0; var n = 0.0;
  if (s00 >= 0.0) { m += s00; n += 1.0; } if (s10 >= 0.0) { m += s10; n += 1.0; }
  if (s01 >= 0.0) { m += s01; n += 1.0; } if (s11 >= 0.0) { m += s11; n += 1.0; }
  m = select(0.0, m / n, n > 0.0);
  if (s00 < 0.0) { s00 = m; } if (s10 < 0.0) { s10 = m; } if (s01 < 0.0) { s01 = m; } if (s11 < 0.0) { s11 = m; }
  let fv = mix(mix(s00, s10, a), mix(s01, s11, a), b);
  let dfv = max(fwidth(fv), 1e-4);
  let ci = clamp(i32(x / V0.dx), 0, nx - 1); let ck = clamp(i32(z / V0.dx), 0, nz - 1);
  let cc = u32(ci + nx*ck);
  let inside = x >= 0.0 && x <= V0.L && z >= 0.0 && z <= V0.H && solid[cc] == 0u;
  let alpha = clamp((fv - 0.5) / dfv + 0.5, 0.0, 1.0);
  // colour by depth under the local surface (blended between columns, so no stripes)
  let gxe = clamp(x / V0.dx - 0.5, 0.0, V0.nx - 1.0); let ie0 = u32(floor(gxe)); let ie1 = min(ie0 + 1u, u32(nx - 1));
  let e0 = eta[ie0]; let e1 = eta[ie1]; let ae = gxe - f32(ie0);
  let e = select(select(mix(e0, e1, ae), e0, e1 < 0.0), e1, e0 < 0.0);
  // depth under the surface measured locally: up from this row to the first air cell (at most 64
  // cells) in the two nearest columns, with that cell's fill as the fraction, blended across, so spray
  // or a broken surface above does not make the colour jump and there are no column stripes
  // eight columns with Gaussian weights (sigma 1.6 columns): under a broken surface neighbouring columns
  // disagree, and two (later four) columns left vertical bands in the shading, visible at 4K
  let gxs = clamp(x / V0.dx - 0.5, 0.0, V0.nx - 1.0); let cs0 = i32(floor(gxs)); let as_ = gxs - f32(cs0);
  var zsum = 0.0; var wsum = 0.0;
  for (var q = -3; q <= 4; q++) { let dq = f32(q) - as_; let wq = exp(-dq*dq/(2.0*1.6*1.6)); let sf = surfAt(clamp(cs0 + q, 0, nx - 1), ck); if (sf.y > 0.5) { zsum += wq*sf.x; wsum += wq; } }
  var zs = max(e, z + 64.0*V0.dx);
  if (wsum > 0.0) { zs = zsum/wsum; }
  let d = max(zs - z, 0.0);
  let t = clamp(d / V0.depthRef, 0.0, 1.0);
  // cyanotype (Brad 2026-11-29, look study E): muted Prussian blue near the surface, almost black deep down
  // (the cut face of a flume, lit from above)
  var col = mix(vec3f(0.100, 0.220, 0.300), vec3f(0.010, 0.028, 0.045), pow(t, 0.60));
  if (V0.mode > 0.5) {
    let W = u32(nx + 1);
    let uc = 0.5*(u[u32(ci) + W*u32(ck)] + u[u32(ci) + 1u + W*u32(ck)]);
    let wc = 0.5*(w[cc] + w[cc + u32(nx)]);
    let sp = clamp(length(vec2f(uc, wc)) / max(V0.umax, 1e-3), 0.0, 1.0);
    let c1 = mix(vec3f(0.05, 0.12, 0.35), vec3f(0.10, 0.65, 0.80), clamp(sp*2.0, 0.0, 1.0));
    col = mix(c1, vec3f(1.0, 0.86, 0.45), clamp(sp*2.0 - 1.0, 0.0, 1.0));
  }
  // suspended sediment: a sandy cloud by volume concentration (all classes)
  let sc = cs[3u*cc] + cs[3u*cc + 1u] + cs[3u*cc + 2u];
  col = mix(col, vec3f(0.62, 0.50, 0.33), clamp(sqrt(sc/0.004), 0.0, 0.85));
  // dye
  let dv = dye[cc];
  col = mix(col, vec3f(1.0, 0.62, 0.14), clamp(dv*1.4, 0.0, 0.92));     // amber (pink is the section cut)
  // (foam is drawn by the particles; a per-cell tint here showed the grid as squares)
  // bright line along the free surface
  let hl = 1.0 - clamp(abs(fv - 0.5) / (dfv*0.90), 0.0, 1.0);
  col = mix(col, vec3f(0.700, 0.850, 0.900), hl*0.42);
  let a1 = select(0.0, alpha*0.90, inside);
  return vec4f(col*a1, a1);
}
`;

  // Particles: instanced streaks from each particle back along its velocity, drawn additively.
  const RENDER_P = `
struct V { x0:f32, z0:f32, s:f32, ve:f32, cw:f32, ch:f32, dx:f32, L:f32, nx:f32, nz:f32, mode:f32, H:f32, time:f32, umax:f32, depthRef:f32, dpr:f32 };
@group(0) @binding(0) var<uniform> V0: V;
@group(0) @binding(1) var<storage, read> P: array<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) col: vec4f, @location(1) t: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let o = 8u*ii; let x = P[o]; let z = P[o+1u]; let vx = P[o+4u]; let vz = P[o+5u]; let age = P[o+6u]; let kind = P[o+7u];
  var out: VO;
  if (age < 0.0) { out.pos = vec4f(2.0, 2.0, 0.0, 1.0); out.col = vec4f(0.0); out.t = 0.0; return out; }
  let hx = (x - V0.x0)*V0.s; let hy = V0.ch - (z - V0.z0)*V0.s*V0.ve;
  let foam = kind > 0.5;
  let trail = select(0.06, 0.05, foam);                       // seconds of path behind the head
  var tx = hx - vx*trail*V0.s; var ty = hy + vz*trail*V0.s*V0.ve;
  var d = vec2f(hx - tx, hy - ty); var len = length(d);
  let maxLen = select(10.0, 6.0, foam)*V0.dpr;
  if (len > maxLen) { d = d*(maxLen/len); tx = hx - d.x; ty = hy - d.y; len = maxLen; }
  let minLen = 1.5*V0.dpr;
  if (len < minLen) { d = vec2f(minLen, 0.0); tx = hx - minLen; ty = hy; len = minLen; }
  let dir = d/len; let nrm = vec2f(-dir.y, dir.x);
  let hw = select(0.6, 0.7, foam)*V0.dpr;
  let corners = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let cc = corners[vi];
  let p = mix(vec2f(tx, ty), vec2f(hx, hy), cc.x) + nrm*hw*cc.y;
  out.pos = vec4f(p.x/V0.cw*2.0 - 1.0, 1.0 - p.y/V0.ch*2.0, 0.0, 1.0);
  out.t = cc.x;
  if (!foam) {
    let sp = clamp(length(vec2f(vx, vz))/max(V0.umax, 0.05), 0.0, 1.0);
    out.col = vec4f(mix(vec3f(0.250, 0.400, 0.500), vec3f(0.600, 0.780, 0.850), sp), 0.040 + 0.110*sp);   // a faint texture, not loops
  } else {
    out.col = vec4f(vec3f(0.960, 0.970, 0.980), 0.88*clamp(1.0 - age/3.0, 0.0, 1.0));   // drawn with max blending: dense foam shows as coverage, not a white wall
  }
  return out;
}
@fragment fn fs(in: VO) -> @location(0) vec4f { let a = in.col.a*in.t; return vec4f(in.col.rgb*a, a); }
`;

  // Long exposure (after Prandtl's and Van Dyke's flake photographs): every frame the exposure image
  // fades by exp(-dt/T) and each particle's step is added as a thin line, so slow water, where flakes
  // linger, exposes brighter, and fast water draws long faint streaks. T is the exposure time.
  const FS_TRI = `@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)); return vec4f(p[i], 0.0, 1.0); }`;
  const EXP_FADE = FS_TRI + `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> S: vec4f;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return textureLoad(src, vec2i(pos.xy), 0) * S.x; }`;
  const EXP_LINE = `
struct V { x0:f32, z0:f32, s:f32, ve:f32, cw:f32, ch:f32, dx:f32, L:f32, nx:f32, nz:f32, mode:f32, H:f32, time:f32, umax:f32, depthRef:f32, dpr:f32 };
@group(0) @binding(0) var<uniform> V0: V;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<uniform> S: vec4f;
struct VO { @builtin(position) pos: vec4f, @location(0) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let o = 8u*ii; var out: VO; out.a = 0.0;
  if (P[o+6u] < 0.0) { out.pos = vec4f(2.0, 2.0, 0.0, 1.0); return out; }
  let hx = (P[o] - V0.x0)*V0.s; let hy = V0.ch - (P[o+1u] - V0.z0)*V0.s*V0.ve;
  let tx = (P[o+2u] - V0.x0)*V0.s; let ty = V0.ch - (P[o+3u] - V0.z0)*V0.s*V0.ve;
  var d = vec2f(hx - tx, hy - ty); var len = length(d);
  if (len > 60.0*V0.dpr) { out.pos = vec4f(2.0, 2.0, 0.0, 1.0); return out; }
  let mn = 0.75*V0.dpr; var dir = vec2f(1.0, 0.0); if (len > 1e-3) { dir = d/len; }
  let ext = max(len, mn); let nrm = vec2f(-dir.y, dir.x); let hw = 0.5*V0.dpr;
  let corners = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let cc = corners[vi];
  let p = vec2f(tx, ty) + dir*ext*cc.x + nrm*hw*cc.y;
  out.pos = vec4f(p.x/V0.cw*2.0 - 1.0, 1.0 - p.y/V0.ch*2.0, 0.0, 1.0);
  out.a = S.y * mn / ext;          // the same light per step, spread over the length it travelled
  return out;
}
@fragment fn fs(in: VO) -> @location(0) vec4f { return vec4f(in.a, in.a, in.a, in.a); }`;
  const EXP_SHOW = FS_TRI + `
@group(0) @binding(0) var acc: texture_2d<f32>;
@group(0) @binding(1) var<uniform> S: vec4f;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let a = textureLoad(acc, vec2i(pos.xy), 0).r;
  let l = 1.0 - exp(-a*S.z);
  let col = mix(vec3f(0.50, 0.68, 0.78), vec3f(0.94, 0.96, 0.97), l)*l*0.95;   // cyanotype tint
  return vec4f(col, l*0.95);
}`;

  // dye comb filaments: a segment from each particle to the one released before it on the same ring;
  // pulse marks (every Pth release) drawn brighter and wider; older smoke fades
  const COMB_LINE = `
struct V { x0:f32, z0:f32, s:f32, ve:f32, cw:f32, ch:f32, dx:f32, L:f32, nx:f32, nz:f32, mode:f32, H:f32, time:f32, umax:f32, depthRef:f32, dpr:f32 };
@group(0) @binding(0) var<uniform> V0: V;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<uniform> C: vec4f;          // newest slot, M, P, -
struct VO { @builtin(position) pos: vec4f, @location(0) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var out: VO; out.a = 0.0; out.pos = vec4f(2.0, 2.0, 0.0, 1.0);
  let Mm = u32(C.y); let j = ii % Mm; let n = u32(C.x);
  if (j == (n + 1u) % Mm) { return out; }
  let jp = select(j - 1u, Mm - 1u, j == 0u); let ip = ii - j + jp;
  let o = 4u*ii; let op = 4u*ip;
  if (P[o+2u] < 0.0 || P[op+2u] < 0.0) { return out; }
  let ax = (P[o] - V0.x0)*V0.s; let ay = V0.ch - (P[o+1u] - V0.z0)*V0.s*V0.ve;
  let bx = (P[op] - V0.x0)*V0.s; let by = V0.ch - (P[op+1u] - V0.z0)*V0.s*V0.ve;
  let d = vec2f(bx - ax, by - ay); let len = length(d);
  if (len > 14.0*V0.dpr) { return out; }          // torn apart: the smoke has dispersed
  var dir = vec2f(1.0, 0.0); if (len > 1e-4) { dir = d/len; }
  let pulse = (u32(P[o+3u]) % u32(C.z)) == 0u;
  // a stretched filament thins (the same smoke over a longer line), so it fades with its stretch
  let thin = clamp(5.0*V0.dpr/max(len, 1e-3), 0.0, 1.0);
  let hw = select(0.55, 1.1, pulse)*V0.dpr; let nrm = vec2f(-dir.y, dir.x);
  let corners = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let cc = corners[vi]; let ext = max(len, select(0.5, 2.0, pulse)*V0.dpr);
  let p = vec2f(ax, ay) + dir*ext*cc.x + nrm*hw*cc.y;
  out.pos = vec4f(p.x/V0.cw*2.0 - 1.0, 1.0 - p.y/V0.ch*2.0, 0.0, 1.0);
  let older = f32((n + Mm - j) % Mm)/f32(Mm);     // 0 newest .. 1 oldest
  out.a = select(0.62, 1.0, pulse)*(1.0 - smoothstep(0.35, 1.0, older))*pow(thin, 1.5);
  return out;
}
@fragment fn fs(in: VO) -> @location(0) vec4f { let c = vec3f(0.93, 0.96, 1.0)*in.a; return vec4f(c, in.a); }`;

  // bubble wire timelines: a segment from each mark to the next one up the same row; brightest when
  // just released, fading as the row ages
  const WIRE_LINE = `
struct V { x0:f32, z0:f32, s:f32, ve:f32, cw:f32, ch:f32, dx:f32, L:f32, nx:f32, nz:f32, mode:f32, H:f32, time:f32, umax:f32, depthRef:f32, dpr:f32 };
@group(0) @binding(0) var<uniform> V0: V;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<uniform> C: vec4f;          // newest slot, R, K, -
struct VO { @builtin(position) pos: vec4f, @location(0) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var out: VO; out.a = 0.0; out.pos = vec4f(2.0, 2.0, 0.0, 1.0);
  let R = u32(C.y); let Kk = u32(C.z); let k = ii % Kk; let r = (ii / Kk) % R;
  if (k + 1u >= Kk) { return out; }
  let o = 4u*ii; let op = 4u*(ii + 1u);
  if (P[o+2u] < 0.0 || P[op+2u] < 0.0) { return out; }
  let ax = (P[o] - V0.x0)*V0.s; let ay = V0.ch - (P[o+1u] - V0.z0)*V0.s*V0.ve;
  let bx = (P[op] - V0.x0)*V0.s; let by = V0.ch - (P[op+1u] - V0.z0)*V0.s*V0.ve;
  let d = vec2f(bx - ax, by - ay); let len = length(d);
  if (len > 40.0*V0.dpr) { return out; }
  var dir = vec2f(0.0, -1.0); if (len > 1e-4) { dir = d/len; }
  let hw = 0.6*V0.dpr; let nrm = vec2f(-dir.y, dir.x);
  let corners = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let cc = corners[vi]; let ext = max(len, 0.5*V0.dpr);
  let p = vec2f(ax, ay) + dir*ext*cc.x + nrm*hw*cc.y;
  out.pos = vec4f(p.x/V0.cw*2.0 - 1.0, 1.0 - p.y/V0.ch*2.0, 0.0, 1.0);
  let older = f32((u32(C.x) + R - r) % R)/f32(R);
  out.a = 0.9*pow(1.0 - older, 1.3);
  return out;
}
@fragment fn fs(in: VO) -> @location(0) vec4f { let c = vec3f(0.95, 0.97, 1.0)*in.a; return vec4f(c, in.a); }`;

  // ───────────────────────── wave theory ─────────────────────────
  function waveNumber(omega, h) {           // omega^2 = g k tanh(k h)
    let k = omega * omega / G; if (h <= 0) return k;
    for (let n = 0; n < 50; n++) {
      const th = Math.tanh(k * h), F = G * k * th - omega * omega;
      const dF = G * th + G * k * h * (1 - th * th);
      const dk = F / dF; k -= dk; if (Math.abs(dk) < 1e-12 * k) break;
    }
    return k;
  }
  function pistonStroke(H, T, h) {          // linear piston wavemaker: H/S = 2(cosh 2kh - 1)/(sinh 2kh + 2kh)
    const om = 2 * Math.PI / T, k = waveNumber(om, h), kh = k * h;
    const ratio = 2 * (Math.cosh(2 * kh) - 1) / (Math.sinh(2 * kh) + 2 * kh);
    return { S: H / ratio, k, L: 2 * Math.PI / k, om };
  }

  // ───────────────────────── model ─────────────────────────
  const DEFAULTS = {
    lab:   { type: 'river', h0: 0.40, q: 0.10, hout: 0.40, H: 0.08, T: 2.0, speed: 1, farEnd: 'beach', absorb: true, sediment: true, morfac: 10, feed: true },
    field: { type: 'river', h0: 6.0, q: 6.0, hout: 6.0, H: 1.5, T: 8.0, speed: 1, farEnd: 'beach', absorb: true, sediment: true, morfac: 10, feed: true },
  };

  const M = {
    id: 'flume', title: 'Flume',
    gpu: null, device: null, ctx: null, format: null, grid: null, ok: false, reason: '',
    p: Object.assign({}, DEFAULTS.lab), scale: 'lab',
    t: 0, dt: 0.005, vmax: 0, vol: 0, vol0: 0, msStep: 0, stepsFrame: 0, busy: false, readBusy: false, frameNo: 0,
    colorMode: 0, api: null,
  };

  M.domain = function (scale) {
    return scale === 'field' ? { L: 400, H: 16, dx: 0.2 } : { L: 20, H: 1.0, dx: 0.01 };
  };

  M.controls = {
    html: `
      <div class="row"><label for="m-type">flume</label>
        <select id="m-type"><option value="river">river (inflow)</option><option value="wave">wave (paddle)</option></select></div>
      <div class="row"><label for="m-h0">water level (m)</label><input id="m-h0" type="number" step="0.01" min="0"></div>
      <div class="row m-river"><label for="m-q">discharge (m²/s per m)</label><input id="m-q" type="number" step="0.01" min="0"></div>
      <div class="row m-river"><label for="m-hout">tailwater depth (m)</label><input id="m-hout" type="number" step="0.01" min="0"></div>
      <div class="row m-wave"><label for="m-wh">wave height (m)</label><input id="m-wh" type="number" step="0.01" min="0"></div>
      <div class="row m-wave"><label for="m-wt">wave period (s)</label><input id="m-wt" type="number" step="0.1" min="0.3"></div>
      <div class="row m-wave"><label for="m-far">far end</label><select id="m-far"><option value="beach">absorbing</option><option value="wall">wall (reflects)</option></select></div>
      <div class="row m-wave"><label for="m-abs">paddle absorbs</label><select id="m-abs"><option value="1">yes</option><option value="0">no</option></select></div>
      <div class="row"><label for="m-sed">moving bed</label><select id="m-sed"><option value="1">on</option><option value="0">off</option></select></div>
      <div class="row m-river"><label for="m-feed">sediment supply</label><select id="m-feed"><option value="1">equilibrium</option><option value="0">none (clear water)</option></select></div>
      <div class="row"><label for="m-mf">bed speed-up</label><input id="m-mf" type="number" min="1" max="200" step="1" title="the bed changes this many times faster than the water (morphological factor)"></div>
      <div class="row"><label for="m-part">particles</label><select id="m-part"><option value="both">tracers and foam</option><option value="foam">foam only</option><option value="tracers">tracers only</option><option value="off">off</option></select></div>
      <div class="row"><label for="m-color">water colour</label>
        <select id="m-color"><option value="0">depth</option><option value="1">speed</option></select></div>`,
    wire() {
      const $ = (id) => document.getElementById(id);
      const map = { 'm-h0': 'h0', 'm-q': 'q', 'm-hout': 'hout', 'm-wh': 'H', 'm-wt': 'T' };
      for (const id in map) $(id).addEventListener('change', (e) => {
        const v = parseFloat(e.target.value); if (!isFinite(v) || v < 0) { M.syncControls(); return; }
        M.p[map[id]] = v; M.applyParams(); if (id === 'm-h0') M.reset(); M.api && M.api.changed();
      });
      $('m-type').addEventListener('change', (e) => { M.p.type = e.target.value; M.syncControls(); M.applyParams(); M.reset(); M.api && M.api.changed(); });
      $('m-color').addEventListener('change', (e) => { M.colorMode = +e.target.value; });
      $('m-part').addEventListener('change', (e) => { M.particles = e.target.value !== 'off'; M.drawKinds = e.target.value; });
      $('m-sed').addEventListener('change', (e) => { M.p.sediment = e.target.value === '1'; M.applyParams(); M.api && M.api.changed(); });
      $('m-feed').addEventListener('change', (e) => { M.p.feed = e.target.value === '1'; M.applyParams(); M.api && M.api.changed(); });
      $('m-mf').addEventListener('change', (e) => { const v = parseFloat(e.target.value); if (isFinite(v) && v >= 1) M.p.morfac = Math.min(v, 200); M.syncControls(); M.applyParams(); M.api && M.api.changed(); });
      $('m-far').addEventListener('change', (e) => { M.p.farEnd = e.target.value; M.applyParams(); M.api && M.api.changed(); });
      $('m-abs').addEventListener('change', (e) => { M.p.absorb = e.target.value === '1'; M.applyParams(); M.api && M.api.changed(); });
      M.syncControls();
    },
  };
  M.syncControls = function () {
    if (typeof document === 'undefined') return;
    const $ = (id) => document.getElementById(id), p = M.p;
    const set = (id, v) => { const el = $(id); if (el) el.value = String(+v.toFixed(4)); };
    if (!$('m-type')) return;
    $('m-sed').value = p.sediment === false ? '0' : '1'; $('m-feed').value = p.feed === false ? '0' : '1'; set('m-mf', p.morfac || 10);
    $('m-type').value = p.type; $('m-far').value = p.farEnd === 'wall' ? 'wall' : 'beach'; $('m-abs').value = p.absorb === false ? '0' : '1'; set('m-h0', p.h0); set('m-q', p.q); set('m-hout', p.hout); set('m-wh', p.H); set('m-wt', p.T);
    for (const el of document.querySelectorAll('.m-river')) el.style.display = p.type === 'river' ? '' : 'none';
    for (const el of document.querySelectorAll('.m-wave')) el.style.display = p.type === 'wave' ? '' : 'none';
  };

  M.state = function () { return Object.assign({}, M.p, { colorMode: M.colorMode }); };
  M.setState = function (s) {
    if (!s) return;
    for (const k of Object.keys(DEFAULTS.lab)) {
      if (s[k] == null) continue;
      if (k === 'type') { if (s[k] === 'river' || s[k] === 'wave') M.p.type = s[k]; }
      else if (k === 'farEnd') M.p.farEnd = s[k] === 'wall' ? 'wall' : 'beach';
      else if (k === 'absorb' || k === 'sediment' || k === 'feed') M.p[k] = !!s[k];
      else if (isFinite(+s[k])) M.p[k] = +s[k];
    }
    if (s.colorMode != null) M.colorMode = +s.colorMode;
    M.syncControls(); if (M.grid) M.applyParams();
  };
  M.setScale = function (scale) { M.scale = scale; M.p = Object.assign({}, DEFAULTS[scale] || DEFAULTS.lab, { type: M.p.type, farEnd: M.p.farEnd, absorb: M.p.absorb, sediment: M.p.sediment, morfac: M.p.morfac, feed: M.p.feed }); M.syncControls(); if (M.grid) M.applyParams(); };

  M.init = async function (api) {
    M.api = api || null;
    const gpu = (api && api.gpu) || (typeof navigator !== 'undefined' && navigator.gpu);
    if (!gpu) { M.reason = 'This browser has no WebGPU. The flume needs it to run (Chrome, Edge, or Safari 26 and later). You can still draw and save scenes.'; return { ok: false, reason: M.reason }; }
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) { M.reason = 'WebGPU is present but no GPU adapter was found.'; return { ok: false, reason: M.reason }; }
    M.adapter = adapter;                    // keep it referenced
    M.device = await adapter.requestDevice();
    M.device.addEventListener && M.device.addEventListener('uncapturederror', (e) => { console.error('flume GPU error:', e.error && e.error.message); });
    // A lost device (driver reset, GPU watchdog) is rebuilt and the flume restarts from its scene.
    const dev = M.device;
    if (dev.lost) dev.lost.then((info) => { if (M.device === dev && info.reason !== 'destroyed') M.recover(info.message); });
    const canvas = api && api.canvas;
    // read-back mode: render offscreen and copy the pixels into a 2D canvas (for headless
    // browsers that cannot present a WebGPU canvas, and for stills)
    M.readback = !!(api && api.readback);
    if (canvas && canvas.getContext && M.readback) { M.rbCtx = M.rbCtx || canvas.getContext('2d'); M.format = 'rgba8unorm'; }
    else if (canvas && canvas.getContext) {
      M.ctx = canvas.getContext('webgpu');
      M.format = navigator.gpu.getPreferredCanvasFormat();
      M.ctx.configure({ device: M.device, format: M.format, alphaMode: 'premultiplied' });
    }
    M.ok = true; return { ok: true };
  };

  M.recover = async function (why) {
    console.warn('flume: GPU device lost (' + (why || 'no reason given') + '), restarting');
    M.ok = false; M.S = null; M.render_ = null; pipes = {}; M.busy = false; M.readBusy = false;
    M.api && M.api.notify && M.api.notify('The GPU was reset. The flume restarted from your scene.');
    const r = await M.init(M.api);
    if (!r.ok) return;
    if (M.grid) { M.setGrid(M.grid, M.raster); M.reset(); }
  };

  // ── buffers and dispatches ──
  const SU = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  let pipes = {};
  function pipe(name, constants) {
    const key = name + JSON.stringify(constants || {});
    if (!pipes[key]) {
      const module = M.device.createShaderModule({ code: SRC[name] });
      pipes[key] = M.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main', constants } });
    }
    return pipes[key];
  }
  function buf(n, data) {
    const b = M.device.createBuffer({ size: Math.max(16, Math.ceil(n * 4 / 16) * 16), usage: SU() });
    if (data) M.device.queue.writeBuffer(b, 0, data);
    return b;
  }
  function ubuf() { return M.device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); }
  function writeP(b, o) {
    const ab = new ArrayBuffer(96), u = new Uint32Array(ab), f = new Float32Array(ab);
    u[0] = o.nx; u[1] = o.nz; u[2] = o.cnx || 0; u[3] = o.cnz || 0;
    const fl = [o.dx, o.dt, o.g, o.mode, o.uin, o.hin, o.uout, o.hout, o.S, o.om, o.sx0, o.srate, o.zin, o.zout, o.q, o.nu, o.cs, o.amp, o.absorb, 0];
    for (let j = 0; j < fl.length; j++) f[4 + j] = fl[j] || 0;
    M.device.queue.writeBuffer(b, 0, ab);
  }
  function D(name, uni, bufs, count, constants, wg = 64) {
    const p = pipe(name, constants);
    const bg = M.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uni } }, ...bufs.map((b, j) => ({ binding: j + 1, resource: { buffer: b } }))] });
    return { p, bg, n: Math.ceil(count / wg) };
  }
  function run(pass, x) { pass.setPipeline(x.p); pass.setBindGroup(0, x.bg); pass.dispatchWorkgroups(x.n); }

  M.setGrid = function (grid, raster) {
    if (!M.ok) { M.grid = grid; return; }
    if (M.S) for (const b of M.S.all) b.destroy();
    const { nx, nz } = grid, N = nx * nz, NU = (nx + 1) * nz, NW = nx * (nz + 1);
    const B = {
      f: buf(N), f0: buf(N), solid: buf(N), typ: buf(N), sky: buf(N), tk: buf(N), tw: buf(N), tk2: buf(N), tw2: buf(N),
      u: buf(NU), u2: buf(NU), uvA: buf(NU), uvB: buf(NU), w: buf(NW), w2: buf(NW), wvA: buf(NW), wvB: buf(NW),
      flx: buf(Math.max(NU, NW)), p: buf(N), r: buf(N), z: buf(N), s: buf(N), q: buf(N), tmp: buf(N), nt: buf(N), dgX: buf(2 * N), dgZ: buf(2 * N), ks: buf(N), BU: buf(NU), BW: buf(NW), uM: buf(NU), wM: buf(NW),
      bed: buf(3 * nx), cell: buf(4 * N), colx: buf(6 * nx), qc: buf(3 * nx), qb: buf(3 * (nx + 1)), ust: buf(nx), ustK: buf(nx), usw: buf(3 * nx), pl: buf(5 * nx), pf: buf(N), po: buf(2 * nx), dye: buf(N), dye2: buf(N), P: buf(8 * (Math.max(3000, Math.min(20000, Math.round(N / 10))) + 16000)), PS: buf(8 * Math.max(20000, Math.min(150000, Math.round(N * 0.6)))), CB: buf(4 * COMB.S * COMB.M), WB: buf(4 * WIRE.W * WIRE.R * WIRE.K), cs: buf(3 * N), cs2: buf(3 * N),
      part: buf(Math.ceil(N / 256) + 1), scal: buf(8), tb: buf(4), eta: buf(2 * nx), egl: buf(4 * nx),     // eta: the surface per column, then (for susAdv) the smoothed u* per column
      // cut cells: solid fraction, the solid's line and wall length, open volume, face views, apertures, the lip
      // of side faces, the water level, and aperture x beta for the pressure operator
      sf: buf(N), geo: buf(4 * N), th: buf(N), fa: buf(4 * N), AU: buf(NU), AW: buf(NW), zU: buf(NU), lam: buf(N), CU: buf(NU), CW: buf(NW), cg: buf(4 * N),
      sedm: buf(N), sf0: buf(N),     // which cells hold sediment (centre under the bed); the fixed shapes' share of each cell
    };
    const P0 = ubuf();
    const SPU = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const DIU = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const PU = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const PU2 = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const CU = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const WU = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const nS = Math.max(20000, Math.min(150000, Math.round(N * 0.6)));
    const nT = Math.max(3000, Math.min(20000, Math.round(N / 10))), nF = 16000;
    const L = [{ nx, nz, typ: B.typ, x: B.z, b: B.r, r: buf(N) }];
    while (L[L.length - 1].nx > 8 && L[L.length - 1].nz > 4) {
      const f = L[L.length - 1], cnx = Math.ceil(f.nx / 2), cnz = Math.ceil(f.nz / 2), n = cnx * cnz;
      L.push({ nx: cnx, nz: cnz, typ: buf(n), x: buf(n), b: buf(n), r: buf(n) });
    }
    const all = Object.values(B).concat(L.slice(1).flatMap(v => [v.typ, v.x, v.b, v.r]), [L[0].r]);
    for (let l = 0; l < L.length; l++) {
      const v = L[l]; v.U = ubuf(); writeP(v.U, { nx: v.nx, nz: v.nz });
      const n = v.nx * v.nz;
      if (l === 0) {
        // level 0: the water level for the ghost-fluid surface, aperture x beta on the faces
        v.red = D('rbgs0', v.U, [v.typ, v.x, v.b, B.lam, B.CU, B.CW], n, { COLOR: 0 });
        v.black = D('rbgs0', v.U, [v.typ, v.x, v.b, B.lam, B.CU, B.CW], n, { COLOR: 1 });
        v.res = D('resid0', v.U, [v.typ, v.x, v.b, v.r, B.lam, B.CU, B.CW], n);
      } else {
        v.red = D('rbgs', v.U, [v.typ, v.x, v.b], n, { COLOR: 0 });
        v.black = D('rbgs', v.U, [v.typ, v.x, v.b], n, { COLOR: 1 });
        v.res = D('resid', v.U, [v.typ, v.x, v.b, v.r], n);
      }
      if (l + 1 < L.length) {
        const c = L[l + 1]; v.UC = ubuf(); writeP(v.UC, { nx: v.nx, nz: v.nz, cnx: c.nx, cnz: c.nz });
        v.coarsen = D('coarsen', v.UC, [v.typ, c.typ], c.nx * c.nz);
        v.restr = D('restrict', v.UC, [v.typ, v.r, c.typ, c.b], c.nx * c.nz);
        v.prol = D('prolong', v.UC, [v.typ, v.x, c.typ, c.x], n);
      }
    }
    const d = {
      geoC: D('geoC', P0, [B.sf, B.geo, B.th, B.fa, B.solid], N, { CLOSE: CUT.close }), geoU: D('geoU', P0, [B.fa, B.th, B.AU, B.zU], NU, { AMIN: CUT.amin }), geoW: D('geoW', P0, [B.fa, B.th, B.AW], NW, { AMIN: CUT.amin }),
      level: D('level', P0, [B.f, B.th, B.geo, B.lam], N, { DRY: CUT.dry }), fillCut: D('fillCut', P0, [B.f, B.th, B.geo, B.tb], N),
      apU: D('apU', P0, [B.typ, B.lam, B.AU, B.zU, B.BU, B.CU], NU), apW: D('apW', P0, [B.AW, B.BW, B.CW], NW),
      classify: D('classify', P0, [B.lam, B.solid, B.typ], N), skyInit: D('skyInit', P0, [B.typ, B.sky], N), skyCol: D('skyCol', P0, [B.typ, B.sky], nx), skyRow: D('skyRow', P0, [B.typ, B.sky], nz), bubRise: D('bubRise', P0, [B.typ, B.sky, B.f, B.th, B.solid, B.eta], nx, { BE: M.bubEvery || BUB_EVERY }), clearSolid: D('clearSolid', P0, [B.f, B.solid], N),
      validU: D('validU', P0, [B.typ, B.uvA], NU), validW: D('validW', P0, [B.typ, B.wvA], NW),
      exUab: D('extrapU', P0, [B.u, B.uvA, B.u2, B.uvB, B.f], NU, EXCU()), exUba: D('extrapU', P0, [B.u2, B.uvB, B.u, B.uvA, B.f], NU, EXCU()),
      exWab: D('extrapW', P0, [B.w, B.wvA, B.w2, B.wvB, B.f], NW, EXCW()), exWba: D('extrapW', P0, [B.w2, B.wvB, B.w, B.wvA, B.f], NW, EXCW()),
      advU: D('advectU', P0, [B.u, B.w, B.u2], NU), advW: D('advectW', P0, [B.u, B.w, B.w2], NW),
      advFU: D('advFU', P0, [B.u, B.w, B.u2, B.typ, B.AU, B.AW, B.th], NU, ADVC()), advFW: D('advFW', P0, [B.u, B.w, B.w2, B.typ, B.AU, B.AW, B.th], NW, ADVC()),
      sedShear: D('sedShear', P0, [B.u, B.f, B.solid, B.bed, B.cell, B.qc, B.ust, SPU], nx),
      sedFlux: D('sedFlux', P0, [B.qc, B.bed, B.qb, SPU], nx + 1),
      sedExner: D('sedExner', P0, [B.qb, B.bed, B.colx, B.cell, SPU], nx),
      sedAvalR: D('sedAval', P0, [B.bed, SPU], Math.ceil(nx / 2), { PAR: 0 }),
      sedAvalB: D('sedAval', P0, [B.bed, SPU], Math.ceil(nx / 2), { PAR: 1 }),
      dyeAdv: D('dyeAdv', P0, [B.u, B.w, B.typ, B.dye, B.dye2, B.cg, B.nt], N),
      dyeInject: D('dyeInject', P0, [B.f, B.solid, B.dye, DIU], N),
      partStep: D('partStep', P0, [B.u, B.w, B.f, B.solid, B.eta, B.P, B.nt, PU], nT + nF),
      partStepS: D('partStep', P0, [B.u, B.w, B.f, B.solid, B.eta, B.PS, B.nt, PU2], nS),
      combStep: D('combStep', P0, [B.u, B.w, B.f, B.solid, B.eta, B.CB, CU], COMB.S * COMB.M),
      wireStep: D('wireStep', P0, [B.u, B.w, B.f, B.solid, B.eta, B.WB, WU], WIRE.W * WIRE.R * WIRE.K),
      plantBend: D('plantBend', P0, [B.u, B.pl, B.pf, B.po], nx),
      susAdv: D('susAdv', P0, [B.u, B.w, B.typ, B.cs, B.cs2, B.bed, B.eta, B.cg, SPU], N, { WBL: M.wbl === false ? 0 : 1 }),
      susBed: D('susBed', P0, [B.typ, B.bed, B.cell, B.cs, B.colx, B.ust, B.ustK, B.th, SPU], nx),
      sedCells: D('sedCells', P0, [B.sedm, B.bed, B.cell, B.colx, B.tb, B.ks, B.cs, B.th, SPU], N),
      colWater: D('colWater', P0, [B.f, B.th, B.sf, B.bed, SPU], nx, { CLOSE: CUT.close }),
      bedCells: D('bedCells', P0, [B.solid, B.sf, B.bed, B.f, B.cs, B.th, B.ks, B.sf0, SPU], N, { CLOSE: CUT.close, CUTB: M.cutCells === false ? 0 : 1 }),
      macU: D('macU', P0, [B.u, B.w, B.u2, B.uM, B.typ, B.th], NU, ADVC()), macW: D('macW', P0, [B.u, B.w, B.w2, B.wM, B.typ, B.th], NW, ADVC()),
      bcU: D('bcU', P0, [B.u, B.solid, B.tb, B.eta, B.ks, B.lam, B.AU, B.zU], NU, { WM2: M.wm2 === false ? 0 : 1 }), bcW: D('bcW', P0, [B.w, B.solid, B.AW], NW),
      spongeU: D('spongeU', P0, [B.u], NU), spongeW: D('spongeW', P0, [B.w], NW),
      rhs: D('rhs', P0, [B.typ, B.u, B.w, B.r, B.p, B.CU, B.CW], N),
      applyA: D('applyA0', P0, [B.typ, B.s, B.q, B.lam, B.CU, B.CW], N),
      dotSQ: D('dot', P0, [B.s, B.q, B.part], N, undefined, 256), finSQ: D('fin', P0, [B.part, B.scal], 256, { SLOT: 1, OP: 0 }, 256),
      dotZR: D('dot', P0, [B.z, B.r, B.part], N, undefined, 256),
      fin0: D('fin', P0, [B.part, B.scal], 256, { SLOT: 0, OP: 0 }, 256), fin4: D('fin', P0, [B.part, B.scal], 256, { SLOT: 4, OP: 0 }, 256),
      alpha: D('alpha', P0, [B.scal], 1), beta: D('beta', P0, [B.scal], 1),
      updPR: D('updPR', P0, [B.p, B.r, B.s, B.q, B.scal], N), updS: D('updS', P0, [B.s, B.z, B.scal], N),
      projU: D('projU', P0, [B.typ, B.p, B.u, B.lam, B.BU, B.CU], NU), projW: D('projW', P0, [B.typ, B.p, B.w, B.lam, B.BW], NW),
      fluxX: D('fluxX', P0, [B.f, B.u, B.flx, B.eta, B.AU, B.zU, B.lam, B.th], NU), fluxZ: D('fluxZ', P0, [B.f, B.w, B.flx, B.AW, B.th], NW),
      updX: D('updX', P0, [B.f, B.f0, B.u, B.flx, B.typ, B.th, B.AU], N), updZ: D('updZ', P0, [B.f, B.f0, B.w, B.flx, B.typ, B.th, B.AW], N),
      wvol: D('wvol', P0, [B.f, B.th, B.tmp], N), packG: D('packG', P0, [B.AU, B.AW, B.th, B.cg], N),
      surface: D('surface', P0, [B.f, B.solid, B.eta, B.lam, B.th], nx), tick: D('tick', P0, [B.tb, B.eta], 1),
      colQ: D('colQ', P0, [B.u, B.f, B.solid, B.eta, B.egl, B.AU, B.th], nx),
      speed: D('speed', P0, [B.u, B.w, B.typ, B.tmp], N),
      nut: D('nut', P0, [B.u, B.w, B.typ, B.nt], N, { CS_ROLL: M.csRoll || CS_ROLL }),
      kw: D('kw', P0, [B.u, B.w, B.typ, B.tk, B.tw, B.tk2, B.tw2, B.f], N, { KW_AB: M.kwAb != null ? M.kwAb : 1.36 }), kwWall: D('kwWall', P0, [B.typ, B.tk, B.tw, B.usw, B.u, B.w], N, { KW_AB: 1.36 }), kwNut: D('kwNut', P0, [B.u, B.w, B.typ, B.tk, B.tw, B.f, B.nt], N, { KW_AB: M.kwAb != null ? M.kwAb : 1.36 }),
      wallUst: D('wallUst', P0, [B.u, B.f, B.solid, B.ks, B.eta, B.usw, B.w, B.th], nx), diffU: D('diffU', P0, [B.u, B.typ, B.nt, B.u2, B.usw, B.AU, B.AW, B.th], NU, { KPAR: (M.komega && !M.komegaKpar) ? 0 : (M.kpar != null ? M.kpar : KPAR_DEFAULT), FS0: M.komega ? 1 : 0 }), diffW: D('diffW', P0, [B.w, B.typ, B.nt, B.w2, B.AW, B.AU, B.th], NW, { FS0: M.komega ? 1 : 0 }),
      dragU: D('dragU', P0, [B.u, B.solid, B.dgX, B.ks, B.BU, B.pf, B.th, B.geo], NU), dragW: D('dragW', P0, [B.w, B.solid, B.dgZ, B.ks, B.BW, B.th, B.geo], NW),
      redVol: D('red', P0, [B.tmp, B.part], N, { OP: 0 }, 256), finVol: D('fin', P0, [B.part, B.scal], 256, { SLOT: 6, OP: 0 }, 256),
      redMax: D('red', P0, [B.tmp, B.part], N, { OP: 1 }, 256), finMax: D('fin', P0, [B.part, B.scal], 256, { SLOT: 7, OP: 1 }, 256),
    };
    M.S = { B, L, d, P0, SPU, DIU, PU, PU2, CU, WU, nT, nF, nS, N, NU, NW, all: all.concat([P0, SPU, DIU, PU, PU2, CU, WU], L.flatMap(v => [v.U, v.UC].filter(Boolean))) };
    M.grid = grid;
    M.render_ = null;
    if (raster) M.setRaster(raster);
    M.applyParams();
  };

  M.setRaster = function (raster) {
    M.gen = (M.gen || 0) + 1; M.settle = 10;     // a design edit also outdates readbacks in flight, and the flow may change fast
    M.raster = raster;
    if (!M.ok || !M.S) return;
    const N = M.S.N, solid = new Uint32Array(N), m = raster.mat, sf = solidFraction(raster);
    for (let c = 0; c < N; c++) solid[c] = sf[c] >= 1 - CUT.close ? 1 : 0;      // closed cells, as geoC closes them
    M.solidHost = solid; M.sfHost = sf;
    // drag per cell (A in 1/s, B in 1/m) for horizontal and vertical flow, and wall roughness ks (m)
    const dgX = new Float32Array(2 * N), dgZ = new Float32Array(2 * N), ks = new Float32Array(N), nu = NU_WATER;
    const ksSolid = M.scale === 'field' ? 0.02 : 0.001;
    for (let c = 0; c < N; c++) {
      if (m[c] === 2) {              // porous: van Gent (1995) form, superficial velocity
        const n = Math.min(Math.max(raster.p1[c] || 0.4, 0.05), 0.95), d = Math.max(raster.p2[c] || 0.04, 1e-4);
        const A = POROUS_ALPHA * (1 - n) * (1 - n) / (n * n * n) * nu / (d * d), B = POROUS_BETA * (1 - n) / (n * n * n) / d;
        dgX[2 * c] = dgZ[2 * c] = A; dgX[2 * c + 1] = dgZ[2 * c + 1] = B;
      } else if (m[c] === 3) {       // plants: rigid stems, drag on horizontal flow only
        dgX[2 * c + 1] = 0.5 * (raster.p2[c] || 1) * (raster.p1[c] || 8);
      } else if (m[c] === 4) ks[c] = 2.5 * (GRAIN_D[raster.cls[c]] || GRAIN_D[0]);
      else if (m[c] === 1) ks[c] = ksSolid;
    }
    // a cut cell holds a piece of wall: it takes the roughness of the solid it is cut from (its own
    // material if its centre is inside, else the neighbour's: below first, then the sides, then above)
    { const nx = M.grid.nx, nz = M.grid.nz, k0 = ks.slice();
      for (let c = 0; c < N; c++) { if (!(sf[c] > 1e-4) || solid[c] || k0[c] > 0) continue;
        const i = c % nx, k = (c - i) / nx;
        for (const [di, dk] of [[0, -1], [-1, 0], [1, 0], [0, 1]]) { const ii = i + di, kk = k + dk; if (ii < 0 || kk < 0 || ii >= nx || kk >= nz) continue; if (k0[ii + nx * kk] > 0) { ks[c] = k0[ii + nx * kk]; break; } }
        if (!(ks[c] > 0)) ks[c] = ksSolid; } }
    if (M.wallFriction === false) ks.fill(0);       // for tests: walls and bed without friction
    // the erodible bed per column: the sediment under the lowest water cell, down to the top of any
    // fixed solid (zfix), up to the next solid above (zcap)
    const { nx, nz, dx } = M.grid, zs = new Float32Array(nx), zfix = new Float32Array(nx), zcap = new Float32Array(nx);
    const comp = new Float32Array(3 * N), tdep = new Float32Array(N).fill(-1);
    for (let c = 0; c < N; c++) if (m[c] === 4) comp[3 * c + Math.min(2, raster.cls[c] | 0)] = 1;
    for (let i = 0; i < nx; i++) {
      let kf = 0; while (kf < nz && (m[i + nx * kf] === 1 || m[i + nx * kf] === 4)) kf++;
      if (kf >= nz) { zs[i] = zfix[i] = -1; zcap[i] = -1; continue; }
      let kx = kf; while (kx > 0 && m[i + nx * (kx - 1)] === 4) kx--;
      let ku = kf; while (ku < nz && m[i + nx * ku] !== 1 && m[i + nx * ku] !== 4) ku++;
      zfix[i] = kx * dx; zcap[i] = ku * dx;
      // the bed height inside its cells: the drawn bed's coverage (raster.frac) when the interface gives
      // it, so a gentle slope starts as a slope and not as whole-cell steps; else the whole cells
      // (whole cells, then the first partly covered one: a partly covered cell above that is some other shape's edge)
      if (raster.frac) { let z = kx * dx; for (let k = kx; k < ku; k++) { const fr = raster.frac[i + nx * k]; if (!(fr > 0)) break; z += Math.min(1, fr) * dx; if (fr < 1) break; } zs[i] = Math.max(Math.min(z, ku * dx - 0.01 * dx), kx * dx); }
      else zs[i] = kf * dx;
    }
    // which cells hold sediment or solid by their centre (the sediment's own bookkeeping), and the fixed
    // shapes' share of each cell inside the erodible zone (what covers a cell beyond the bed's own height)
    const sedm = new Uint32Array(N), sf0 = sf.slice();
    for (let c = 0; c < N; c++) sedm[c] = (m[c] === 1 || m[c] === 4) ? 1 : 0;
    for (let i = 0; i < nx; i++) { if (zs[i] < 0) continue;
      for (let k = Math.round(zfix[i] / dx); k < Math.round(zcap[i] / dx); k++) { const c = i + nx * k, sb = Math.min(Math.max(zs[i] / dx - k, 0), 1); sf0[c] = sf[c] > sb + 0.02 ? sf[c] : 0; } }
    M.bed0 = { solid: solid.slice(), sf, sf0, sedm, ks: ks.slice(), comp, tdep, zs, zfix, zcap, mat: m.slice() };
    // plant columns: the lowest run of plant cells in each column (base, length, stem, Cd, EI)
    const pl = new Float32Array(5 * nx), pf = new Float32Array(N).fill(1); M.hasPlants = false;
    for (let i = 0; i < nx; i++) {
      let k0 = 0; while (k0 < nz && m[i + nx * k0] !== 3) k0++; if (k0 >= nz) continue;
      let k1 = k0; while (k1 < nz && m[i + nx * k1] === 3) k1++;
      const c0 = i + nx * k0; M.hasPlants = true;
      pl[5 * i] = k0 * dx; pl[5 * i + 1] = (k1 - k0) * dx; pl[5 * i + 2] = raster.p3[c0] || 0.006; pl[5 * i + 3] = raster.p2[c0] || 1;
      pl[5 * i + 4] = raster.p4 && raster.p4[c0] > 0 ? raster.p4[c0] : 1e6;
    }
    M.device.queue.writeBuffer(M.S.B.pl, 0, pl); M.device.queue.writeBuffer(M.S.B.pf, 0, pf);
    M.device.queue.writeBuffer(M.S.B.po, 0, new Float32Array(2 * nx).fill(1));
    M.plantHost = null;
    writeBed();
    M.device.queue.writeBuffer(M.S.B.dgX, 0, dgX); M.device.queue.writeBuffer(M.S.B.dgZ, 0, dgZ); M.device.queue.writeBuffer(M.S.B.ks, 0, ks);
    M.applyParams();
  };

  // The solid fraction of every cell, for the cut cells: the drawing's coverage (raster.frac) where the
  // interface gives it, else whole cells by material. A cell whose centre is solid stays whole unless
  // the solid really continues behind it: a wall thinner than a cell covers only part of its cells, and
  // a straight cut through them would let water past a wall that holds it today.
  function solidFraction(raster) {
    const { nx, nz } = M.grid, N = nx * nz, m = raster.mat, fr = raster.frac, sf = new Float32Array(N);
    const whole = (c) => (m[c] === 1 || m[c] === 4) ? 1 : 0;
    if (!fr || M.cutCells === false) { for (let c = 0; c < N; c++) sf[c] = whole(c); return sf; }
    const at = (i, k) => { const c = Math.min(Math.max(i, 0), nx - 1) + nx * Math.min(Math.max(k, 0), nz - 1); return whole(c) && !(fr[c] > 0) ? 1 : Math.min(Math.max(fr[c] || 0, 0), 1); };
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const c = i + nx * k; let s = at(i, k);
      if (whole(c) && s < 1) {
        // the solid's side, from the gradient of the coverage (as geoC takes it): the neighbour on that side must be solid too
        const gx = (at(i + 1, k + 1) + 2 * at(i + 1, k) + at(i + 1, k - 1)) - (at(i - 1, k + 1) + 2 * at(i - 1, k) + at(i - 1, k - 1));
        const gz = (at(i + 1, k + 1) + 2 * at(i, k + 1) + at(i - 1, k + 1)) - (at(i + 1, k - 1) + 2 * at(i, k - 1) + at(i - 1, k - 1));
        let behind = 0;
        if (Math.abs(gx) + Math.abs(gz) > 1e-5) behind = Math.abs(gx) > Math.abs(gz) ? at(i + Math.sign(gx), k) : at(i, k + Math.sign(gz));
        if (behind < 0.5) s = 1;
      }
      sf[c] = s;
    }
    return sf;
  }
  // the geometry of the cut cells from the solid fraction, on the GPU (and the water cleared out of closed cells)
  function writeGeometry(sf) {
    M.device.queue.writeBuffer(M.S.B.sf, 0, sf);
    const d = M.S.d, e = M.device.createCommandEncoder(), pass = e.beginComputePass();
    run(pass, d.geoC); run(pass, d.geoU); run(pass, d.geoW); run(pass, d.packG); run(pass, d.clearSolid); run(pass, d.level); run(pass, d.surface);
    pass.end(); M.device.queue.submit([e.finish()]);
  }
  // bed height at a column: the solid counted up from the floor (whole cells, then the part of the cell on top)
  function bedAt(i) {
    const g = M.grid, s = M.sfHost; if (!s) return 0;
    let z = 0; for (let k = 0; k < g.nz; k++) { const v = s[i + g.nx * k]; if (!(v > 1e-4)) break; if (v >= 1 - CUT.close) { z += g.dx; continue; } z += v * g.dx; break; }
    return z;
  }
  // (re)write the starting bed: solids, roughness, mix, deposit times, bed heights
  function writeBed() {
    const b = M.bed0, q = M.device.queue, B = M.S.B; if (!b) return;
    const nx = M.grid.nx, N = b.solid.length, bed = new Float32Array(3 * nx), cell = new Float32Array(4 * N), colx = new Float32Array(6 * nx);
    for (let i = 0; i < nx; i++) { bed[3 * i] = b.zs[i]; bed[3 * i + 1] = b.zfix[i]; bed[3 * i + 2] = b.zcap[i]; colx[6 * i + 3] = colx[6 * i + 4] = colx[6 * i + 5] = 1 / 3; }
    for (let c = 0; c < N; c++) { cell[4 * c] = b.comp[3 * c]; cell[4 * c + 1] = b.comp[3 * c + 1]; cell[4 * c + 2] = b.comp[3 * c + 2]; cell[4 * c + 3] = b.tdep[c]; }
    writeGeometry(b.sf); q.writeBuffer(B.ks, 0, b.ks); q.writeBuffer(B.sedm, 0, b.sedm); q.writeBuffer(B.sf0, 0, b.sf0); q.writeBuffer(B.bed, 0, bed); q.writeBuffer(B.cell, 0, cell); q.writeBuffer(B.colx, 0, colx);
    q.writeBuffer(B.cs, 0, new Float32Array(3 * N));
    M.solidHost = b.solid; M.sfHost = b.sf; M.zsHost = b.zs.slice(); M.bedRange = [0, 0];
  }
  M.applyParams = function () {
    if (!M.grid) return;
    const g = M.grid, p = M.p, L = g.nx * g.dx, river = p.type !== 'wave';
    // river: water comes in between the inlet bed and the still-water level, and leaves between
    // the outlet bed and the tailwater depth above it, so inflow and outflow carry the same q
    const zIn = bedAt(0), zOut = bedAt(g.nx - 1);
    const hin = Math.max(p.h0, zIn + g.dx), hout = river ? zOut + Math.max(p.hout, g.dx) : p.h0;
    let S = 0, om = 0, wl = 0;
    if (!river && p.H > 0 && p.T > 0) { const w = pistonStroke(p.H, p.T, p.h0 - zIn); S = w.S; om = w.om; wl = w.L; }
    if (river) om = 1 / Math.max(2, 0.5 * L / Math.sqrt(G * Math.max(p.h0 - zIn, g.dx)));   // soft start
    M.wave = { S, om, L: wl };
    const sponge = river || p.farEnd === 'wall' ? 0 : Math.min(Math.max(wl, 0.15 * L), 0.4 * L);
    const P = { nx: g.nx, nz: g.nz, dx: g.dx, dt: M.dt, g: G, mode: river ? 0 : 1,
      uin: river ? p.q / (hin - zIn) : 0, hin, uout: river ? p.q / Math.max(hout - zOut, g.dx) : 0, hout, S, om, sx0: L - sponge, srate: 40 / Math.max(p.T, 0.5),
      zin: zIn, zout: zOut, q: river ? p.q : 0, nu: NU_WATER, cs: M.turbulence === false ? 0 : (M.csSmag || CS_SMAG),
      amp: river ? 0 : 0.5 * (p.H || 0), absorb: !river && p.absorb !== false && p.absorb !== 0 ? 1 : 0 };
    M.P = P;
    if (M.ok && M.S) {
      writeP(M.S.P0, P);
      const sp = new Float32Array(16), gp = GRAIN_D.map(grainProps);
      for (let k = 0; k < 3; k++) { sp[k] = GRAIN_D[k]; sp[3 + k] = gp[k].ws; sp[6 + k] = gp[k].thc; }
      sp[9] = p.morfac || 10; sp[10] = SED.porosity; sp[11] = Math.tan(SED.repose * Math.PI / 180); sp[12] = SED.slope;
      sp[13] = p.sediment ? 1 : 0; sp[14] = river && p.feed !== false ? 1 : 0; sp[15] = SED.s - 1;   // supply: a river brings in what it carries (zero gradient) unless clear water is chosen; a paddle brings none
      M.device.queue.writeBuffer(M.S.SPU, 0, sp);
    }
  };

  // Fill still water to h0 (fractional top cell), zero velocity, time 0.
  M.gen = 0;
  M.reset = function () {
    // readbacks already in flight carry the old run: bumping the generation makes them drop their
    // result when they land, so a restart is not painted over by the bed or surface it replaced
    M.gen++; M.settle = 10; M.dtPrev = 0;
    M.t = 0; M.etaHost = null; M.plantHost = null; M.dyeOn = false; M.zsHost = null; M.bedRange = [0, 0]; M.colHost = null;
    if (M.S) { const pz = new Float32Array(8 * (M.S.nT + M.S.nF)); for (let j = 0; j < M.S.nT + M.S.nF; j++) pz[8 * j + 6] = -1; M.device.queue.writeBuffer(M.S.B.P, 0, pz);
      const ps = new Float32Array(8 * M.S.nS); for (let j = 0; j < M.S.nS; j++) ps[8 * j + 6] = -1; M.device.queue.writeBuffer(M.S.B.PS, 0, ps); }
    M.expClear = true; clearComb(); clearWires();
    if (M.S) M.device.queue.writeBuffer(M.S.B.dye, 0, new Float32Array(M.S.N));
    if (!M.ok || !M.S || !M.grid) return;
    const { nx, nz, dx } = M.grid, N = nx * nz, f = new Float32Array(N), sol = M.solidHost || new Uint32Array(N);
    const h0 = M.p.h0;
    for (let k = 0; k < nz; k++) { const fr = Math.min(Math.max((h0 - k * dx) / dx, 0), 1); if (fr <= 0) break; for (let i = 0; i < nx; i++) f[i + nx * k] = sol[i + nx * k] ? 0 : fr; }
    writeBed();
    const B = M.S.B, q = M.device.queue;
    q.writeBuffer(B.f, 0, f); q.writeBuffer(B.u, 0, new Float32Array(M.S.NU)); q.writeBuffer(B.w, 0, new Float32Array(M.S.NW)); q.writeBuffer(B.tb, 0, new Float32Array([0, M.p.h0, 0, 0]));
    // everything else the last run left in the water: suspended sand, dye in transit, turbulence,
    // the solver's working fields
    { const ce = M.device.createCommandEncoder();
      for (const n of ['cs', 'cs2', 'dye2', 'nt', 'u2', 'w2', 'uvA', 'uvB', 'wvA', 'wvB', 'uM', 'wM', 'flx', 'p', 'ust', 'ustK', 'qc', 'qb']) if (B[n]) ce.clearBuffer(B[n]);
      q.submit([ce.finish()]); }
    // k-omega starts at its floors (k 1e-8 m2/s2, omega 0.05 /s: nu_T 2e-7, a quiet flume)
    for (const [n, v0] of [['tk', 1e-8], ['tw', 0.05], ['tk2', 1e-8], ['tw2', 0.05]]) if (B[n]) q.writeBuffer(B[n], 0, new Float32Array(N).fill(v0));
    // the start volume, with each cell's open share (cut cells in the surface row are refilled by fillCut below: a hair off here)
    let v = 0; const sfh = M.sfHost; for (let c = 0; c < N; c++) v += f[c] * (sfh ? 1 - sfh[c] : 1); M.vol0 = v * dx * dx; M.vol = M.vol0; M.vmax = 0;
    M.applyParams();
    // the cut cells take the open part below the still level (so still water starts level on a slope)
    const e = M.device.createCommandEncoder(), pass = e.beginComputePass(); run(pass, M.S.d.fillCut); run(pass, M.S.d.level); run(pass, M.S.d.surface); pass.end(); q.submit([e.finish()]);
  };

  function clearMG(enc) { for (const v of M.S.L) enc.clearBuffer(v.x); }
  function vcycle(pass) {
    const L = M.S.L, top = L.length - 1;
    for (let l = 0; l < top; l++) { run(pass, L[l].red); run(pass, L[l].black); run(pass, L[l].red); run(pass, L[l].black); run(pass, L[l].res); run(pass, L[l].restr); }
    for (let j = 0; j < 10; j++) { run(pass, L[top].red); run(pass, L[top].black); }
    for (let j = 0; j < 10; j++) { run(pass, L[top].black); run(pass, L[top].red); }
    for (let l = top - 1; l >= 0; l--) { run(pass, L[l].prol); run(pass, L[l].black); run(pass, L[l].red); run(pass, L[l].black); run(pass, L[l].red); }
  }
  function encodePressure(enc) {
    const d = M.S.d;
    let pass = enc.beginComputePass(); run(pass, d.rhs); for (const v of M.S.L.slice(0, -1)) run(pass, v.coarsen); pass.end();
    clearMG(enc);
    pass = enc.beginComputePass(); vcycle(pass); run(pass, d.dotZR); run(pass, d.fin0); pass.end();
    enc.copyBufferToBuffer(M.S.B.z, 0, M.S.B.s, 0, M.S.N * 4);
    for (let it = 0; it < (M.kcg || K_CG); it++) {
      pass = enc.beginComputePass(); run(pass, d.applyA); run(pass, d.dotSQ); run(pass, d.finSQ); run(pass, d.alpha); run(pass, d.updPR); pass.end();
      clearMG(enc);
      pass = enc.beginComputePass(); vcycle(pass); run(pass, d.dotZR); run(pass, d.fin4); run(pass, d.beta); run(pass, d.updS); pass.end();
    }
  }
  function encodeStep(enc, n) {
    const d = M.S.d, B = M.S.B;
    let pass = enc.beginComputePass();
    run(pass, d.level); run(pass, d.surface); run(pass, d.classify); run(pass, d.validU); run(pass, d.validW);
    run(pass, d.exUab); run(pass, d.exUba); run(pass, d.exUab); run(pass, d.exWab); run(pass, d.exWba); run(pass, d.exWab);
    pass.end();
    enc.copyBufferToBuffer(B.u2, 0, B.u, 0, M.S.NU * 4); enc.copyBufferToBuffer(B.w2, 0, B.w, 0, M.S.NW * 4);
    pass = enc.beginComputePass(); run(pass, d.bcU); run(pass, d.bcW);
    if (M.advection === 'sl') { run(pass, d.advU); run(pass, d.advW); pass.end(); }
    else if (M.maccormack === false) { run(pass, d.advFU); run(pass, d.advFW); pass.end(); }
    else {
      run(pass, d.advFU); run(pass, d.advFW); run(pass, d.macU); run(pass, d.macW); pass.end();
      enc.copyBufferToBuffer(B.uM, 0, B.u2, 0, M.S.NU * 4); enc.copyBufferToBuffer(B.wM, 0, B.w2, 0, M.S.NW * 4);
    }
    enc.copyBufferToBuffer(B.u2, 0, B.u, 0, M.S.NU * 4); enc.copyBufferToBuffer(B.w2, 0, B.w, 0, M.S.NW * 4);
    pass = enc.beginComputePass(); run(pass, d.spongeU); run(pass, d.spongeW); run(pass, d.bcU); run(pass, d.bcW); run(pass, d.wallUst);
    if (M.komega) { run(pass, d.kw); pass.end(); enc.copyBufferToBuffer(B.tk2, 0, B.tk, 0, M.S.N * 4); enc.copyBufferToBuffer(B.tw2, 0, B.tw, 0, M.S.N * 4); pass = enc.beginComputePass(); run(pass, d.kwWall); run(pass, d.kwNut); }
    else run(pass, d.nut);
    run(pass, d.diffU); run(pass, d.diffW); pass.end();
    enc.copyBufferToBuffer(B.u2, 0, B.u, 0, M.S.NU * 4); enc.copyBufferToBuffer(B.w2, 0, B.w, 0, M.S.NW * 4);
    pass = enc.beginComputePass(); if (M.hasPlants) run(pass, d.plantBend); run(pass, d.dragU); run(pass, d.dragW); run(pass, d.bcU); run(pass, d.bcW); run(pass, d.classify); run(pass, d.apU); run(pass, d.apW); pass.end();
    encodePressure(enc);
    pass = enc.beginComputePass();
    run(pass, d.projU); run(pass, d.projW); run(pass, d.bcU); run(pass, d.bcW);
    run(pass, d.validU); run(pass, d.validW); run(pass, d.exUab); run(pass, d.exUba); run(pass, d.exWab); run(pass, d.exWba);
    run(pass, d.bcU); run(pass, d.bcW);
    pass.end();
    enc.copyBufferToBuffer(B.f, 0, B.f0, 0, M.S.N * 4);
    pass = enc.beginComputePass();
    if (n & 1) { run(pass, d.fluxX); run(pass, d.updX); run(pass, d.fluxZ); run(pass, d.updZ); }
    else { run(pass, d.fluxZ); run(pass, d.updZ); run(pass, d.fluxX); run(pass, d.updX); }
    run(pass, d.tick);
    if (M.bubbles === true && n % (M.bubEvery || BUB_EVERY) === 0) { run(pass, d.level); run(pass, d.classify); run(pass, d.skyInit); for (let r = 0; r < SKY_SWEEPS; r++) { run(pass, d.skyCol); run(pass, d.skyRow); } run(pass, d.bubRise); }
    if (M.dyeOn) { run(pass, d.level); run(pass, d.classify); run(pass, d.dyeAdv); pass.end(); enc.copyBufferToBuffer(B.dye2, 0, B.dye, 0, M.S.N * 4); pass = enc.beginComputePass(); }
    if (M.p.sediment) {
      pass.end(); enc.copyBufferToBuffer(B.ustK, 0, B.eta, M.grid.nx * 4, M.grid.nx * 4); pass = enc.beginComputePass();
      run(pass, d.level); run(pass, d.surface); run(pass, d.classify); run(pass, d.sedShear); run(pass, d.susAdv);
      pass.end(); enc.copyBufferToBuffer(B.cs2, 0, B.cs, 0, M.S.N * 12); pass = enc.beginComputePass();
      run(pass, d.susBed); run(pass, d.sedFlux); run(pass, d.sedExner);
      for (let a = 0; a < 4; a++) { run(pass, d.sedAvalR); run(pass, d.sedAvalB); }
      run(pass, d.sedCells); run(pass, d.bedCells); run(pass, d.colWater); run(pass, d.geoC); run(pass, d.clearSolid); run(pass, d.geoU); run(pass, d.geoW); run(pass, d.packG);
    }
    pass.end();
  }
  function encodeDiag(enc) {
    const d = M.S.d, pass = enc.beginComputePass();
    run(pass, d.level); run(pass, d.surface); run(pass, d.classify); run(pass, d.speed); run(pass, d.redMax); run(pass, d.finMax); run(pass, d.wvol); run(pass, d.redVol); run(pass, d.finVol);
    pass.end();
  }

  // Time step from the last measured top speed (one frame late, which is fine at CFL 0.4).
  function chooseDt() {
    const g = M.grid, c = Math.sqrt(G * Math.max(M.p.h0, g.dx));
    const vin = M.P ? Math.max(M.P.uin, M.P.uout, 0.5 * M.P.S * M.P.om) : 0;
    // the top speed is read back a frame late: allow for it growing by a quarter and by what gravity
    // can add over one frame's model time (audit I7: a removed wall reached Courant 4.9)
    const fr = M.stepsFrame && M.dt ? M.stepsFrame * M.dt : 0;
    // just after a restart or an edit nothing is known yet: assume the long-wave speed of the flume's height
    const vset = M.settle > 0 ? Math.sqrt(G * g.nz * g.dx) : 0;
    const vref = Math.max(1.25 * M.vmax + 3 * G * fr, vin, 0.3 * c, vset, 0.05);   // the read-back can be a few frames old
    return Math.min(CFL * g.dx / vref, 0.05);
  }

  // Advance the flume by about dtWall x speed of model time, at most maxSteps steps.
  M.frame = function (dtWall, running) {
    if (!M.ok || !M.S) return;
    M.frameNo++;
    if (running && !M.busy) {
      { const dn = chooseDt(); M.dt = M.dtPrev ? Math.min(dn, 2 * M.dtPrev) : dn; M.dtPrev = M.dt; } M.applyParams();   // the step may at most double from frame to frame
      const want = Math.min(dtWall, 0.05) * (M.p.speed || 1);
      // never queue more than about 40 ms of GPU work in one frame (a slow GPU must not trip
      // the browser's watchdog); the first frame does one step to measure
      const budget = M.msStep > 0 ? Math.max(1, Math.floor((M.budgetMs || 40) / M.msStep)) : 1;   // M.budgetMs: a recording that waits for the GPU anyway can allow more
      // just after a restart or an edit the flow can change fast: single steps until the speed is known
      const n = M.settle > 0 ? 1 : Math.max(1, Math.min(M.maxSteps || 10, budget, Math.ceil(want / M.dt)));
      if (M.settle > 0) M.settle--;
      const enc = M.device.createCommandEncoder();
      for (let j = 0; j < n; j++) encodeStep(enc, M.stepCount = (M.stepCount || 0) + 1);
      encodeDiag(enc);
      M.device.queue.submit([enc.finish()]);
      M.t += n * M.dt; M.stepsFrame = n; M.lastAdvance = n * M.dt;
      M.busy = true; const t0 = performance.now();
      M.device.queue.onSubmittedWorkDone().then(() => { M.msStep = (performance.now() - t0) / n; M.busy = false; }, () => { M.busy = false; });
    }
    if (!M.readBusy) readScalars();                // every frame: the step follows the flow without lag
    if (M.wantSection && M.frameNo % 10 === 3 && !M.colBusy) readColumns();
    // particles once a frame, by the model time this frame advanced (0 when paused)
    M.stepParticles(running && M.lastAdvance ? M.lastAdvance : 0);
    M.lastAdvance = 0;
    if (M.watching && M.frameNo % 2 === 0 && !M.etaBusy) readSurface();
    if (M.p.sediment && running && M.frameNo % 30 === 0 && !M.bedBusy) readBed();
    if (M.hasPlants && running && M.frameNo % 3 === 0 && !M.plantBusy) readPlants();
  };
  // the moving bed, for drawing: which cells are sediment, their mix and deposit time
  function readBed() {
    if (!M.S || !M.bed0) return;
    M.bedBusy = true; const gen = M.gen;
    const B = M.S.B, names = ['sedm', 'cell', 'bed'], st = {}, e = M.device.createCommandEncoder();
    for (const n of names) { st[n] = M.device.createBuffer({ size: B[n].size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); e.copyBufferToBuffer(B[n], 0, st[n], 0, B[n].size); }
    M.device.queue.submit([e.finish()]);
    Promise.all(names.map(n => st[n].mapAsync(GPUMapMode.READ))).then(() => {
      if (gen !== M.gen) { for (const n of names) { st[n].unmap(); st[n].destroy(); } M.bedBusy = false; return; }
      const N = M.grid.nx * M.grid.nz, solid = new Uint32Array(st.sedm.getMappedRange().slice(0, N * 4));
      const cell = new Float32Array(st.cell.getMappedRange().slice(0, 4 * N * 4)), bed = new Float32Array(st.bed.getMappedRange().slice(0, 3 * M.grid.nx * 4));
      const comp = new Float32Array(3 * N), tdep = new Float32Array(N), zs = new Float32Array(M.grid.nx);
      for (let c = 0; c < N; c++) { comp[3 * c] = cell[4 * c]; comp[3 * c + 1] = cell[4 * c + 1]; comp[3 * c + 2] = cell[4 * c + 2]; tdep[c] = cell[4 * c + 3]; }
      for (let i = 0; i < zs.length; i++) zs[i] = bed[3 * i];
      for (const n of names) { st[n].unmap(); st[n].destroy(); }
      const m0 = M.bed0.mat, mat = new Uint8Array(N);
      for (let c = 0; c < N; c++) mat[c] = m0[c] === 1 ? 1 : solid[c] ? 4 : (m0[c] === 4 ? 0 : m0[c]);
      let lo = 0, hi = 0; for (let i = 0; i < zs.length; i++) if (M.bed0.zs[i] >= 0) { const d = zs[i] - M.bed0.zs[i]; lo = Math.min(lo, d); hi = Math.max(hi, d); }
      M.zsHost = zs; M.bedRange = [lo, hi];
      if (M.api && M.api.bedChanged) M.api.bedChanged({ mat, comp, tdep, zs, zfix: M.bed0.zfix });
      M.bedBusy = false;
    }, () => { M.bedBusy = false; });
  }
  // the dye comb: 14 release points, rings of 600 (10 s of filament at one emission per 1/60 s of
  // model time); every 10th particle is a pulse mark (Marey's chronograph), so the spacing of the
  // marks along a filament is its speed
  // a view preset's look: particles ('both' | 'foam' | 'tracers' | 'off') and water colour ('depth' | 'speed')
  M.setLook = function (look) {
    if (look.particles) { M.particles = look.particles !== 'off'; M.drawKinds = look.particles; const el = document.getElementById('m-part'); if (el) el.value = look.particles; }
    if (look.colour) { M.colorMode = look.colour === 'speed' ? 1 : 0; const el = document.getElementById('m-color'); if (el) el.value = String(M.colorMode); }
  };
  M.comb = { on: false, x: null, n: -1, count: 0, acc: 0 };
  M.setComb = function (x) { M.comb.x = x; clearComb(); };
  function clearComb() {
    M.comb.n = -1; M.comb.count = 0; M.comb.acc = 0;
    if (M.S) { const z = new Float32Array(4 * COMB.S * COMB.M); for (let j = 0; j < COMB.S * COMB.M; j++) z[4 * j + 2] = -1; M.device.queue.writeBuffer(M.S.B.CB, 0, z); }
  }
  M.combX = function () {
    if (M.comb.x != null) return M.comb.x;
    return M.grid ? (M.p.type === 'wave' ? 0.3 : 0.04) * M.grid.nx * M.grid.dx : null;
  };
  function stepComb(dtp) {
    if (!M.comb.on || !(dtp > 0)) return;
    const C = M.comb; C.acc += dtp;
    const k = Math.min(8, Math.floor(C.acc / COMB.te)); C.acc -= k * COMB.te;
    const xs = M.combX(), parts = Math.max(k, 1);
    for (let j = 0; j < parts; j++) {
      const emit = j < k ? 1 : 0;
      if (emit) { C.n = (C.n + 1) % COMB.M; C.count++; }
      M.device.queue.writeBuffer(M.S.CU, 0, new Float32Array([dtp / parts, emit, Math.max(C.n, 0), xs, COMB.S, COMB.M, C.count, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
      const e = M.device.createCommandEncoder(), ps = e.beginComputePass(); run(ps, M.S.d.combStep); ps.end(); M.device.queue.submit([e.finish()]);
    }
  }
  // bubble wires: up to four, placed by the interface; a release every Tr seconds, Tr chosen so a
  // timeline moves about a quarter depth between releases (waves: an eighth of a period)
  M.wires = { on: false, xs: [], n: -1, count: 0, acc: 0 };
  M.setWires = function (xs) { M.wires.xs = xs.slice(0, WIRE.W); clearWires(); };
  M.wireXs = function () {
    if (M.wires.xs.length) return M.wires.xs;
    return M.grid ? [(M.p.type === 'wave' ? 0.3 : 0.25) * M.grid.nx * M.grid.dx] : [];
  };
  M.wireInterval = function () {
    const p = M.p, h = Math.max(p.h0 - (M.P ? M.P.zin : 0), M.grid ? 4 * M.grid.dx : 0.05);
    if (p.type === 'wave') return Math.max(0.05, (p.T || 2) / 8);
    return Math.min(3, Math.max(0.08, 0.25 * h / Math.max(p.q / h, 0.02)));
  };
  function clearWires() {
    M.wires.n = -1; M.wires.count = 0; M.wires.acc = 1e9;   // release at once on the next step
    if (M.S) { const z = new Float32Array(4 * WIRE.W * WIRE.R * WIRE.K); for (let j = 0; j < WIRE.W * WIRE.R * WIRE.K; j++) z[4 * j + 2] = -1; M.device.queue.writeBuffer(M.S.B.WB, 0, z); }
  }
  function stepWires(dtp) {
    if (!M.wires.on || !(dtp > 0)) return;
    const Wr = M.wires, xs = M.wireXs(), Tr = M.wireInterval();
    Wr.acc = Math.min(Wr.acc + dtp, Tr + dtp);
    const rel = Wr.acc >= Tr ? 1 : 0; if (rel) { Wr.acc = 0; Wr.n = (Wr.n + 1) % WIRE.R; Wr.count++; }
    const u = new Float32Array(16); u.set([dtp, rel, Math.max(Wr.n, 0), 0, xs.length, WIRE.R, WIRE.K, 0]); for (let j = 0; j < xs.length; j++) u[8 + j] = xs[j];
    M.device.queue.writeBuffer(M.S.WU, 0, u);
    const e = M.device.createCommandEncoder(), ps = e.beginComputePass(); run(ps, M.S.d.wireStep); ps.end(); M.device.queue.submit([e.finish()]);
  }
  M.stepParticles = function (dtp) {
    if (!M.ok || !M.S || M.particles === false) return;
    M.pFrame = (M.pFrame || 0) + 1;
    const hh = Math.max(M.p.h0 - (M.P ? M.P.zin : 0), M.grid.dx);
    M.device.queue.writeBuffer(M.S.PU, 0, new Float32Array([dtp, M.t, M.pFrame, M.S.nT, M.S.nF, hh, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    const e = M.device.createCommandEncoder(), ps = e.beginComputePass(); run(ps, M.S.d.partStep);
    if (M.streak) { M.device.queue.writeBuffer(M.S.PU2, 0, new Float32Array([dtp, M.t, M.pFrame, M.S.nS, 0, hh, 7919, 0, 0, 0, 0, 0, 0, 0, 0, 0])); run(ps, M.S.d.partStepS); }
    ps.end(); M.device.queue.submit([e.finish()]);
    M.pAdvance = (M.pAdvance || 0) + dtp;          // model time the exposure has to take in at the next draw
    stepComb(dtp); stepWires(dtp);
  };
  // dye tool: release dye in a disc at (x, z) of radius r (m)
  M.injectDye = function (x, z, r) {
    if (!M.ok || !M.S) return;
    M.device.queue.writeBuffer(M.S.DIU, 0, new Float32Array([x, z, r, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    const e = M.device.createCommandEncoder(), pass = e.beginComputePass(); run(pass, M.S.d.dyeInject); pass.end(); M.device.queue.submit([e.finish()]);
    M.dyeOn = true;
  };
  M.clearDye = function () { if (M.S) M.device.queue.writeBuffer(M.S.B.dye, 0, new Float32Array(M.S.N)); M.dyeOn = false; };
  // plants' bend per column, for drawing the stems
  M.plantSample = function () { return M.hasPlants ? M.plantHost : null; };
  function readPlants() {
    if (!M.S) return;
    M.plantBusy = true; const B = M.S.B.po, n = M.grid.nx, gen = M.gen;
    const st = M.device.createBuffer({ size: B.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = M.device.createCommandEncoder(); e.copyBufferToBuffer(B, 0, st, 0, B.size); M.device.queue.submit([e.finish()]);
    st.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(st.getMappedRange().slice(0, 2 * n * 4)); st.unmap(); st.destroy();
      if (gen !== M.gen) { M.plantBusy = false; return; }
      const le = new Float32Array(n), dir = new Float32Array(n); for (let i = 0; i < n; i++) { le[i] = a[2 * i]; dir[i] = a[2 * i + 1]; }
      M.plantHost = { le, dir }; M.plantBusy = false;
    }, () => { M.plantBusy = false; });
  }
  // gauges: the surface height per column, read back every other frame while gauges exist
  M.watchSurface = function (on) { M.watching = !!on; };
  M.surfaceSample = function () { return M.etaHost || null; };
  M.gaugeWindow = function () { return M.p.type === 'wave' ? Math.max(3 * (M.p.T || 2), 6) : 10; };
  function readSurface() {
    if (!M.S) return;
    M.etaBusy = true; const t = M.t, n = M.grid.nx, B = M.S.B.eta, gen = M.gen;
    const st = M.device.createBuffer({ size: B.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = M.device.createCommandEncoder(); e.copyBufferToBuffer(B, 0, st, 0, B.size); M.device.queue.submit([e.finish()]);
    st.mapAsync(GPUMapMode.READ).then(() => {
      if (gen === M.gen) M.etaHost = { t, eta: new Float32Array(st.getMappedRange().slice(0, n * 4)), dx: M.grid.dx };
      st.unmap(); st.destroy(); M.etaBusy = false;
    }, () => { M.etaBusy = false; });
  }
  // the measured section's columns: q, h, eta, smoothed in model time (tau a few seconds, so the
  // energy line shows the steady state, not every eddy)
  function readColumns() {
    if (!M.S) return;
    M.colBusy = true; const gen = M.gen, t = M.t, n = M.grid.nx, B = M.S.B;
    const st = M.device.createBuffer({ size: B.egl.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = M.device.createCommandEncoder(), ps = e.beginComputePass(); run(ps, M.S.d.colQ); ps.end();
    e.copyBufferToBuffer(B.egl, 0, st, 0, B.egl.size); M.device.queue.submit([e.finish()]);
    st.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(st.getMappedRange().slice(0, 4 * n * 4)); st.unmap(); st.destroy(); M.colBusy = false;
      if (gen !== M.gen) return;
      const H = M.colHost;
      const wetNow = (i) => a[3 * i + 1] > 2 * M.grid.dx && a[3 * i + 2] > 0;
      if (!H || H.n !== n) { M.colHost = { n, t, q: new Float32Array(n), h: new Float32Array(n), eta: new Float32Array(n), al: new Float32Array(n).fill(1), wet: new Float32Array(n), w: 0 }; for (let i = 0; i < n; i++) { M.colHost.q[i] = a[3 * i]; M.colHost.h[i] = a[3 * i + 1]; M.colHost.eta[i] = a[3 * i + 2]; M.colHost.wet[i] = wetNow(i) ? 1 : 0; } return; }
      const tau = M.p.type === 'wave' ? 3 * Math.max(M.p.T || 2, 0.5) : 3.0, al = 1 - Math.exp(-Math.max(t - H.t, 0) / tau);
      if (al <= 0) return;
      for (let i = 0; i < n; i++) {
        const wt = wetNow(i); H.wet[i] += al * ((wt ? 1 : 0) - H.wet[i]);
        if (!wt) continue;                       // a dry moment says nothing about the mean surface
        if (H.eta[i] <= 0) { H.q[i] = a[3 * i]; H.h[i] = a[3 * i + 1]; H.eta[i] = a[3 * i + 2]; H.al[i] = a[3 * n + i]; continue; }
        H.q[i] += al * (a[3 * i] - H.q[i]); H.h[i] += al * (a[3 * i + 1] - H.h[i]); H.eta[i] += al * (a[3 * i + 2] - H.eta[i]); H.al[i] += al * (a[3 * n + i] - H.al[i]);
      }
      H.t = t; H.w = Math.min(1, H.w + al);
    }, () => { M.colBusy = false; });
  }
  // Lines for the measured section, in metres: named levels (horizontal), lines along the flume,
  // and marks (energy losses). River: tailwater, the energy line E = eta + alpha U^2/2g (alpha from the
  // column's velocity profile, audit stage 8), and the critical
  // depth over the bed; wave: still water, nominal crest and trough, and the mean water level.
  M.sectionLines = function () {
    if (!M.ok || !M.grid) return null;
    const g = M.grid, p = M.p, river = p.type !== 'wave', out = { levels: [], lines: [], marks: [] };
    if (river) out.levels.push({ z: bedAt(g.nx - 1) + Math.max(p.hout, g.dx), label: 'tailwater', style: 'tail' });
    else {
      out.levels.push({ z: p.h0, label: 'still water', style: 'still' });
      if (p.H > 0) { out.levels.push({ z: p.h0 + p.H / 2, label: 'wave crest', style: 'faint' }); out.levels.push({ z: p.h0 - p.H / 2, label: 'wave trough', style: 'faint' }); }
    }
    const H = M.colHost; if (!H || H.w < 0.3) return out;
    const n = g.nx, dx = g.dx, ok = (i) => H.wet[i] > 0.9 && H.h[i] > 2 * dx && H.eta[i] > 0;
    // smooth over a few cells
    const sm = (a, r) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) { let s = 0, c = 0; for (let j = Math.max(0, i - r); j <= Math.min(n - 1, i + r); j++) if (ok(j)) { s += a[j]; c++; } o[i] = c ? s / c : NaN; } return o; };
    const r = Math.max(2, Math.round(0.02 * n / 20));
    const eta = sm(H.eta, r), h = sm(H.h, r), q = sm(H.q, r);
    const poly = (f) => { const pts = []; let seg = []; for (let i = 0; i < n; i++) { const z = ok(i) ? f(i) : NaN; if (isFinite(z)) seg.push([(i + 0.5) * dx, z]); else if (seg.length) { if (seg.length > 2) pts.push(seg); seg = []; } } if (seg.length > 2) pts.push(seg); return pts; };
    if (river) {
      const aK = sm(H.al, r), E = new Float32Array(n); for (let i = 0; i < n; i++) { const U = q[i] / Math.max(h[i], dx); E[i] = eta[i] + (isFinite(aK[i]) ? aK[i] : 1) * U * U / (2 * G); }
      out.lines.push({ segs: poly((i) => E[i]), label: 'energy', style: 'energy' });
      const yc = Math.cbrt(Math.max(p.q, 0) ** 2 / G);
      if (yc > dx) out.lines.push({ segs: poly((i) => eta[i] - h[i] + yc), label: 'critical depth', style: 'critical' });
      // energy losses: across each stretch of rapidly varied flow (where the time-mean surface slopes
      // more than 2%: a jump, a drawdown over a crest, a plunge behind a block), the energy line's
      // drop from just before to just after it; smooth stretches (friction only) are not marked
      let hm = 0, cnt = 0; for (let i = 0; i < n; i++) if (ok(i)) { hm += h[i]; cnt++; } hm = cnt ? hm / cnt : 0;
      const steep = new Uint8Array(n);
      // slope over about half a depth (small ripples do not count); the inlet and outlet zones,
      // where the boundaries shape the surface, are left out
      let hx = 0; for (let i = 0; i < n; i++) if (ok(i)) hx = Math.max(hx, h[i]);
      const sw = Math.max(2, Math.round(0.5 * hm / dx)), e0 = Math.max(sw, Math.round(3 * hx / dx));
      for (let i = e0; i < n - e0; i++) if (ok(i - sw) && ok(i + sw) && Math.abs(eta[i + sw] - eta[i - sw]) / (2 * sw * dx) > 0.02) steep[i] = 1;
      const regs = []; let i0 = -1;
      for (let i = 0; i <= n; i++) { if (i < n && steep[i]) { if (i0 < 0) i0 = i; } else if (i0 >= 0) { regs.push([i0, i - 1]); i0 = -1; } }
      const gap = Math.max(2, Math.round(2 * hx / dx)), merged = [];     // the deep water's depth sets the scale (a long shallow jet must not)
      for (const r of regs) { const last = merged[merged.length - 1]; if (last && r[0] - last[1] <= gap) last[1] = r[1]; else merged.push(r.slice()); }
      const mg = Math.max(2, Math.round(0.5 * hm / dx)), thr = Math.max(0.04 * hm, 1e-3);
      const found = [];
      for (const [r0, r1] of merged) {
        let ia = Math.max(0, r0 - mg), ib = Math.min(n - 1, r1 + mg);
        while (ia < r0 && !isFinite(E[ia])) ia++; while (ib > r1 && !isFinite(E[ib])) ib--;
        if (!isFinite(E[ia]) || !isFinite(E[ib])) continue;
        const d = E[ia] - E[ib]; if (d <= thr) continue;
        // draw it where 90% of the loss happens (the ends of a long stretch are often friction only)
        let ja = ia, jb = ib;
        while (ja < ib && !(isFinite(E[ja]) && E[ia] - E[ja] >= 0.05 * d)) ja++;
        while (jb > ja && !(isFinite(E[jb]) && E[jb] - E[ib] >= 0.05 * d)) jb--;
        found.push({ ia: Math.max(ia, ja - 1), ib: Math.min(ib, jb + 1), d, Ea: E[ia], Eb: E[ib] });
      }
      found.sort((p1, p2) => p2.d - p1.d);
      for (const f of found.slice(0, 4)) out.marks.push({ x0: (f.ia + 0.5) * dx, x1: (f.ib + 0.5) * dx, z0: f.Ea, z1: f.Eb, label: 'ΔE ' + fmtM(f.d) });
    } else {
      out.lines.push({ segs: poly((i) => eta[i]), label: 'mean water level', style: 'mean' });
    }
    return out;
  };
  // the time-mean water surface (for the ghosts of earlier runs), as segments in metres; null until
  // the column average has settled
  M.meanSurface = function () {
    const H = M.colHost; if (!H || H.w < 0.3 || !M.grid) return null;
    const n = H.n, dx = M.grid.dx, segs = []; let seg = [];
    for (let i = 0; i < n; i++) { const ok = H.wet[i] > 0.9 && H.h[i] > 2 * dx && H.eta[i] > 0; if (ok) seg.push([(i + 0.5) * dx, H.eta[i]]); else if (seg.length) { if (seg.length > 2) segs.push(seg); seg = []; } }
    if (seg.length > 2) segs.push(seg);
    return segs;
  };
  function fmtM(m) { return m >= 1 ? m.toFixed(2) + ' m' : m >= 0.01 ? (m * 100).toFixed(1) + ' cm' : (m * 1000).toFixed(1) + ' mm'; }
  function readScalars() {
    M.readBusy = true; const gen = M.gen;
    const st = M.device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = M.device.createCommandEncoder(); e.copyBufferToBuffer(M.S.B.scal, 0, st, 0, 32); M.device.queue.submit([e.finish()]);
    st.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(st.getMappedRange().slice(0)); st.unmap(); st.destroy();
      if (gen !== M.gen) { M.readBusy = false; return; }
      if (isFinite(a[7])) M.vmax = a[7];
      if (isFinite(a[6]) && a[6] > 0) M.vol = a[6] * M.grid.dx * M.grid.dx;
      M.readBusy = false;
    }, () => { M.readBusy = false; });
  }

  M.render = function (view) {
    if (!M.ok || !M.S) return;
    if (M.readback && !view._rb) return renderReadback(view);
    if (!M.ctx && !view.target) return;
    if (!M.render_) {
      const module = M.device.createShaderModule({ code: RENDER });
      const p = M.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: M.format }] }, primitive: { topology: 'triangle-list' } });
      const U = M.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const B = M.S.B;
      const bg = M.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [U, B.f, B.solid, B.u, B.w, B.eta, B.dye, B.cs].map((b, j) => ({ binding: j, resource: { buffer: b } })) });
      const mp = M.device.createShaderModule({ code: RENDER_P });
      const pp = M.device.createRenderPipeline({ layout: 'auto', vertex: { module: mp, entryPoint: 'vs' },
        fragment: { module: mp, entryPoint: 'fs', targets: [{ format: M.format, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }] },
        primitive: { topology: 'triangle-list' } });
      const pbg = M.device.createBindGroup({ layout: pp.getBindGroupLayout(0), entries: [U, B.P].map((b, j) => ({ binding: j, resource: { buffer: b } })) });
      // foam takes the brighter of itself and what is under it instead of adding up: many overlapping
      // strokes made a solid white wall on a breaking face; now density shows as coverage (2026-11-29)
      const ppMax = M.device.createRenderPipeline({ layout: 'auto', vertex: { module: mp, entryPoint: 'vs' },
        fragment: { module: mp, entryPoint: 'fs', targets: [{ format: M.format, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'max' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'max' } } }] },
        primitive: { topology: 'triangle-list' } });
      const pbgMax = M.device.createBindGroup({ layout: ppMax.getBindGroupLayout(0), entries: [U, B.P].map((b, j) => ({ binding: j, resource: { buffer: b } })) });
      M.render_ = { p, U, bg, pp, pbg, ppMax, pbgMax };
    }
    const g = M.grid, r = view.dpr || 1;
    const v = new Float32Array([view.x0, view.z0, view.s * r, view.ve, view.cw * r, view.ch * r, g.dx, g.nx * g.dx, g.nx, g.nz, M.colorMode,
      g.nz * g.dx, M.t, Math.max(M.vmax, 0.05), Math.max(M.p.h0, g.dx), r]);
    M.device.queue.writeBuffer(M.render_.U, 0, v);
    const enc = M.device.createCommandEncoder();
    const tgt = view.target || M.ctx.getCurrentTexture();
    const exp = M.streak ? exposurePass(enc, view, tgt.width, tgt.height) : null;
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: tgt.createView(), loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
    pass.setPipeline(M.render_.p); pass.setBindGroup(0, M.render_.bg); pass.draw(3);
    if (exp) { pass.setPipeline(exp.p); pass.setBindGroup(0, exp.bg); pass.draw(3); }
    if (M.comb.on) {
      if (!M.render_.cp || M.render_.cpBuf !== M.S.B.CB) {
        const cm = M.device.createShaderModule({ code: COMB_LINE });
        const cp = M.render_.cp || M.device.createRenderPipeline({ layout: 'auto', vertex: { module: cm, entryPoint: 'vs' },
          fragment: { module: cm, entryPoint: 'fs', targets: [{ format: M.format, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } }] }, primitive: { topology: 'triangle-list' } });
        const cU = M.render_.cU || M.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        M.render_.cp = cp; M.render_.cU = cU; M.render_.cpBuf = M.S.B.CB;
        M.render_.cbg = M.device.createBindGroup({ layout: cp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: M.render_.U } }, { binding: 1, resource: { buffer: M.S.B.CB } }, { binding: 2, resource: { buffer: cU } }] });
      }
      M.device.queue.writeBuffer(M.render_.cU, 0, new Float32Array([Math.max(M.comb.n, 0), COMB.M, COMB.P, 0]));
      pass.setPipeline(M.render_.cp); pass.setBindGroup(0, M.render_.cbg); pass.draw(6, COMB.S * COMB.M);
    }
    if (M.wires.on) {
      if (!M.render_.wp || M.render_.wpBuf !== M.S.B.WB) {
        const wm = M.device.createShaderModule({ code: WIRE_LINE });
        const wp = M.render_.wp || M.device.createRenderPipeline({ layout: 'auto', vertex: { module: wm, entryPoint: 'vs' },
          fragment: { module: wm, entryPoint: 'fs', targets: [{ format: M.format, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } }] }, primitive: { topology: 'triangle-list' } });
        const wU = M.render_.wU || M.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        M.render_.wp = wp; M.render_.wU = wU; M.render_.wpBuf = M.S.B.WB;
        M.render_.wbg = M.device.createBindGroup({ layout: wp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: M.render_.U } }, { binding: 1, resource: { buffer: M.S.B.WB } }, { binding: 2, resource: { buffer: wU } }] });
      }
      M.device.queue.writeBuffer(M.render_.wU, 0, new Float32Array([Math.max(M.wires.n, 0), WIRE.R, WIRE.K, 0]));
      pass.setPipeline(M.render_.wp); pass.setBindGroup(0, M.render_.wbg); pass.draw(6, M.wireXs().length * WIRE.R * WIRE.K);
    }
    if (M.particles !== false) {
      // with the exposure on, its flakes replace the tracers; foam stays
      const k = exp ? 'foam' : M.drawKinds;
      if (k !== 'foam') { pass.setPipeline(M.render_.pp); pass.setBindGroup(0, M.render_.pbg); pass.draw(6, M.S.nT, 0, 0); }
      if (k !== 'tracers') { pass.setPipeline(M.render_.ppMax); pass.setBindGroup(0, M.render_.pbgMax); pass.draw(6, M.S.nF, 0, M.S.nT); }
    }
    pass.end();
    M.device.queue.submit([enc.finish()]);
  };
  // the exposure image: two float textures at the target's size, ping-ponged; cleared when the view
  // changes (it is drawn in screen space) or the flume restarts
  let EX = null;
  M.exposure = 1.0;
  function exposurePass(enc, view, W, H) {
    const dev = M.device, fmt = 'rgba16float';
    if (!EX || EX.W !== W || EX.H !== H || EX.fmt !== M.format) {
      if (EX) for (const t of EX.tex) t.destroy();
      const mk = () => dev.createTexture({ size: [W, H], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      const U = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const fm = dev.createShaderModule({ code: EXP_FADE }), lm = dev.createShaderModule({ code: EXP_LINE }), sm = dev.createShaderModule({ code: EXP_SHOW });
      const add = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
      const fade = dev.createRenderPipeline({ layout: 'auto', vertex: { module: fm, entryPoint: 'vs' }, fragment: { module: fm, entryPoint: 'fs', targets: [{ format: fmt }] }, primitive: { topology: 'triangle-list' } });
      const line = dev.createRenderPipeline({ layout: 'auto', vertex: { module: lm, entryPoint: 'vs' }, fragment: { module: lm, entryPoint: 'fs', targets: [{ format: fmt, blend: add }] }, primitive: { topology: 'triangle-list' } });
      const show = dev.createRenderPipeline({ layout: 'auto', vertex: { module: sm, entryPoint: 'vs' }, fragment: { module: sm, entryPoint: 'fs', targets: [{ format: M.format, blend: add }] }, primitive: { topology: 'triangle-list' } });
      const tex = [mk(), mk()];
      const fadeBG = tex.map((t) => dev.createBindGroup({ layout: fade.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.createView() }, { binding: 1, resource: { buffer: U } }] }));
      const showBG = tex.map((t) => dev.createBindGroup({ layout: show.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.createView() }, { binding: 1, resource: { buffer: U } }] }));
      const lineBG = dev.createBindGroup({ layout: line.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: M.render_.U } }, { binding: 1, resource: { buffer: M.S.B.PS } }, { binding: 2, resource: { buffer: U } }] });
      EX = { W, H, fmt: M.format, tex, U, fade, line, show, fadeBG, showBG, lineBG, cur: 0, key: '', buf: M.S.B.PS };
      M.expClear = true;
    }
    if (EX.buf !== M.S.B.PS) { EX.lineBG = dev.createBindGroup({ layout: EX.line.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: M.render_.U } }, { binding: 1, resource: { buffer: M.S.B.PS } }, { binding: 2, resource: { buffer: EX.U } }] }); EX.buf = M.S.B.PS; M.expClear = true; }
    const key = [view.x0, view.z0, view.s, view.ve, view.cw, view.ch, view.dpr].join(',');
    if (key !== EX.key) { EX.key = key; M.expClear = true; }
    const T = Math.max(M.exposure || 1, 0.02), adv = M.pAdvance || 0; M.pAdvance = 0;
    // light is added per model second (a particle crossing a pixel slowly exposes it more, as on film);
    // the exposure time sets how long light stays, and the tone curve keeps long exposures from burning out
    const decay = M.expClear ? 0 : Math.exp(-adv / T), k = (M.expLight || 40) * adv, gain = (M.expGain || 2.0) * 0.12 / (0.07 + T);    // stop down as the exposure lengthens
    M.expClear = false;
    dev.queue.writeBuffer(EX.U, 0, new Float32Array([decay, k, gain, 0]));
    const src = EX.cur, dst = 1 - src; EX.cur = dst;
    const p = enc.beginRenderPass({ colorAttachments: [{ view: EX.tex[dst].createView(), loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
    p.setPipeline(EX.fade); p.setBindGroup(0, EX.fadeBG[src]); p.draw(3);
    p.setPipeline(EX.line); p.setBindGroup(0, EX.lineBG); p.draw(6, M.S.nS);
    p.end();
    return { p: EX.show, bg: EX.showBG[dst] };
  }
  let rb = null;
  function renderReadback(view) {
    if (!M.rbCtx || (rb && rb.busy)) return;
    const r = view.dpr || 1, W = Math.round(view.cw * r), H = Math.round(view.ch * r);
    if (!rb || rb.W !== W || rb.H !== H) {
      if (rb) { rb.tex.destroy(); rb.buf.destroy(); }
      const bpr = Math.ceil(W * 4 / 256) * 256;
      rb = { W, H, bpr, busy: false,
        tex: M.device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }),
        buf: M.device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) };
    }
    M.render(Object.assign({}, view, { target: rb.tex, _rb: true }));
    const enc = M.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: rb.tex }, { buffer: rb.buf, bytesPerRow: rb.bpr }, [W, H]);
    M.device.queue.submit([enc.finish()]);
    rb.busy = true; const me = rb;
    me.buf.mapAsync(GPUMapMode.READ).then(() => {
      const src = new Uint8Array(me.buf.getMappedRange()), img = M.rbCtx.createImageData(W, H), d = img.data;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const o = y * me.bpr + x * 4, q = (y * W + x) * 4, a = src[o + 3];
        if (a) { const f = 255 / a; d[q] = src[o] * f; d[q + 1] = src[o + 1] * f; d[q + 2] = src[o + 2] * f; d[q + 3] = a; }
      }
      me.buf.unmap(); me.busy = false;
      M.rbCtx.putImageData(img, 0, 0);
    }, () => { me.busy = false; });
  }

  M.readouts = function () {
    if (!M.ok) return [['model', 'not running (no WebGPU)']];
    const g = M.grid, out = [
      ['time', M.t.toFixed(1) + ' s'],
      ['grid', g.nx + ' × ' + g.nz + ' (' + (g.dx * 100).toFixed(g.dx < 0.1 ? 1 : 0) + ' cm)'],
      ['top speed', M.vmax.toFixed(2) + ' m/s'],
      ['step', (M.dt * 1000).toFixed(1) + ' ms model, ' + M.msStep.toFixed(1) + ' ms GPU'],
      ['speed', (M.msStep > 0 ? Math.min(M.stepsFrame * M.dt / Math.max(M.stepsFrame * M.msStep / 1000, 1 / 60), 99) : 0).toFixed(2) + ' × real time'],
      ['water volume', (M.vol0 > 0 ? (100 * M.vol / M.vol0).toFixed(1) : '100') + ' % of start'],
    ];
    if (M.p.sediment) out.push(['bed', 'time ' + (M.t * (M.p.morfac || 10)).toFixed(0) + ' s, change ' + (M.bedRange[0] * 100).toFixed(1) + ' / +' + (M.bedRange[1] * 100).toFixed(1) + ' cm']);
    if (M.p.type === 'wave' && M.wave.L) {
      // cells across a wavelength: under about 50 a wave of ordinary height loses some height along the
      // flume (8% over 11 m at 49 cells, audit C2); a finer resolution helps
      const cells = Math.round(M.wave.L / g.dx);
      out.push(['wavelength', M.wave.L.toFixed(2) + ' m, ' + cells + ' cells (stroke ' + (M.wave.S * 100).toFixed(1) + ' cm)' + (cells < 50 ? ' · short for the grid: use a finer resolution' : '')]);
    }
    return out;
  };

  // For checks and the bench page: run n steps and wait; read a field back.
  M.debug = {
    async steps(n, dt) {
      if (dt) M.dt = dt; M.applyParams();
      for (let j = 0; j < n; j += 10) {
        const enc = M.device.createCommandEncoder();
        for (let q = 0; q < 10 && j + q < n; q++) encodeStep(enc, M.stepCount = (M.stepCount || 0) + 1);
        encodeDiag(enc); M.device.queue.submit([enc.finish()]);
        M.t += Math.min(10, n - j) * M.dt;
      }
      await M.device.queue.onSubmittedWorkDone();
    },
    write(name, data) { M.device.queue.writeBuffer(M.S.B[name], 0, data); },
    readBed() { readBed(); },                // start the page's bed readback (for the restart check)
    comb: () => COMB, wire: () => WIRE,
    async readColumns() { readColumns(); while (M.colBusy) await new Promise(r => setTimeout(r, 2)); },
    // the columns' discharge, water depth and surface as they are now (q, h, eta per column)
    async columns() { const e = M.device.createCommandEncoder(), ps = e.beginComputePass(); run(ps, M.S.d.colQ); ps.end(); M.device.queue.submit([e.finish()]); return (await M.debug.read('egl')).subarray(0, 3 * M.grid.nx); },
    async read(name) {
      const B = M.S.B[name], n = B.size / 4;
      const st = M.device.createBuffer({ size: B.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = M.device.createCommandEncoder(); e.copyBufferToBuffer(B, 0, st, 0, B.size); M.device.queue.submit([e.finish()]);
      await st.mapAsync(GPUMapMode.READ); const a = new Float32Array(st.getMappedRange().slice(0)); st.unmap(); st.destroy();
      return a.subarray(0, n);
    },
    async validateRender(width, height) {     // draw once into an offscreen texture (checks the shader compiles and binds)
      const fmt = 'rgba8unorm';
      M.format = M.format || fmt;
      const tex = M.device.createTexture({ size: [width, height], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const save = M.ctx; M.ctx = { getCurrentTexture: () => tex }; M.format = fmt; M.render_ = null;
      M.device.pushErrorScope('validation');
      M.render({ x0: 0, z0: 0, s: width / (M.grid.nx * M.grid.dx), ve: 1, cw: width, ch: height, dpr: 1 });
      const err = await M.device.popErrorScope();
      await M.device.queue.onSubmittedWorkDone();
      M.ctx = save; M.render_ = null; tex.destroy();
      return err ? err.message : null;
    },
    waveNumber, pistonStroke, SRC, RENDER, grainProps, SED, GRAIN_D,
  };

  registerModel(M);
})();
