/**
 * Surface interaction physics across all Adventure Lab sports:
 * - Analytical heightfield normals & 3D tangent-plane launches (SnowLab / Skate Lab)
 * - 3D inclined-plane gravity, normal reaction & Coulomb kinetic friction
 * - Airy ocean wave dispersion, shoaling & Iribarren breaker physics (SwellLab)
 * - Archimedes surfboard buoyancy & minimum volume solver (SwellLab)
 * - 3D polyline rail kinematics & coupled inverted-pendulum balance ODE (Skate Lab)
 */

import { STANDARD_GRAVITY_MS2 } from "./fidelity.js";
import type { ForceRegistry } from "./forces.js";
import { clamp, type Vec3 } from "./integrator.js";

export interface SurfaceSample {
  height: number;
  nx: number;
  ny: number;
  nz: number;
  slopeRad: number;
  slopeDeg: number;
}

const RAD_TO_DEG = 180 / Math.PI;

/**
 * Samples height and central finite-difference upward unit normal for y = h(x, z).
 * Pass `out` to avoid allocations in hot loops.
 */
export function sampleHeightfieldNormal(
  heightFn: (x: number, z: number) => number,
  x: number,
  z: number,
  eps = 0.05,
  out?: SurfaceSample
): SurfaceSample {
  const step = eps > 1e-6 ? eps : 0.05;
  const height = heightFn(x, z);
  const dhdx = (heightFn(x + step, z) - heightFn(x - step, z)) / (2 * step);
  const dhdz = (heightFn(x, z + step) - heightFn(x, z - step)) / (2 * step);

  const invLen = 1 / Math.hypot(-dhdx, 1, -dhdz);
  const nx = -dhdx * invLen;
  const ny = invLen;
  const nz = -dhdz * invLen;
  const slopeRad = Math.acos(clamp(ny, -1, 1));
  const slopeDeg = slopeRad * RAD_TO_DEG;

  if (out) {
    out.height = height;
    out.nx = nx;
    out.ny = ny;
    out.nz = nz;
    out.slopeRad = slopeRad;
    out.slopeDeg = slopeDeg;
    return out;
  }

  return { height, nx, ny, nz, slopeRad, slopeDeg };
}

/**
 * Computes exact vertical velocity v_y on a surface tangent plane with normal (nx, ny, nz)
 * by enforcing v · n = 0:
 *   v_y = -(n_x · v_x + n_z · v_z) / n_y
 */
export function computeTangentLaunchVy(
  vx: number,
  vz: number,
  nx: number,
  ny: number,
  nz: number
): number {
  if (Math.abs(ny) < 1e-6) return 0;
  return -(nx * vx + nz * vz) / ny;
}

export interface InclinedPlaneForcesResult {
  gravityN: number;
  normalN: number;
  frictionN: number;
  netFx: number;
  netFy: number;
  netFz: number;
  ax: number;
  ay: number;
  az: number;
}

/**
 * Computes exact 3D inclined-plane forces:
 * - Gravity:  F_g = (0, -m·g, 0)
 * - Normal:   F_N = (m·g·cosθ) · n  where cosθ = n_y
 * - Friction: F_f = -μ_k · F_N · v̂_tangent
 *
 * Pushes exact `gravity`, `normal`, and `friction` entries into `registry` when provided.
 */
export function computeInclinedPlaneForces(
  massKg: number,
  gravity: number,
  normal: Readonly<Vec3>,
  vx: number,
  vz: number,
  muKinetic: number,
  registry?: ForceRegistry,
  out?: InclinedPlaneForcesResult
): InclinedPlaneForcesResult {
  const nLen = Math.hypot(normal.x, normal.y, normal.z);
  const invN = nLen > 1e-12 ? 1 / nLen : 1;
  const nx = nLen > 1e-12 ? normal.x * invN : 0;
  const ny = nLen > 1e-12 ? normal.y * invN : 1;
  const nz = nLen > 1e-12 ? normal.z * invN : 0;

  const weightN = massKg * gravity;
  const fgx = 0;
  const fgy = -weightN;
  const fgz = 0;

  // Normal reaction magnitude F_N = m * g * cos(theta) = m * g * n_y
  const cosTheta = Math.max(0, ny);
  const normalN = weightN * cosTheta;
  const fnx = normalN * nx;
  const fny = normalN * ny;
  const fnz = normalN * nz;

  // Tangent velocity along the inclined plane
  const vy = computeTangentLaunchVy(vx, vz, nx, ny, nz);
  const speed = Math.hypot(vx, vy, vz);
  const mu = Math.max(0, muKinetic);
  const frictionN = speed > 1e-6 && mu > 0 ? mu * normalN : 0;

  let ffx = 0;
  let ffy = 0;
  let ffz = 0;
  if (frictionN > 0) {
    const invSpeed = 1 / speed;
    ffx = -frictionN * vx * invSpeed;
    ffy = -frictionN * vy * invSpeed;
    ffz = -frictionN * vz * invSpeed;
  }

  const netFx = fgx + fnx + ffx;
  const netFy = fgy + fny + ffy;
  const netFz = fgz + fnz + ffz;
  const invM = massKg > 1e-12 ? 1 / massKg : 0;

  if (registry) {
    const slopeDeg = Math.acos(clamp(cosTheta, -1, 1)) * RAD_TO_DEG;

    registry.addForce({
      id: "plane_gravity",
      kind: "gravity",
      label: "Gravity",
      fx: fgx,
      fy: fgy,
      fz: fgz,
      massKg,
      formula: "F_g = m·g",
      substituted: `F_g = ${massKg.toFixed(1)} × ${gravity.toFixed(2)} = ${weightN.toFixed(1)} N`
    });

    registry.addForce({
      id: "plane_normal",
      kind: "normal",
      label: "Normal",
      fx: fnx,
      fy: fny,
      fz: fnz,
      massKg,
      formula: "F_N = m·g·cos(θ)",
      substituted: `F_N = ${massKg.toFixed(1)} × ${gravity.toFixed(2)} × cos(${slopeDeg.toFixed(1)}°) = ${normalN.toFixed(1)} N`
    });

    if (frictionN > 0) {
      registry.addForce({
        id: "plane_friction",
        kind: "friction",
        label: "Kinetic Friction",
        fx: ffx,
        fy: ffy,
        fz: ffz,
        massKg,
        formula: "F_f = μ_k·F_N",
        substituted: `F_f = ${mu.toFixed(3)} × ${normalN.toFixed(1)} = ${frictionN.toFixed(1)} N`
      });
    }
  }

  const res = out ?? {
    gravityN: 0,
    normalN: 0,
    frictionN: 0,
    netFx: 0,
    netFy: 0,
    netFz: 0,
    ax: 0,
    ay: 0,
    az: 0
  };
  res.gravityN = weightN;
  res.normalN = normalN;
  res.frictionN = frictionN;
  res.netFx = netFx;
  res.netFy = netFy;
  res.netFz = netFz;
  res.ax = netFx * invM;
  res.ay = netFy * invM;
  res.az = netFz * invM;
  return res;
}

export type BreakerType = "spilling" | "peeling" | "plunging" | "surging";

export interface AiryWavePhysics {
  deepWavelengthM: number; // L_0 = g·T² / (2π)
  deepPhaseSpeedMs: number; // c_0 = g·T / (2π)
  deepGroupSpeedMs: number; // c_g0 = c_0 / 2
  shallowSpeedMs: number; // c = sqrt(g·(d + 0.38·H))
  linearShallowSpeedMs: number; // c_lin = sqrt(g·d)
  steepness: number; // H_0 / L_0
  iribarrenNumber: number; // ξ = tan(β) / sqrt(H_0 / L_0)
  breakerType: BreakerType;
}

/**
 * Exact Airy deep-water dispersion, shallow-water solitary wave speed,
 * and Iribarren surf-similarity breaker classification.
 */
export function computeAiryWavePhysics(
  swellHeightM: number,
  periodSec: number,
  reefDepthM: number,
  beachSlope: number,
  gravity = STANDARD_GRAVITY_MS2
): AiryWavePhysics {
  const T = Math.max(0.1, periodSec);
  const H0 = Math.max(0.01, swellHeightM);
  const d = Math.max(0.05, reefDepthM);
  const slope = Math.max(0.001, beachSlope);

  const twoPi = 2 * Math.PI;
  const deepWavelengthM = (gravity * T * T) / twoPi;
  const deepPhaseSpeedMs = (gravity * T) / twoPi;
  const deepGroupSpeedMs = 0.5 * deepPhaseSpeedMs;
  const shallowSpeedMs = Math.sqrt(gravity * (d + 0.38 * H0));
  const linearShallowSpeedMs = Math.sqrt(gravity * d);
  const steepness = H0 / deepWavelengthM;
  const iribarrenNumber = slope / Math.sqrt(steepness);

  let breakerType: BreakerType;
  if (iribarrenNumber < 0.5) {
    breakerType = "spilling";
  } else if (iribarrenNumber < 1.1) {
    breakerType = "peeling";
  } else if (iribarrenNumber < 3.3) {
    breakerType = "plunging";
  } else {
    breakerType = "surging";
  }

  return {
    deepWavelengthM,
    deepPhaseSpeedMs,
    deepGroupSpeedMs,
    shallowSpeedMs,
    linearShallowSpeedMs,
    steepness,
    iribarrenNumber,
    breakerType
  };
}

/**
 * Solves required swell period T (seconds) to achieve a target Iribarren number ξ:
 *   ξ = tan(β) / sqrt(H_0 / L_0), L_0 = g·T² / (2π)
 *   => T = (ξ / tan(β)) · sqrt(2π · H_0 / g)
 */
export function solvePeriodForIribarren(
  targetXi: number,
  beachSlope: number,
  swellHeightM: number,
  gravity = STANDARD_GRAVITY_MS2
): number {
  if (targetXi <= 0 || beachSlope <= 0 || swellHeightM <= 0 || gravity <= 0) {
    return 0;
  }
  return (targetXi / beachSlope) * Math.sqrt((2 * Math.PI * swellHeightM) / gravity);
}

export const SEAWATER_DENSITY_KG_M3 = 1025;

export interface SurfboardBuoyancy {
  volumeL: number;
  volumeM3: number;
  buoyantForceN: number; // F_B = ρ · V · g
  weightN: number; // F_g = m · g
  netForceN: number; // F_B - F_g
  supportRatio: number; // F_B / F_g
  supportPercent: number; // (F_B / F_g) * 100
  litersPerKg: number; // V_L / m
}

/**
 * Computes Archimedes surfboard buoyancy in seawater (default ρ = 1025 kg/m³).
 */
export function computeSurfboardBuoyancy(
  volumeL: number,
  massKg: number,
  seawaterDensity = SEAWATER_DENSITY_KG_M3,
  gravity = STANDARD_GRAVITY_MS2
): SurfboardBuoyancy {
  const vL = Math.max(0, volumeL);
  const m = Math.max(1e-6, massKg);
  const volumeM3 = vL / 1000;
  const buoyantForceN = seawaterDensity * volumeM3 * gravity;
  const weightN = m * gravity;
  const supportRatio = weightN > 0 ? buoyantForceN / weightN : 0;

  return {
    volumeL: vL,
    volumeM3,
    buoyantForceN,
    weightN,
    netForceN: buoyantForceN - weightN,
    supportRatio,
    supportPercent: supportRatio * 100,
    litersPerKg: vL / m
  };
}

/**
 * Solves minimum surfboard volume (Liters) required to support `targetSupportRatio`
 * (e.g. 0.50 for 50%) of a surfer's weight in seawater of density `seawaterDensity`:
 *   V_L = (targetSupportRatio · m · 1000) / ρ
 */
export function solveMinimumBoardVolumeL(
  massKg: number,
  targetSupportRatio: number,
  seawaterDensity = SEAWATER_DENSITY_KG_M3
): number {
  if (massKg <= 0 || targetSupportRatio <= 0 || seawaterDensity <= 0) return 0;
  return (targetSupportRatio * massKg * 1000) / seawaterDensity;
}

export interface PolylinePoint {
  x: number;
  y: number;
  z: number;
}

export interface PolylineSample {
  x: number;
  y: number;
  z: number;
  tx: number;
  ty: number;
  tz: number;
  t: number;
  arcLengthM: number;
  segmentIndex: number;
}

export interface PolylineNearestSample extends PolylineSample {
  distanceM: number;
}

/**
 * Samples a 3D polyline by normalized arc-length parameter `t` in [0, 1].
 */
export function samplePolylineAtT(
  points: readonly PolylinePoint[],
  t: number,
  out?: PolylineSample
): PolylineSample {
  const res = out ?? {
    x: 0,
    y: 0,
    z: 0,
    tx: 0,
    ty: 0,
    tz: -1,
    t: 0,
    arcLengthM: 0,
    segmentIndex: 0
  };

  const n = points.length;
  if (n === 0) return res;
  if (n === 1) {
    res.x = points[0].x;
    res.y = points[0].y;
    res.z = points[0].z;
    res.tx = 0;
    res.ty = 0;
    res.tz = -1;
    res.t = 0;
    res.arcLengthM = 0;
    res.segmentIndex = 0;
    return res;
  }

  // First pass: total arc length (zero allocation)
  let totalLen = 0;
  for (let i = 0; i < n - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    totalLen += Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
  }

  const clampedT = clamp(t, 0, 1);
  if (totalLen <= 1e-12) {
    res.x = points[0].x;
    res.y = points[0].y;
    res.z = points[0].z;
    res.tx = 0;
    res.ty = 0;
    res.tz = -1;
    res.t = clampedT;
    res.arcLengthM = 0;
    res.segmentIndex = 0;
    return res;
  }

  const targetDist = clampedT * totalLen;
  let accum = 0;

  for (let i = 0; i < n - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dz = b.z - a.z;
    const segLen = Math.hypot(dx, dy, dz);

    if (i === n - 2 || accum + segLen >= targetDist) {
      const localU =
        segLen > 1e-12 ? clamp((targetDist - accum) / segLen, 0, 1) : 0;
      const invSeg = segLen > 1e-12 ? 1 / segLen : 0;
      res.x = a.x + dx * localU;
      res.y = a.y + dy * localU;
      res.z = a.z + dz * localU;
      res.tx = dx * invSeg;
      res.ty = dy * invSeg;
      res.tz = dz * invSeg;
      res.t = clampedT;
      res.arcLengthM = targetDist;
      res.segmentIndex = i;
      return res;
    }

    accum += segLen;
  }

  return res;
}

/**
 * Finds the nearest point on a 3D polyline to `query`, returning exact position,
 * unit tangent, normalized arc-length `t`, `arcLengthM`, `segmentIndex`, and `distanceM`.
 */
export function findNearestOnPolyline(
  points: readonly PolylinePoint[],
  query: Readonly<Vec3>,
  out?: PolylineNearestSample
): PolylineNearestSample {
  const res = out ?? {
    x: 0,
    y: 0,
    z: 0,
    tx: 0,
    ty: 0,
    tz: -1,
    t: 0,
    arcLengthM: 0,
    segmentIndex: 0,
    distanceM: Infinity
  };

  const n = points.length;
  if (n === 0) return res;
  if (n === 1) {
    const p = points[0];
    res.x = p.x;
    res.y = p.y;
    res.z = p.z;
    res.tx = 0;
    res.ty = 0;
    res.tz = -1;
    res.t = 0;
    res.arcLengthM = 0;
    res.segmentIndex = 0;
    res.distanceM = Math.hypot(query.x - p.x, query.y - p.y, query.z - p.z);
    return res;
  }

  let totalLen = 0;
  let bestDistSq = Infinity;
  let bestX = points[0].x;
  let bestY = points[0].y;
  let bestZ = points[0].z;
  let bestTx = 0;
  let bestTy = 0;
  let bestTz = -1;
  let bestArc = 0;
  let bestSeg = 0;

  for (let i = 0; i < n - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dz = b.z - a.z;
    const segLenSq = dx * dx + dy * dy + dz * dz;
    const segLen = Math.sqrt(segLenSq);

    let u = 0;
    if (segLenSq > 1e-12) {
      u = clamp(
        ((query.x - a.x) * dx + (query.y - a.y) * dy + (query.z - a.z) * dz) /
          segLenSq,
        0,
        1
      );
    }

    const px = a.x + dx * u;
    const py = a.y + dy * u;
    const pz = a.z + dz * u;
    const ex = query.x - px;
    const ey = query.y - py;
    const ez = query.z - pz;
    const distSq = ex * ex + ey * ey + ez * ez;

    if (distSq < bestDistSq) {
      bestDistSq = distSq;
      bestX = px;
      bestY = py;
      bestZ = pz;
      const invSeg = segLen > 1e-12 ? 1 / segLen : 0;
      bestTx = dx * invSeg;
      bestTy = dy * invSeg;
      bestTz = dz * invSeg;
      bestArc = totalLen + segLen * u;
      bestSeg = i;
    }

    totalLen += segLen;
  }

  res.x = bestX;
  res.y = bestY;
  res.z = bestZ;
  res.tx = bestTx;
  res.ty = bestTy;
  res.tz = bestTz;
  res.t = totalLen > 1e-12 ? clamp(bestArc / totalLen, 0, 1) : 0;
  res.arcLengthM = bestArc;
  res.segmentIndex = bestSeg;
  res.distanceM = Math.sqrt(bestDistSq);
  return res;
}

export interface InvertedPendulumState {
  angle: number;
  angularVelocity: number;
  fallen: boolean;
}

export interface InvertedPendulumParams {
  instability: number; // k_instab (> 0, unstable inverted equilibrium)
  damping: number; // c (>= 0)
  steerTorque: number; // rider corrective torque u_steer
  perturbation?: number; // external noise/disturbance ε(t)
  maxAngle?: number; // bailout threshold (default 1.0 rad)
}

/**
 * Steps the linearized inverted-pendulum balance ODE used for rail grinds & manuals:
 *   φ'' = k_instab · φ - c · φ' + u_steer + ε(t)
 *
 * Uses 2nd-order Midpoint (RK2) integration and mutates `state` in place (zero-GC).
 */
export function stepInvertedPendulum(
  state: InvertedPendulumState,
  dt: number,
  params: InvertedPendulumParams
): InvertedPendulumState {
  if (!(dt > 0)) return state;

  const k = params.instability;
  const c = params.damping;
  const u = params.steerTorque + (params.perturbation ?? 0);
  const maxAngle = params.maxAngle ?? 1.0;

  const phi0 = state.angle;
  const w0 = state.angularVelocity;
  const a0 = k * phi0 - c * w0 + u;

  const halfDt = 0.5 * dt;
  const phiMid = phi0 + w0 * halfDt;
  const wMid = w0 + a0 * halfDt;
  const aMid = k * phiMid - c * wMid + u;

  state.angle = phi0 + wMid * dt;
  state.angularVelocity = w0 + aMid * dt;
  state.fallen = Math.abs(state.angle) >= maxAngle;
  if (state.fallen) {
    state.angle = clamp(state.angle, -maxAngle, maxAngle);
  }

  return state;
}
