/**
 * 3D ballistic kinematics, quadratic aerodynamic drag, trajectory prediction,
 * textbook kinematics solvers, and angular momentum conservation (L = I·ω).
 */

import type { ForceRegistry } from "./forces.js";
import { FIXED_STEP_DT, clamp, lerp, type Vec3 } from "./integrator.js";

export interface BallisticBody {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  massKg: number;
  dragAreaCdA: number;
  airDensity: number;
}

export interface BallisticStepWorkOut {
  dragWorkJ: number;
}

/**
 * Advances a 3D ballistic body by `dt` using 2nd-order Midpoint (RK2) integration
 * with exact gravity and optional 3D quadratic aerodynamic drag:
 *   F_D = -½ · ρ · CdA · |v| · v
 *
 * When drag is disabled or ρ = 0, midpoint integration is analytically exact
 * for constant-gravity parabolic trajectories to machine precision.
 * Pushes live `gravity` and `drag` vectors into `registry` when provided.
 */
export function stepBallisticBody(
  body: BallisticBody,
  dt: number,
  gravity: number,
  registry?: ForceRegistry,
  dragEnabled = true,
  workOut?: BallisticStepWorkOut
): void {
  if (!(dt > 0) || body.massKg <= 0) {
    if (workOut) workOut.dragWorkJ = 0;
    return;
  }

  const m = body.massKg;
  const invM = 1 / m;
  const vx0 = body.vx;
  const vy0 = body.vy;
  const vz0 = body.vz;

  const hasDrag =
    dragEnabled && body.airDensity > 0 && body.dragAreaCdA > 0;
  const kDrag = hasDrag ? 0.5 * body.airDensity * body.dragAreaCdA : 0;

  // Stage 1: forces & acceleration at t
  const speed0 = Math.hypot(vx0, vy0, vz0);
  const fdx0 = hasDrag ? -kDrag * speed0 * vx0 : 0;
  const fdy0 = hasDrag ? -kDrag * speed0 * vy0 : 0;
  const fdz0 = hasDrag ? -kDrag * speed0 * vz0 : 0;

  const ax0 = fdx0 * invM;
  const ay0 = -gravity + fdy0 * invM;
  const az0 = fdz0 * invM;

  // Stage 2: midpoint velocity & acceleration at t + dt/2
  const halfDt = 0.5 * dt;
  const vmx = vx0 + ax0 * halfDt;
  const vmy = vy0 + ay0 * halfDt;
  const vmz = vz0 + az0 * halfDt;

  const speedMid = Math.hypot(vmx, vmy, vmz);
  const fdxMid = hasDrag ? -kDrag * speedMid * vmx : 0;
  const fdyMid = hasDrag ? -kDrag * speedMid * vmy : 0;
  const fdzMid = hasDrag ? -kDrag * speedMid * vmz : 0;

  const axMid = fdxMid * invM;
  const ayMid = -gravity + fdyMid * invM;
  const azMid = fdzMid * invM;

  // Update position & velocity
  const dx = vmx * dt;
  const dy = vmy * dt;
  const dz = vmz * dt;

  body.x += dx;
  body.y += dy;
  body.z += dz;
  body.vx = vx0 + axMid * dt;
  body.vy = vy0 + ayMid * dt;
  body.vz = vz0 + azMid * dt;

  if (workOut) {
    workOut.dragWorkJ = fdxMid * dx + fdyMid * dy + fdzMid * dz;
  }

  if (registry) {
    const fgY = -m * gravity;
    registry.addForce({
      id: "ballistic_gravity",
      kind: "gravity",
      label: "Gravity",
      fx: 0,
      fy: fgY,
      fz: 0,
      massKg: m,
      formula: "F_g = m·g",
      substituted: `F_g = ${m.toFixed(1)} × ${gravity.toFixed(2)} = ${(m * gravity).toFixed(1)} N`
    });

    if (hasDrag && speed0 > 1e-6) {
      const fdMag = kDrag * speed0 * speed0;
      registry.addForce({
        id: "ballistic_drag",
        kind: "drag",
        label: "Air Drag",
        fx: fdx0,
        fy: fdy0,
        fz: fdz0,
        massKg: m,
        formula: "F_D = ½·ρ·CdA·v²",
        substituted: `F_D = 0.5 × ${body.airDensity.toFixed(3)} × ${body.dragAreaCdA.toFixed(2)} × ${speed0.toFixed(1)}² = ${fdMag.toFixed(1)} N`
      });
    }
  }
}

export interface PredictTrajectoryOptions {
  surfaceHeightFn?: (x: number, z: number) => number;
  dt?: number;
  maxTimeSec?: number;
  sampleIntervalSec?: number;
  massKg?: number;
  dragAreaCdA?: number;
  airDensity?: number;
  dragEnabled?: boolean;
}

export interface TrajectoryPrediction {
  points: Vec3[];
  flightTimeSec: number;
  apexHeightM: number;
  landingPoint: Vec3;
  horizontalRangeM: number;
}

/**
 * Simulates a 3D ballistic trajectory arc until landing on `surfaceHeightFn(x, z)`.
 * Uses linear interpolation on the landing substep for sub-millimeter precision.
 */
export function predictTrajectory(
  origin: Readonly<Vec3>,
  velocity: Readonly<Vec3>,
  gravity: number,
  opts: PredictTrajectoryOptions = {}
): TrajectoryPrediction {
  const surfaceHeightFn = opts.surfaceHeightFn ?? (() => 0);
  const dt = opts.dt && opts.dt > 0 ? opts.dt : FIXED_STEP_DT;
  const maxTimeSec = opts.maxTimeSec ?? 12;
  const sampleIntervalSec = opts.sampleIntervalSec ?? 0.05;
  const dragAreaCdA = opts.dragAreaCdA ?? 0;
  const airDensity = opts.airDensity ?? 1.225;
  const dragEnabled = opts.dragEnabled ?? dragAreaCdA > 0;

  const body: BallisticBody = {
    x: origin.x,
    y: origin.y,
    z: origin.z,
    vx: velocity.x,
    vy: velocity.y,
    vz: velocity.z,
    massKg: opts.massKg ?? 70,
    dragAreaCdA,
    airDensity
  };

  const points: Vec3[] = [{ x: origin.x, y: origin.y, z: origin.z }];
  let t = 0;
  let nextSampleT = sampleIntervalSec;
  let apexHeightM = origin.y;
  let prevX = body.x;
  let prevY = body.y;
  let prevZ = body.z;
  let prevClearance = prevY - surfaceHeightFn(prevX, prevZ);

  let landed = false;
  let landingPoint: Vec3 = { x: origin.x, y: origin.y, z: origin.z };
  let flightTimeSec = 0;

  const maxSteps = Math.ceil(maxTimeSec / dt);
  for (let step = 0; step < maxSteps; step++) {
    prevX = body.x;
    prevY = body.y;
    prevZ = body.z;
    prevClearance = prevY - surfaceHeightFn(prevX, prevZ);

    const prevVy = body.vy;
    stepBallisticBody(body, dt, gravity, undefined, dragEnabled);
    t += dt;

    // Exact apex check if vertical velocity crossed zero inside this substep
    if (prevVy > 0 && body.vy <= 0 && gravity > 0) {
      const tApexSub = prevVy / (prevVy - body.vy);
      const yApex = prevY + prevVy * (tApexSub * dt) - 0.5 * gravity * (tApexSub * dt) * (tApexSub * dt);
      if (yApex > apexHeightM) apexHeightM = yApex;
    }
    if (body.y > apexHeightM) {
      apexHeightM = body.y;
    }

    const groundY = surfaceHeightFn(body.x, body.z);
    const clearance = body.y - groundY;

    // Detect ground intersection once descending or passing below surface
    const canLand = step > 0 || prevClearance > 1e-6 || body.vy <= 0;
    if (canLand && clearance <= 0) {
      const denom = prevClearance - clearance;
      const alpha =
        denom > 1e-12 ? clamp(prevClearance / denom, 0, 1) : 1;
      const lx = lerp(prevX, body.x, alpha);
      const lz = lerp(prevZ, body.z, alpha);
      const ly = surfaceHeightFn(lx, lz);
      flightTimeSec = t - dt + alpha * dt;
      landingPoint = { x: lx, y: ly, z: lz };
      points.push(landingPoint);
      landed = true;
      break;
    }

    if (t + 1e-9 >= nextSampleT) {
      points.push({ x: body.x, y: body.y, z: body.z });
      nextSampleT += sampleIntervalSec;
    }
  }

  if (!landed) {
    flightTimeSec = t;
    landingPoint = { x: body.x, y: body.y, z: body.z };
    const last = points[points.length - 1];
    if (last.x !== landingPoint.x || last.y !== landingPoint.y || last.z !== landingPoint.z) {
      points.push(landingPoint);
    }
  }

  const horizontalRangeM = Math.hypot(
    landingPoint.x - origin.x,
    landingPoint.z - origin.z
  );

  return {
    points,
    flightTimeSec,
    apexHeightM,
    landingPoint,
    horizontalRangeM
  };
}

/**
 * Exact vertical takeoff velocity needed to reach `targetHeightM` under `gravity`:
 *   v_y = sqrt(2 · g · h)
 */
export function computeOllieVelocity(
  targetHeightM: number,
  gravity: number
): number {
  if (targetHeightM <= 0 || gravity <= 0) return 0;
  return Math.sqrt(2 * gravity * targetHeightM);
}

/**
 * Exact peak height reached from vertical velocity `ollieVy` under `gravity`:
 *   h = v_y² / (2 · g)
 */
export function computeOllieHeight(ollieVy: number, gravity: number): number {
  if (ollieVy <= 0 || gravity <= 0) return 0;
  return (ollieVy * ollieVy) / (2 * gravity);
}

/**
 * Minimum horizontal speed to clear a gap of length `gapM` with vertical drop `dropM`
 * (and optional upward ollie velocity `ollieVy`):
 *   t = (v_y + sqrt(v_y² + 2·g·Δy)) / g
 *   v_min = Δx / t
 */
export function computeHorizontalGapMinSpeed(
  dropM: number,
  gapM: number,
  gravity: number,
  ollieVy = 0
): number {
  if (gapM <= 0 || gravity <= 0) return 0;
  const disc = ollieVy * ollieVy + 2 * gravity * Math.max(0, dropM);
  if (disc <= 0) return 0;
  const flightTime = (ollieVy + Math.sqrt(disc)) / gravity;
  return flightTime > 1e-12 ? gapM / flightTime : 0;
}

/**
 * Textbook projectile range for launch speed `v0`, launch angle `angleDeg` above horizontal,
 * and optional elevation above landing `launchHeightM` (defaults to 0 for level ground):
 *   Level ground: R = (v_0² · sin(2α)) / g
 */
export function computeProjectileRange(
  v0: number,
  angleDeg: number,
  gravity: number,
  launchHeightM = 0
): number {
  if (v0 <= 0 || gravity <= 0) return 0;
  const rad = (angleDeg * Math.PI) / 180;
  if (launchHeightM === 0) {
    return (v0 * v0 * Math.sin(2 * rad)) / gravity;
  }
  const vx = v0 * Math.cos(rad);
  const vy = v0 * Math.sin(rad);
  const disc = vy * vy + 2 * gravity * launchHeightM;
  if (disc < 0) return 0;
  const t = (vy + Math.sqrt(disc)) / gravity;
  return Math.max(0, vx * t);
}

/**
 * Solves required launch speed `v0` for a level-ground projectile range `rangeM`
 * at launch angle `angleDeg`:
 *   v_0 = sqrt(R · g / sin(2α))
 */
export function computeSpeedForProjectileRange(
  rangeM: number,
  angleDeg: number,
  gravity: number
): number {
  if (rangeM <= 0 || gravity <= 0) return 0;
  const sin2a = Math.sin((2 * angleDeg * Math.PI) / 180);
  if (sin2a <= 1e-9) return 0;
  return Math.sqrt((rangeM * gravity) / sin2a);
}

export interface AngularMomentumState {
  angleRad: number;
  omegaRadS: number;
  inertiaBaseKgM2: number;
  inertiaTuckedKgM2: number;
  currentInertiaKgM2: number;
  angularMomentumKgM2S: number;
}

export function createAngularMomentumState(
  initialOmegaRadS: number,
  inertiaBaseKgM2 = 1.1,
  inertiaTuckedKgM2 = 0.5,
  initialTuck = 0
): AngularMomentumState {
  const tuck = clamp(initialTuck, 0, 1);
  const currentI = lerp(inertiaBaseKgM2, inertiaTuckedKgM2, tuck);
  return {
    angleRad: 0,
    omegaRadS: initialOmegaRadS,
    inertiaBaseKgM2,
    inertiaTuckedKgM2,
    currentInertiaKgM2: currentI,
    angularMomentumKgM2S: currentI * initialOmegaRadS
  };
}

/**
 * Steps mid-air rotational kinematics under exact angular momentum conservation:
 *   L = I(tuck) · ω = const  =>  ω = L / I(tuck)
 *
 * Tucking (tuckFactor -> 1) lowers moment of inertia I and proportionally speeds up ω.
 * Mutates `state` in place (zero-GC).
 */
export function stepAngularMomentum(
  state: AngularMomentumState,
  dt: number,
  tuckFactor: number
): AngularMomentumState {
  const tuck = clamp(tuckFactor, 0, 1);
  const targetI = Math.max(
    1e-6,
    lerp(state.inertiaBaseKgM2, state.inertiaTuckedKgM2, tuck)
  );

  // Initialize conserved L if caller populated omega/inertia directly without L
  if (
    state.angularMomentumKgM2S === 0 &&
    state.omegaRadS !== 0 &&
    state.currentInertiaKgM2 > 0
  ) {
    state.angularMomentumKgM2S = state.currentInertiaKgM2 * state.omegaRadS;
  }

  state.currentInertiaKgM2 = targetI;
  state.omegaRadS = state.angularMomentumKgM2S / targetI;
  if (dt > 0) {
    state.angleRad += state.omegaRadS * dt;
  }
  return state;
}
