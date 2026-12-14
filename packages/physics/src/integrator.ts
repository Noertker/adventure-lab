/**
 * Deterministic 120 Hz sub-stepping integrator & zero-GC shared math utilities.
 */

export const FIXED_STEP_DT = 1 / 120;
export const MAX_FRAME_DT = 0.1;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/**
 * Deterministic semi-fixed 120 Hz sub-stepper.
 *
 * Clamps frame delta to MAX_FRAME_DT (0.1 s = 12 substeps max) and subdivides
 * into steps of at most FIXED_STEP_DT (1/120 s). Returns the updated simulation
 * clock with zero heap allocations.
 */
export function stepFixed120Hz(
  totalDt: number,
  currentTime: number,
  stepFn: (dt: number, simTime: number) => void
): number {
  if (!(totalDt > 0) || !Number.isFinite(totalDt)) {
    return currentTime;
  }
  const clamped = totalDt > MAX_FRAME_DT ? MAX_FRAME_DT : totalDt;
  let remaining = clamped;
  let t = currentTime;

  // Guard against floating-point epsilon sliver creating an extra ~1e-16 step
  const epsilon = 1e-12;
  while (remaining > epsilon) {
    const dt = remaining <= FIXED_STEP_DT + epsilon ? remaining : FIXED_STEP_DT;
    t += dt;
    stepFn(dt, t);
    remaining -= dt;
  }

  return t;
}

/**
 * Optional strict fixed-dt accumulator for consumers needing exact constant
 * FIXED_STEP_DT ticks plus a render interpolation alpha in [0, 1).
 */
export class FixedStepAccumulator {
  private accumulator = 0;
  public simTime = 0;

  constructor(initialTime = 0) {
    this.simTime = initialTime;
  }

  public reset(time = 0): void {
    this.accumulator = 0;
    this.simTime = time;
  }

  public advance(
    frameDt: number,
    stepFn: (dt: number, simTime: number) => void
  ): number {
    if (!(frameDt > 0) || !Number.isFinite(frameDt)) {
      return this.accumulator / FIXED_STEP_DT;
    }
    const clamped = frameDt > MAX_FRAME_DT ? MAX_FRAME_DT : frameDt;
    this.accumulator += clamped;

    while (this.accumulator + 1e-12 >= FIXED_STEP_DT) {
      this.simTime += FIXED_STEP_DT;
      stepFn(FIXED_STEP_DT, this.simTime);
      this.accumulator = Math.max(0, this.accumulator - FIXED_STEP_DT);
    }

    return this.accumulator / FIXED_STEP_DT;
  }
}

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Frame-rate-independent exponential damping blend factor in [0, 1].
 * Use as: `lerp(current, target, expDamp(lambda, dt))`.
 */
export function expDamp(lambda: number, dt: number): number {
  if (dt <= 0 || lambda <= 0) return 0;
  return 1 - Math.exp(-lambda * dt);
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Wraps an angle in radians to the canonical range (-PI, PI].
 */
export function wrapAngle(rad: number): number {
  const twoPi = Math.PI * 2;
  let wrapped = (rad + Math.PI) % twoPi;
  if (wrapped < 0) wrapped += twoPi;
  wrapped -= Math.PI;
  // Map -PI to +PI for canonical (-PI, PI]
  return wrapped <= -Math.PI ? Math.PI : wrapped;
}

/**
 * Shortest-arc linear interpolation between two angles in radians.
 */
export function lerpAngle(a: number, b: number, t: number): number {
  const delta = wrapAngle(b - a);
  return a + delta * t;
}

/**
 * Deterministic 32-bit PRNG (Mulberry32) returning floats in [0, 1).
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function vec3(x = 0, y = 0, z = 0): Vec3 {
  return { x, y, z };
}

export function vec3Set(out: Vec3, x: number, y: number, z: number): Vec3 {
  out.x = x;
  out.y = y;
  out.z = z;
  return out;
}

export function vec3LenSq(v: Readonly<Vec3>): number {
  return v.x * v.x + v.y * v.y + v.z * v.z;
}

export function vec3Len(v: Readonly<Vec3>): number {
  return Math.hypot(v.x, v.y, v.z);
}

export function vec3Dot(a: Readonly<Vec3>, b: Readonly<Vec3>): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function vec3Cross(
  a: Readonly<Vec3>,
  b: Readonly<Vec3>,
  out?: Vec3
): Vec3 {
  const x = a.y * b.z - a.z * b.y;
  const y = a.z * b.x - a.x * b.z;
  const z = a.x * b.y - a.y * b.x;
  if (out) {
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
  }
  return { x, y, z };
}

export function vec3Normalize(v: Readonly<Vec3>, out?: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  const inv = len > 1e-12 ? 1 / len : 0;
  const x = v.x * inv;
  const y = v.y * inv;
  const z = v.z * inv;
  if (out) {
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
  }
  return { x, y, z };
}

export function vec3Add(
  a: Readonly<Vec3>,
  b: Readonly<Vec3>,
  out?: Vec3
): Vec3 {
  const x = a.x + b.x;
  const y = a.y + b.y;
  const z = a.z + b.z;
  if (out) {
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
  }
  return { x, y, z };
}

export function vec3Sub(
  a: Readonly<Vec3>,
  b: Readonly<Vec3>,
  out?: Vec3
): Vec3 {
  const x = a.x - b.x;
  const y = a.y - b.y;
  const z = a.z - b.z;
  if (out) {
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
  }
  return { x, y, z };
}

export function vec3Scale(
  v: Readonly<Vec3>,
  scalar: number,
  out?: Vec3
): Vec3 {
  const x = v.x * scalar;
  const y = v.y * scalar;
  const z = v.z * scalar;
  if (out) {
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
  }
  return { x, y, z };
}
