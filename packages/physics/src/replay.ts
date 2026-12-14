/**
 * Generic 30 Hz physics replay buffer with O(log N) binary-search lookup
 * and smooth scrubber interpolation for pose, forces, and energy.
 */

import { EnergyTracker, type EnergySnapshot } from "./energy.js";
import { ForceRegistry, type ForceEntry } from "./forces.js";
import { clamp, lerp } from "./integrator.js";

export interface ReplayFrame<TPose> {
  t: number;
  pose: TPose;
  forces: ForceEntry[];
  energy: EnergySnapshot;
}

export interface ReplayBufferOptions {
  sampleHz?: number;
  maxDurationSec?: number;
}

export type PoseInterpolator<TPose> = (a: TPose, b: TPose, alpha: number) => TPose;

function cloneEnergy(src: Readonly<EnergySnapshot>): EnergySnapshot {
  return {
    kineticTransJ: src.kineticTransJ,
    kineticRotJ: src.kineticRotJ,
    potentialGravJ: src.potentialGravJ,
    mechanicalTotalJ: src.mechanicalTotalJ,
    workFrictionJ: src.workFrictionJ,
    workDragJ: src.workDragJ,
    workThrustJ: src.workThrustJ,
    lastImpulseNs: src.lastImpulseNs,
    speedMs: src.speedMs,
    heightM: src.heightM
  };
}

function interpolateEnergy(
  a: Readonly<EnergySnapshot>,
  b: Readonly<EnergySnapshot>,
  alpha: number
): EnergySnapshot {
  return {
    kineticTransJ: lerp(a.kineticTransJ, b.kineticTransJ, alpha),
    kineticRotJ: lerp(a.kineticRotJ, b.kineticRotJ, alpha),
    potentialGravJ: lerp(a.potentialGravJ, b.potentialGravJ, alpha),
    mechanicalTotalJ: lerp(a.mechanicalTotalJ, b.mechanicalTotalJ, alpha),
    workFrictionJ: lerp(a.workFrictionJ, b.workFrictionJ, alpha),
    workDragJ: lerp(a.workDragJ, b.workDragJ, alpha),
    workThrustJ: lerp(a.workThrustJ, b.workThrustJ, alpha),
    lastImpulseNs: alpha < 0.5 ? a.lastImpulseNs : b.lastImpulseNs,
    speedMs: lerp(a.speedMs, b.speedMs, alpha),
    heightM: lerp(a.heightM, b.heightM, alpha)
  };
}

function interpolateForces(
  a: readonly ForceEntry[],
  b: readonly ForceEntry[],
  alpha: number
): ForceEntry[] {
  const base = alpha < 0.5 ? a : b;
  const other = alpha < 0.5 ? b : a;
  const wOther = alpha < 0.5 ? alpha : 1 - alpha;

  const result = new Array<ForceEntry>(base.length);
  for (let i = 0; i < base.length; i++) {
    const f = base[i];
    let match: ForceEntry | undefined;
    for (let j = 0; j < other.length; j++) {
      if (other[j].id === f.id) {
        match = other[j];
        break;
      }
    }

    if (match) {
      const fx = lerp(f.fx, match.fx, wOther);
      const fy = lerp(f.fy, match.fy, wOther);
      const fz = lerp(f.fz, match.fz, wOther);
      result[i] = {
        id: f.id,
        kind: f.kind,
        label: f.label,
        fx,
        fy,
        fz,
        magnitudeN: Math.hypot(fx, fy, fz),
        gForce: lerp(f.gForce, match.gForce, wOther),
        formula: f.formula,
        substituted: f.substituted,
        anchorOffsetY: f.anchorOffsetY
      };
    } else {
      result[i] = { ...f };
    }
  }
  return result;
}

/**
 * 30 Hz ring-capped replay timeline storing pose, live forces, and energy snapshots.
 */
export class ReplayBuffer<TPose> {
  private readonly frames: ReplayFrame<TPose>[] = [];
  private readonly minIntervalSec: number;
  private readonly maxFrames: number;

  constructor(options: ReplayBufferOptions = {}) {
    const sampleHz = options.sampleHz && options.sampleHz > 0 ? options.sampleHz : 30;
    const maxDurationSec =
      options.maxDurationSec && options.maxDurationSec > 0
        ? options.maxDurationSec
        : 30;
    this.minIntervalSec = 1 / sampleHz;
    this.maxFrames = Math.max(2, Math.ceil(sampleHz * maxDurationSec));
  }

  public get length(): number {
    return this.frames.length;
  }

  public get startTime(): number {
    return this.frames.length > 0 ? this.frames[0].t : 0;
  }

  public get endTime(): number {
    return this.frames.length > 0 ? this.frames[this.frames.length - 1].t : 0;
  }

  public get duration(): number {
    return this.frames.length > 1 ? this.endTime - this.startTime : 0;
  }

  public clear(): void {
    this.frames.length = 0;
  }

  public getFrames(): readonly ReplayFrame<TPose>[] {
    return this.frames;
  }

  /**
   * Captures a frame at the configured rate (default 30 Hz).
   * Returns `true` if a new frame was recorded, `false` if throttled.
   */
  public record(
    t: number,
    pose: TPose,
    forces: readonly ForceEntry[] | ForceRegistry,
    energy: Readonly<EnergySnapshot> | EnergyTracker
  ): boolean {
    if (this.frames.length > 0) {
      const lastT = this.frames[this.frames.length - 1].t;
      if (t < lastT || t - lastT < this.minIntervalSec - 1e-6) {
        return false;
      }
    }

    const forceSnapshot =
      forces instanceof ForceRegistry
        ? forces.snapshot()
        : forces.map((f) => ({ ...f }));
    const energySnapshot =
      energy instanceof EnergyTracker ? energy.snapshot() : cloneEnergy(energy);

    this.frames.push({
      t,
      pose,
      forces: forceSnapshot,
      energy: energySnapshot
    });

    if (this.frames.length > this.maxFrames) {
      this.frames.shift();
    }
    return true;
  }

  /**
   * Binary-search lookup returning the greatest index `i` with `frames[i].t <= t`
   * (clamped to `[0, length - 1]`, or `-1` when empty).
   */
  public findFrameIndex(t: number): number {
    const n = this.frames.length;
    if (n === 0) return -1;
    if (t <= this.frames[0].t) return 0;
    if (t >= this.frames[n - 1].t) return n - 1;

    let lo = 0;
    let hi = n - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const midT = this.frames[mid].t;
      if (midT === t) return mid;
      if (midT < t) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return Math.max(0, hi);
  }

  /**
   * Samples the replay timeline at arbitrary timestamp `t` with binary search
   * and linear interpolation between adjacent 30 Hz frames.
   */
  public sampleAt(
    t: number,
    interpolatePose?: PoseInterpolator<TPose>
  ): ReplayFrame<TPose> | null {
    const n = this.frames.length;
    if (n === 0) return null;

    const idx = this.findFrameIndex(t);
    const f0 = this.frames[idx];
    if (idx >= n - 1 || t <= f0.t) {
      return {
        t: f0.t,
        pose: f0.pose,
        forces: f0.forces.map((f) => ({ ...f })),
        energy: cloneEnergy(f0.energy)
      };
    }

    const f1 = this.frames[idx + 1];
    const span = f1.t - f0.t;
    const alpha = span > 1e-12 ? clamp((t - f0.t) / span, 0, 1) : 0;

    return {
      t: lerp(f0.t, f1.t, alpha),
      pose: interpolatePose
        ? interpolatePose(f0.pose, f1.pose, alpha)
        : alpha < 0.5
          ? f0.pose
          : f1.pose,
      forces: interpolateForces(f0.forces, f1.forces, alpha),
      energy: interpolateEnergy(f0.energy, f1.energy, alpha)
    };
  }

  /**
   * Samples the replay timeline using a normalized scrubber position `u` in [0, 1].
   */
  public sampleAtNormalized(
    u: number,
    interpolatePose?: PoseInterpolator<TPose>
  ): ReplayFrame<TPose> | null {
    if (this.frames.length === 0) return null;
    const clampedU = clamp(u, 0, 1);
    const targetT = lerp(this.startTime, this.endTime, clampedU);
    return this.sampleAt(targetT, interpolatePose);
  }
}
