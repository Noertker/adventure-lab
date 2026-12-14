/**
 * Unified Free-Body Diagram (FBD) force registry and color/symbol metadata.
 *
 * Designed for zero-GC hot-path accumulation at 120 Hz: internal ForceEntry
 * slots are pooled and mutated in place on every substep.
 */

import { STANDARD_GRAVITY_MS2 } from "./fidelity.js";
import type { Vec3 } from "./integrator.js";

export type ForceKind =
  | "gravity"
  | "normal"
  | "friction"
  | "drag"
  | "lift"
  | "buoyancy"
  | "thrust"
  | "centripetal";

export interface ForceStyleMeta {
  readonly kind: ForceKind;
  readonly color: string;
  readonly label: string;
  readonly symbol: string;
  readonly description: string;
  readonly dashed?: boolean;
}

/**
 * Standardized Adventure Lab FBD color palette & notation matching PHYSICS_AUDIT.md.
 */
export const FORCE_STYLE_META: Readonly<Record<ForceKind, ForceStyleMeta>> = {
  gravity: {
    kind: "gravity",
    color: "#ef4444",
    label: "Gravity",
    symbol: "F_g",
    description: "Gravitational weight pulling straight down (F_g = m·g)"
  },
  normal: {
    kind: "normal",
    color: "#10b981",
    label: "Normal",
    symbol: "F_N",
    description: "Perpendicular surface reaction force supporting the rider"
  },
  friction: {
    kind: "friction",
    color: "#f59e0b",
    label: "Friction",
    symbol: "F_f",
    description: "Coulomb sliding friction or board edge bite opposing motion"
  },
  drag: {
    kind: "drag",
    color: "#a855f7",
    label: "Drag",
    symbol: "F_D",
    description: "Quadratic aerodynamic or hydrodynamic fluid drag"
  },
  lift: {
    kind: "lift",
    color: "#0ea5e9",
    label: "Lift",
    symbol: "F_L",
    description: "Fluid dynamic lift perpendicular to relative flow"
  },
  buoyancy: {
    kind: "buoyancy",
    color: "#0ea5e9",
    label: "Buoyancy",
    symbol: "F_B",
    description: "Archimedes upward buoyant force (F_B = ρ·V·g)"
  },
  thrust: {
    kind: "thrust",
    color: "#84cc16",
    label: "Thrust",
    symbol: "F_T",
    description: "Propulsive push, pop impulse, or paddle thrust"
  },
  centripetal: {
    kind: "centripetal",
    color: "#facc15",
    label: "Centripetal",
    symbol: "F_c",
    description: "Inward carving or turning force (F_c = m·v²/r)",
    dashed: true
  }
} as const;

export interface ForceEntry {
  id: string;
  kind: ForceKind;
  label: string;
  fx: number;
  fy: number;
  fz: number;
  magnitudeN: number;
  gForce: number;
  formula: string;
  substituted: string;
  anchorOffsetY?: number;
}

export interface AddForceInput {
  id: string;
  kind: ForceKind;
  label?: string;
  fx: number;
  fy: number;
  fz: number;
  formula?: string;
  substituted?: string;
  anchorOffsetY?: number;
  massKg?: number;
}

function createEmptyForceEntry(): ForceEntry {
  return {
    id: "",
    kind: "gravity",
    label: "",
    fx: 0,
    fy: 0,
    fz: 0,
    magnitudeN: 0,
    gForce: 0,
    formula: "",
    substituted: "",
    anchorOffsetY: undefined
  };
}

/**
 * Zero-GC force accumulator and live Free-Body Diagram source of truth.
 */
export class ForceRegistry {
  private readonly pool: ForceEntry[] = [];
  private count = 0;
  private referenceMassKg: number;
  private readonly sumScratch: Vec3 = { x: 0, y: 0, z: 0 };
  private readonly accelScratch: Vec3 = { x: 0, y: 0, z: 0 };

  constructor(referenceMassKg = 70, initialCapacity = 16) {
    this.referenceMassKg = referenceMassKg > 0 ? referenceMassKg : 70;
    for (let i = 0; i < initialCapacity; i++) {
      this.pool.push(createEmptyForceEntry());
    }
  }

  public get length(): number {
    return this.count;
  }

  public get massKg(): number {
    return this.referenceMassKg;
  }

  public clear(massKg?: number): void {
    this.count = 0;
    if (massKg !== undefined && massKg > 0) {
      this.referenceMassKg = massKg;
    }
  }

  public addForce(input: AddForceInput): ForceEntry {
    if (this.count >= this.pool.length) {
      this.pool.push(createEmptyForceEntry());
    }

    const entry = this.pool[this.count++];
    const mag = Math.hypot(input.fx, input.fy, input.fz);
    const refMass =
      input.massKg !== undefined && input.massKg > 0
        ? input.massKg
        : this.referenceMassKg;
    const refWeight = refMass * STANDARD_GRAVITY_MS2;

    entry.id = input.id;
    entry.kind = input.kind;
    entry.label = input.label ?? FORCE_STYLE_META[input.kind].label;
    entry.fx = input.fx;
    entry.fy = input.fy;
    entry.fz = input.fz;
    entry.magnitudeN = mag;
    entry.gForce = refWeight > 0 ? mag / refWeight : 0;
    entry.formula = input.formula ?? "";
    entry.substituted = input.substituted ?? "";
    entry.anchorOffsetY = input.anchorOffsetY;

    return entry;
  }

  /**
   * Direct zero-GC indexed access to active force entries (`0 <= index < length`).
   */
  public getEntry(index: number): Readonly<ForceEntry> {
    return this.pool[index];
  }

  /**
   * Zero-GC iteration over active forces in the current substep.
   */
  public forEach(callback: (entry: Readonly<ForceEntry>, index: number) => void): void {
    for (let i = 0; i < this.count; i++) {
      callback(this.pool[i], i);
    }
  }

  /**
   * Sums all active force vectors into `out` (or internal scratch vector if omitted).
   */
  public sumForces(out?: Vec3): Vec3 {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (let i = 0; i < this.count; i++) {
      const f = this.pool[i];
      sx += f.fx;
      sy += f.fy;
      sz += f.fz;
    }
    const target = out ?? this.sumScratch;
    target.x = sx;
    target.y = sy;
    target.z = sz;
    return target;
  }

  /**
   * Computes Newton's Second Law acceleration `a = (ΣF) / m` into `out` (or internal scratch).
   */
  public computeAcceleration(massKg: number, out?: Vec3): Vec3 {
    const sum = this.sumForces(this.sumScratch);
    const invM = massKg > 1e-12 ? 1 / massKg : 0;
    const target = out ?? this.accelScratch;
    target.x = sum.x * invM;
    target.y = sum.y * invM;
    target.z = sum.z * invM;
    return target;
  }

  /**
   * Produces a detached snapshot array for HUD overlays, freeze-frame inspection,
   * or 30 Hz replay capture.
   */
  public snapshot(): ForceEntry[] {
    const result = new Array<ForceEntry>(this.count);
    for (let i = 0; i < this.count; i++) {
      const src = this.pool[i];
      result[i] = {
        id: src.id,
        kind: src.kind,
        label: src.label,
        fx: src.fx,
        fy: src.fy,
        fz: src.fz,
        magnitudeN: src.magnitudeN,
        gForce: src.gForce,
        formula: src.formula,
        substituted: src.substituted,
        anchorOffsetY: src.anchorOffsetY
      };
    }
    return result;
  }
}
