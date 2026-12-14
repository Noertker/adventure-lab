/**
 * Mechanical energy & non-conservative work tracker for live conservation checks:
 *   E_i + W_nc = E_f
 * where E = K_trans + K_rot + U_g and W_nc = W_friction + W_drag + W_thrust.
 */

export interface EnergySnapshot {
  kineticTransJ: number;
  kineticRotJ: number;
  potentialGravJ: number;
  mechanicalTotalJ: number;
  workFrictionJ: number;
  workDragJ: number;
  workThrustJ: number;
  lastImpulseNs: number;
  speedMs: number;
  heightM: number;
}

export interface EnergyUpdateParams {
  massKg: number;
  speedMs: number;
  heightY: number;
  gravityMs2: number;
  inertiaKgM2?: number;
  omegaRadS?: number;
}

export type NonConservativeWorkKind = "friction" | "drag" | "thrust";

/**
 * Zero-GC energy tracker that updates an internal snapshot in place and
 * accumulates exact work done by friction, drag, and thrust.
 */
export class EnergyTracker {
  private referenceY = 0;
  private initialMechanicalJ = 0;
  private initialized = false;

  private readonly state: EnergySnapshot = {
    kineticTransJ: 0,
    kineticRotJ: 0,
    potentialGravJ: 0,
    mechanicalTotalJ: 0,
    workFrictionJ: 0,
    workDragJ: 0,
    workThrustJ: 0,
    lastImpulseNs: 0,
    speedMs: 0,
    heightM: 0
  };

  constructor(referenceY = 0) {
    this.referenceY = referenceY;
  }

  public get initialEnergyJ(): number {
    return this.initialMechanicalJ;
  }

  public get current(): Readonly<EnergySnapshot> {
    return this.state;
  }

  public reset(options?: { referenceY?: number; initialMechanicalJ?: number }): void {
    if (options?.referenceY !== undefined) {
      this.referenceY = options.referenceY;
    }
    if (options?.initialMechanicalJ !== undefined) {
      this.initialMechanicalJ = options.initialMechanicalJ;
      this.initialized = true;
    } else {
      this.initialMechanicalJ = 0;
      this.initialized = false;
    }

    this.state.kineticTransJ = 0;
    this.state.kineticRotJ = 0;
    this.state.potentialGravJ = 0;
    this.state.mechanicalTotalJ = 0;
    this.state.workFrictionJ = 0;
    this.state.workDragJ = 0;
    this.state.workThrustJ = 0;
    this.state.lastImpulseNs = 0;
    this.state.speedMs = 0;
    this.state.heightM = 0;
  }

  /**
   * Accumulates differential work dW = F · dr (in Joules).
   */
  public recordWork(
    kind: NonConservativeWorkKind,
    fx: number,
    fy: number,
    fz: number,
    dx: number,
    dy: number,
    dz: number
  ): number {
    const dw = fx * dx + fy * dy + fz * dz;
    if (kind === "friction") {
      this.state.workFrictionJ += dw;
    } else if (kind === "drag") {
      this.state.workDragJ += dw;
    } else {
      this.state.workThrustJ += dw;
    }
    return dw;
  }

  /**
   * Accumulates differential work dW = (F · v) · dt (in Joules).
   */
  public recordPowerStep(
    kind: NonConservativeWorkKind,
    fx: number,
    fy: number,
    fz: number,
    vx: number,
    vy: number,
    vz: number,
    dt: number
  ): number {
    const dw = (fx * vx + fy * vy + fz * vz) * dt;
    if (kind === "friction") {
      this.state.workFrictionJ += dw;
    } else if (kind === "drag") {
      this.state.workDragJ += dw;
    } else {
      this.state.workThrustJ += dw;
    }
    return dw;
  }

  public recordImpulse(impulseNs: number): void {
    this.state.lastImpulseNs = impulseNs;
  }

  /**
   * Recomputes translational kinetic, rotational kinetic, gravitational potential,
   * and total mechanical energy in place (zero-GC).
   */
  public update(params: EnergyUpdateParams): Readonly<EnergySnapshot> {
    const heightM = params.heightY - this.referenceY;
    const speed = params.speedMs;
    const kTrans = 0.5 * params.massKg * speed * speed;
    const inertia = params.inertiaKgM2 ?? 0;
    const omega = params.omegaRadS ?? 0;
    const kRot = 0.5 * inertia * omega * omega;
    const uGrav = params.massKg * params.gravityMs2 * heightM;
    const total = kTrans + kRot + uGrav;

    this.state.kineticTransJ = kTrans;
    this.state.kineticRotJ = kRot;
    this.state.potentialGravJ = uGrav;
    this.state.mechanicalTotalJ = total;
    this.state.speedMs = speed;
    this.state.heightM = heightM;

    if (!this.initialized) {
      this.initialMechanicalJ = total;
      this.initialized = true;
    }

    return this.state;
  }

  /**
   * Total non-conservative work W_nc = W_friction + W_drag + W_thrust.
   */
  public getTotalNonConservativeWorkJ(): number {
    return (
      this.state.workFrictionJ +
      this.state.workDragJ +
      this.state.workThrustJ
    );
  }

  /**
   * Returns (E_i + W_nc) - E_f in Joules. Ideal textbook physics gives ~0 J.
   */
  public getConservationResidualJ(): number {
    if (!this.initialized) return 0;
    return (
      this.initialMechanicalJ +
      this.getTotalNonConservativeWorkJ() -
      this.state.mechanicalTotalJ
    );
  }

  /**
   * Detached copy for HUD panels or 30 Hz replay frames.
   */
  public snapshot(): EnergySnapshot {
    return {
      kineticTransJ: this.state.kineticTransJ,
      kineticRotJ: this.state.kineticRotJ,
      potentialGravJ: this.state.potentialGravJ,
      mechanicalTotalJ: this.state.mechanicalTotalJ,
      workFrictionJ: this.state.workFrictionJ,
      workDragJ: this.state.workDragJ,
      workThrustJ: this.state.workThrustJ,
      lastImpulseNs: this.state.lastImpulseNs,
      speedMs: this.state.speedMs,
      heightM: this.state.heightM
    };
  }
}
