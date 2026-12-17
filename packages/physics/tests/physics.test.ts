import { describe, it } from "node:test";
import assert from "node:assert";

import {
  CHALLENGES,
  CHALLENGE_LIST,
  CONTRACT_SLUG_REGEX,
  EnergyTracker,
  FIXED_STEP_DT,
  FORCE_STYLE_META,
  FixedStepAccumulator,
  ForceRegistry,
  LEARNING_TIERS,
  MAX_FRAME_DT,
  PLANET_LIST,
  PLANET_PRESETS,
  ReplayBuffer,
  SEAWATER_DENSITY_KG_M3,
  STANDARD_GRAVITY_MS2,
  clamp,
  computeAiryWavePhysics,
  computeHorizontalGapMinSpeed,
  computeInclinedPlaneForces,
  computeOllieHeight,
  computeOllieVelocity,
  computeProjectileRange,
  computeSpeedForProjectileRange,
  computeSurfboardBuoyancy,
  computeTangentLaunchVy,
  createAngularMomentumState,
  expDamp,
  findNearestOnPolyline,
  generateDynamicChallenge,
  getChallengeById,
  getChallengesBySport,
  getLearningTierMeta,
  lerp,
  lerpAngle,
  mulberry32,
  predictTrajectory,
  sampleHeightfieldNormal,
  samplePolylineAtT,
  smoothstep,
  solveBikeCanyonDrop,
  solveFractionBridge,
  solveLinearAlgebraBalance,
  solveMinimumBoardVolumeL,
  solvePeriodForIribarren,
  solvePlanetOllie,
  solveSkate10StairGap,
  stepAngularMomentum,
  stepBallisticBody,
  stepFixed120Hz,
  stepInvertedPendulum,
  vec3,
  vec3Cross,
  vec3Dot,
  vec3Len,
  vec3Normalize,
  wrapAngle,
  type BallisticBody,
  type ChallengeId,
  type ForceKind,
  type LearningTier
} from "../src/index.js";

function assertRelClose(
  actual: number,
  expected: number,
  maxRelErr = 0.005,
  label = "value"
): void {
  const denom = Math.max(1e-9, Math.abs(expected));
  const relErr = Math.abs(actual - expected) / denom;
  assert.ok(
    relErr <= maxRelErr,
    `${label}: expected ${expected}, got ${actual} (relErr ${(relErr * 100).toFixed(4)}% > ${(maxRelErr * 100).toFixed(4)}%)`
  );
}

function assertAbsClose(
  actual: number,
  expected: number,
  maxAbsErr = 1e-6,
  label = "value"
): void {
  const err = Math.abs(actual - expected);
  assert.ok(
    err <= maxAbsErr,
    `${label}: expected ${expected}, got ${actual} (absErr ${err} > ${maxAbsErr})`
  );
}

describe("Integrator & Shared Math Utilities", () => {
  it("sub-steps deterministically at 120 Hz and clamps to MAX_FRAME_DT", () => {
    assertAbsClose(FIXED_STEP_DT, 1 / 120, 1e-12);
    assertAbsClose(MAX_FRAME_DT, 0.1, 1e-12);

    let steps = 0;
    const endT = stepFixed120Hz(2.5, 0, (dt) => {
      assert.ok(dt <= FIXED_STEP_DT + 1e-12);
      steps++;
    });
    assertAbsClose(endT, MAX_FRAME_DT, 1e-12, "clamped time");
    assert.equal(steps, 12, "0.1 s at 120 Hz should take exactly 12 substeps");
  });

  it("achieves frame-rate-independent ballistic trajectories across 30/60/144 Hz", () => {
    const runAtFps = (fps: number): BallisticBody => {
      const body: BallisticBody = {
        x: 0,
        y: 10,
        z: 0,
        vx: 0,
        vy: 5,
        vz: -12,
        massKg: 70,
        dragAreaCdA: 0.45,
        airDensity: 1.225
      };
      let t = 0;
      const frameDt = 1 / fps;
      for (let f = 0; f < fps; f++) {
        t = stepFixed120Hz(frameDt, t, (dt) => {
          stepBallisticBody(body, dt, STANDARD_GRAVITY_MS2, undefined, true);
        });
      }
      return body;
    };

    const b30 = runAtFps(30);
    const b60 = runAtFps(60);
    const b144 = runAtFps(144);

    assertRelClose(b30.y, b60.y, 0.0005, "30 Hz vs 60 Hz y");
    assertRelClose(b144.y, b60.y, 0.0005, "144 Hz vs 60 Hz y");
    assertRelClose(b30.z, b144.z, 0.0005, "30 Hz vs 144 Hz z");
  });

  it("FixedStepAccumulator produces exact FIXED_STEP_DT ticks and alpha", () => {
    const acc = new FixedStepAccumulator(0);
    let ticks = 0;
    const alpha = acc.advance(FIXED_STEP_DT * 2.5, (dt) => {
      assertAbsClose(dt, FIXED_STEP_DT, 1e-12);
      ticks++;
    });
    assert.equal(ticks, 2);
    assertAbsClose(alpha, 0.5, 1e-6);
  });

  it("math helpers & Vec3 operations are exact", () => {
    assert.equal(clamp(5, 0, 3), 3);
    assert.equal(clamp(-2, 0, 3), 0);
    assertAbsClose(smoothstep(0, 1, 0.5), 0.5, 1e-12);
    assertAbsClose(lerp(10, 20, 0.25), 12.5, 1e-12);
    assertAbsClose(expDamp(10, 0.1), 1 - Math.exp(-1), 1e-12);
    assertAbsClose(wrapAngle(3 * Math.PI), Math.PI, 1e-12);
    assertAbsClose(lerpAngle(Math.PI * 0.9, -Math.PI * 0.9, 0.5), Math.PI, 1e-9);

    const rngA = mulberry32(42);
    const rngB = mulberry32(42);
    for (let i = 0; i < 10; i++) {
      assert.equal(rngA(), rngB());
    }

    const a = vec3(1, 0, 0);
    const b = vec3(0, 1, 0);
    const c = vec3Cross(a, b);
    assert.deepStrictEqual(c, { x: 0, y: 0, z: 1 });
    assert.equal(vec3Dot(a, b), 0);
    assertAbsClose(vec3Len(vec3(3, 4, 0)), 5, 1e-12);
    const n = vec3Normalize(vec3(0, 5, 0));
    assert.deepStrictEqual(n, { x: 0, y: 1, z: 0 });
  });
});

describe("Fidelity & Planet Presets", () => {
  it("exposes exact surface gravities and air densities for all 5 presets", () => {
    assert.equal(PLANET_LIST.length, 5);
    assert.equal(PLANET_PRESETS.moon.gravityMs2, 1.62);
    assert.equal(PLANET_PRESETS.moon.rhoKgM3, 0);
    assert.equal(PLANET_PRESETS.mars.gravityMs2, 3.71);
    assert.equal(PLANET_PRESETS.earth.gravityMs2, 9.81);
    assert.equal(PLANET_PRESETS.earth.rhoKgM3, 1.225);
    assert.equal(PLANET_PRESETS.jupiter.gravityMs2, 24.79);
    assert.equal(PLANET_PRESETS.arcade_skate.gravityMs2, 21.5);
  });
});

describe("ForceRegistry & FBD Metadata", () => {
  it("defines standardized colors & symbols for every ForceKind", () => {
    const kinds: ForceKind[] = [
      "gravity",
      "normal",
      "friction",
      "drag",
      "lift",
      "buoyancy",
      "thrust",
      "centripetal"
    ];
    for (const k of kinds) {
      assert.ok(FORCE_STYLE_META[k].color.startsWith("#"));
      assert.ok(FORCE_STYLE_META[k].symbol.length > 0);
    }
    assert.equal(FORCE_STYLE_META.gravity.color, "#ef4444");
    assert.equal(FORCE_STYLE_META.normal.color, "#10b981");
    assert.equal(FORCE_STYLE_META.friction.color, "#f59e0b");
    assert.equal(FORCE_STYLE_META.drag.color, "#a855f7");
    assert.equal(FORCE_STYLE_META.buoyancy.color, "#0ea5e9");
    assert.equal(FORCE_STYLE_META.thrust.color, "#84cc16");
    assert.equal(FORCE_STYLE_META.centripetal.color, "#facc15");
  });

  it("reuses pooled ForceEntry objects across clear() cycles (zero-GC)", () => {
    const reg = new ForceRegistry(70);
    const e1 = reg.addForce({ id: "g", kind: "gravity", fx: 0, fy: -686.7, fz: 0 });
    const e2 = reg.addForce({ id: "t", kind: "thrust", fx: 0, fy: 0, fz: -140 });

    const sum = reg.sumForces();
    assertAbsClose(sum.y, -686.7, 1e-6);
    assertAbsClose(sum.z, -140, 1e-6);

    const acc = reg.computeAcceleration(70);
    assertAbsClose(acc.y, -9.81, 1e-6);
    assertAbsClose(acc.z, -2.0, 1e-6);

    const snap = reg.snapshot();
    assert.equal(snap.length, 2);

    // Clear and add again: pooled object reference is reused, snapshot stays untouched
    reg.clear(70);
    const e1Reused = reg.addForce({ id: "g2", kind: "gravity", fx: 0, fy: -100, fz: 0 });
    assert.equal(e1Reused, e1, "Pool entry 0 must be reused without reallocating");
    assert.equal(snap[0].id, "g", "Snapshot must be detached from pool");
    assert.notStrictEqual(e2.id, "");
  });
});

describe("Energy Conservation & Work-Energy Theorem", () => {
  it("conserves mechanical energy (E_i = E_f) during vacuum ballistic flight", () => {
    const body: BallisticBody = {
      x: 0,
      y: 2.0,
      z: 0,
      vx: 3.0,
      vy: 9.0,
      vz: -8.0,
      massKg: 65,
      dragAreaCdA: 0,
      airDensity: 0
    };
    const tracker = new EnergyTracker(0);
    tracker.update({
      massKg: body.massKg,
      speedMs: Math.hypot(body.vx, body.vy, body.vz),
      heightY: body.y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    let t = 0;
    for (let i = 0; i < 180; i++) {
      t = stepFixed120Hz(1 / 60, t, (dt) => {
        stepBallisticBody(body, dt, STANDARD_GRAVITY_MS2, undefined, false);
      });
    }

    tracker.update({
      massKg: body.massKg,
      speedMs: Math.hypot(body.vx, body.vy, body.vz),
      heightY: body.y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    const residualPct =
      Math.abs(tracker.getConservationResidualJ()) / tracker.initialEnergyJ;
    assert.ok(
      residualPct < 1e-6,
      `Vacuum energy drift too high: ${(residualPct * 100).toFixed(8)}%`
    );
  });

  it("satisfies E_i + W_drag = E_f (< 0.1%) with quadratic 3D air drag", () => {
    const body: BallisticBody = {
      x: 0,
      y: 30,
      z: 0,
      vx: 0,
      vy: 5,
      vz: -24,
      massKg: 70,
      dragAreaCdA: 0.55,
      airDensity: 1.225
    };
    const tracker = new EnergyTracker(0);
    const workOut = { dragWorkJ: 0 };
    tracker.update({
      massKg: body.massKg,
      speedMs: Math.hypot(body.vx, body.vy, body.vz),
      heightY: body.y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    let t = 0;
    for (let f = 0; f < 120; f++) {
      t = stepFixed120Hz(1 / 60, t, (dt) => {
        stepBallisticBody(body, dt, STANDARD_GRAVITY_MS2, undefined, true, workOut);
        tracker.recordWork("drag", workOut.dragWorkJ, 0, 0, 1, 0, 0);
      });
    }

    tracker.update({
      massKg: body.massKg,
      speedMs: Math.hypot(body.vx, body.vy, body.vz),
      heightY: body.y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    assert.ok(tracker.current.workDragJ < -1000, "Drag must do negative work");
    const relResidual =
      Math.abs(tracker.getConservationResidualJ()) / tracker.initialEnergyJ;
    assert.ok(
      relResidual < 0.001,
      `Work-energy residual with drag ${(relResidual * 100).toFixed(4)}% >= 0.1%`
    );
  });

  it("approaches analytical terminal velocity under quadratic air drag", () => {
    const massKg = 75;
    const CdA = 0.7;
    const rho = 1.225;
    const vTermExact = Math.sqrt((2 * massKg * STANDARD_GRAVITY_MS2) / (rho * CdA));

    const body: BallisticBody = {
      x: 0,
      y: 2000,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      massKg,
      dragAreaCdA: CdA,
      airDensity: rho
    };
    const reg = new ForceRegistry(massKg);
    let t = 0;
    for (let i = 0; i < 250; i++) {
      t = stepFixed120Hz(0.1, t, (dt) => {
        reg.clear(massKg);
        stepBallisticBody(body, dt, STANDARD_GRAVITY_MS2, reg, true);
      });
    }

    assertRelClose(-body.vy, vTermExact, 0.002, "terminal velocity");
    assert.equal(reg.length, 2, "registry should have gravity + air drag");
  });

  it("satisfies E_i + W_friction = E_f (< 0.05%) on a 30° inclined plane with μ_k = 0.12", () => {
    const massKg = 70;
    const mu = 0.12;
    const slopeRad = (30 * Math.PI) / 180;
    const normal = { x: 0, y: Math.cos(slopeRad), z: -Math.sin(slopeRad) };

    let y = 30.0;
    let vx = 0;
    let vy = 0;
    let vz = -1.0; // start moving downhill along -Z
    vy = computeTangentLaunchVy(vx, vz, normal.x, normal.y, normal.z);

    const tracker = new EnergyTracker(0);
    tracker.update({
      massKg,
      speedMs: Math.hypot(vx, vy, vz),
      heightY: y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    const reg = new ForceRegistry(massKg);
    let t = 0;
    for (let f = 0; f < 120; f++) {
      t = stepFixed120Hz(1 / 60, t, (dt) => {
        reg.clear(massKg);
        const res = computeInclinedPlaneForces(
          massKg,
          STANDARD_GRAVITY_MS2,
          normal,
          vx,
          vz,
          mu,
          reg
        );
        const vxMid = vx + 0.5 * res.ax * dt;
        const vyMid = vy + 0.5 * res.ay * dt;
        const vzMid = vz + 0.5 * res.az * dt;
        const dx = vxMid * dt;
        const dy = vyMid * dt;
        const dz = vzMid * dt;

        // Extract friction vector from registry and accumulate exact dW = F_f · dr
        reg.forEach((entry) => {
          if (entry.kind === "friction") {
            tracker.recordWork("friction", entry.fx, entry.fy, entry.fz, dx, dy, dz);
          }
        });

        y += dy;
        vx += res.ax * dt;
        vy += res.ay * dt;
        vz += res.az * dt;
      });
    }

    tracker.update({
      massKg,
      speedMs: Math.hypot(vx, vy, vz),
      heightY: y,
      gravityMs2: STANDARD_GRAVITY_MS2
    });

    assert.ok(tracker.current.workFrictionJ < -100, "Friction must dissipate energy");
    const relResidual =
      Math.abs(tracker.getConservationResidualJ()) / tracker.initialEnergyJ;
    assert.ok(
      relResidual < 0.0005,
      `Inclined plane friction work-energy residual ${(relResidual * 100).toFixed(4)}% >= 0.05%`
    );
  });
});

describe("Kinematics, Trajectory Preview & Angular Momentum", () => {
  it("predictTrajectory matches analytical range, apex, and flight time (< 0.05%)", () => {
    const v0 = 16.0;
    const angleDeg = 35;
    const rad = (angleDeg * Math.PI) / 180;
    const vy0 = v0 * Math.sin(rad);
    const vz0 = -v0 * Math.cos(rad);

    const pred = predictTrajectory(
      { x: 0, y: 0, z: 0 },
      { x: 0, y: vy0, z: vz0 },
      STANDARD_GRAVITY_MS2
    );

    const exactRange = computeProjectileRange(v0, angleDeg, STANDARD_GRAVITY_MS2);
    const exactApex = computeOllieHeight(vy0, STANDARD_GRAVITY_MS2);
    const exactFlightTime = (2 * vy0) / STANDARD_GRAVITY_MS2;

    assertRelClose(pred.horizontalRangeM, exactRange, 0.0005, "projectile range");
    assertRelClose(pred.apexHeightM, exactApex, 0.0005, "apex height");
    assertRelClose(pred.flightTimeSec, exactFlightTime, 0.0005, "flight time");
    assert.ok(pred.points.length >= 10);
  });

  it("conserves angular momentum L = I·ω when tucking and untucking", () => {
    const state = createAngularMomentumState(4.0, 1.2, 0.48, 0);
    const L0 = state.angularMomentumKgM2S;
    assertAbsClose(L0, 4.8, 1e-12);

    // Full tuck: inertia drops 2.5x => spin rate increases exactly 2.5x (4 -> 10 rad/s)
    stepAngularMomentum(state, 0.25, 1.0);
    assertAbsClose(state.currentInertiaKgM2, 0.48, 1e-12);
    assertAbsClose(state.omegaRadS, 10.0, 1e-12);
    assertAbsClose(state.currentInertiaKgM2 * state.omegaRadS, L0, 1e-12);
    assertAbsClose(state.angleRad, 2.5, 1e-12);

    // Untuck back to layout: spin rate returns exactly to 4.0 rad/s
    stepAngularMomentum(state, 0.5, 0.0);
    assertAbsClose(state.omegaRadS, 4.0, 1e-12);
    assertAbsClose(state.angleRad, 4.5, 1e-12);
  });
});

describe("Surface Physics: Slopes, Waves, Buoyancy, Polylines & Pendulum", () => {
  it("samples exact 30° heightfield normal, tangent launch vy, and inclined-plane forces", () => {
    const slopeRad = (30 * Math.PI) / 180;
    const tanSlope = Math.tan(slopeRad);
    // Downhill along -Z: y increases as +Z increases => h(x, z) = z * tan(30°)
    const heightFn = (_x: number, z: number) => z * tanSlope;

    const sample = sampleHeightfieldNormal(heightFn, 0, 5);
    assertRelClose(sample.slopeDeg, 30.0, 0.0001, "slope angle deg");
    assertAbsClose(sample.ny, Math.cos(slopeRad), 1e-6);
    assertAbsClose(sample.nz, -Math.sin(slopeRad), 1e-6);

    const vz = -10;
    const vy = computeTangentLaunchVy(0, vz, sample.nx, sample.ny, sample.nz);
    // Verify v · n = 0
    assertAbsClose(vy * sample.ny + vz * sample.nz, 0, 1e-9);

    const reg = new ForceRegistry(70);
    const mu = 0.12;
    const res = computeInclinedPlaneForces(
      70,
      STANDARD_GRAVITY_MS2,
      { x: sample.nx, y: sample.ny, z: sample.nz },
      0,
      vz,
      mu,
      reg
    );

    assert.equal(reg.length, 3, "should record gravity, normal, friction");
    assertRelClose(res.normalN, 70 * STANDARD_GRAVITY_MS2 * Math.cos(slopeRad), 1e-5);
    assertRelClose(res.frictionN, mu * res.normalN, 1e-5);

    const accelAlongSlope = Math.hypot(res.ax, res.ay, res.az);
    const exactAccel =
      STANDARD_GRAVITY_MS2 * (Math.sin(slopeRad) - mu * Math.cos(slopeRad));
    assertRelClose(accelAlongSlope, exactAccel, 1e-5, "inclined plane acceleration");
  });

  it("computes Airy wave dispersion, Iribarren classification, and surfboard buoyancy", () => {
    const wave = computeAiryWavePhysics(2.0, 15.4337, 1.6, 0.11, STANDARD_GRAVITY_MS2);
    assertRelClose(wave.deepWavelengthM, (9.81 * 15.4337 ** 2) / (2 * Math.PI), 1e-5);
    assertRelClose(wave.deepPhaseSpeedMs, (9.81 * 15.4337) / (2 * Math.PI), 1e-5);
    assertRelClose(wave.shallowSpeedMs, Math.sqrt(9.81 * (1.6 + 0.38 * 2.0)), 1e-5);
    assertRelClose(wave.iribarrenNumber, 1.5, 0.001);
    assert.equal(wave.breakerType, "plunging");

    const solvedT = solvePeriodForIribarren(1.5, 0.11, 2.0, STANDARD_GRAVITY_MS2);
    assertRelClose(solvedT, 15.4337, 0.0005);

    const buoy = computeSurfboardBuoyancy(34.1463, 70, SEAWATER_DENSITY_KG_M3);
    assertRelClose(buoy.supportPercent, 50.0, 0.001, "buoyancy support %");
    assertRelClose(
      solveMinimumBoardVolumeL(70, 0.5, SEAWATER_DENSITY_KG_M3),
      34.1463,
      0.0005
    );
  });

  it("samples and projects onto 3D polylines and steps inverted-pendulum balance", () => {
    const rail = [
      { x: 0, y: 1.8, z: 0 },
      { x: 0, y: 1.8, z: -2 },
      { x: 0, y: 0.0, z: -6.2 }
    ];
    const mid = samplePolylineAtT(rail, 0.5);
    assertAbsClose(Math.hypot(mid.tx, mid.ty, mid.tz), 1.0, 1e-9);

    const nearest = findNearestOnPolyline(rail, { x: 0.5, y: 1.8, z: -1 });
    assertAbsClose(nearest.x, 0, 1e-9);
    assertAbsClose(nearest.y, 1.8, 1e-9);
    assertAbsClose(nearest.z, -1, 1e-9);
    assertAbsClose(nearest.distanceM, 0.5, 1e-9);

    const pend = { angle: 0.15, angularVelocity: 0, fallen: false };
    for (let i = 0; i < 120; i++) {
      stepInvertedPendulum(pend, FIXED_STEP_DT, {
        instability: 6.0,
        damping: 0.5,
        steerTorque: 0,
        maxAngle: 1.0
      });
    }
    // Verify analytical ODE solution at t = 1.0 s: r1 = 2.2122, r2 = -2.7122 => phi(1) ≈ 0.7591 rad
    const r1 = (-0.5 + Math.sqrt(0.25 + 24)) / 2;
    const r2 = (-0.5 - Math.sqrt(0.25 + 24)) / 2;
    const expectedPhi1 =
      (0.15 * (-r2 * Math.exp(r1) + r1 * Math.exp(r2))) / (r1 - r2);
    assertRelClose(pend.angle, expectedPhi1, 0.001, "inverted pendulum ODE at t=1s");
    assert.equal(pend.fallen, false);

    // Continue another 0.5 s => must fall past maxAngle = 1.0 rad
    for (let i = 0; i < 60; i++) {
      stepInvertedPendulum(pend, FIXED_STEP_DT, {
        instability: 6.0,
        damping: 0.5,
        steerTorque: 0,
        maxAngle: 1.0
      });
    }
    assert.ok(pend.fallen, "Unsteered inverted pendulum must fall by t = 1.5 s");

    // Active PD counter-steering stabilizes the pendulum
    const balanced = { angle: 0.2, angularVelocity: 0, fallen: false };
    for (let i = 0; i < 240; i++) {
      stepInvertedPendulum(balanced, FIXED_STEP_DT, {
        instability: 6.0,
        damping: 0.5,
        steerTorque: -14 * balanced.angle - 4 * balanced.angularVelocity,
        maxAngle: 1.0
      });
    }
    assert.equal(balanced.fallen, false);
    assert.ok(Math.abs(balanced.angle) < 0.02, "PD-steered pendulum must converge near 0");
  });
});

describe("30 Hz ReplayBuffer", () => {
  it("records at 30 Hz and interpolates pose, forces, and energy via binary search", () => {
    interface SimplePose {
      x: number;
      y: number;
    }
    const replay = new ReplayBuffer<SimplePose>({ sampleHz: 30, maxDurationSec: 10 });
    const reg = new ForceRegistry(70);
    const energy = new EnergyTracker(0);

    let t = 0;
    for (let i = 0; i <= 120; i++) {
      t = i * FIXED_STEP_DT;
      reg.clear(70);
      reg.addForce({ id: "g", kind: "gravity", fx: 0, fy: -686.7, fz: 0 });
      energy.update({ massKg: 70, speedMs: t * 10, heightY: t * 2, gravityMs2: 9.81 });
      replay.record(t, { x: t * 5, y: t * 2 }, reg, energy);
    }

    assert.ok(replay.length >= 29 && replay.length <= 32, `Expected ~31 frames, got ${replay.length}`);

    const mid = replay.sampleAt(0.5, (a, b, alpha) => ({
      x: lerp(a.x, b.x, alpha),
      y: lerp(a.y, b.y, alpha)
    }));
    assert.ok(mid !== null);
    assertRelClose(mid.pose.x, 2.5, 0.005, "interpolated pose x");
    assertRelClose(mid.pose.y, 1.0, 0.005, "interpolated pose y");
    assertRelClose(mid.energy.speedMs, 5.0, 0.005, "interpolated speed");
    assert.equal(mid.forces.length, 1);

    const endFrame = replay.sampleAtNormalized(1.0);
    assert.ok(endFrame !== null);
    assertRelClose(endFrame.t, 1.0, 0.01);
  });
});

describe("Solve-Then-Send Challenges — 120 Hz Numerical Verification (< 0.5%)", () => {
  it("includes all 9 challenges with valid evaluators, mathLibs, equationTemplates, and sport filtering", () => {
    assert.equal(CHALLENGE_LIST.length, 9);
    assert.equal(Object.keys(CHALLENGES).length, 9);
    assertRelClose(computeHorizontalGapMinSpeed(1.8, 4.2, 9.81, 0), 6.9332, 0.0005);
    assertRelClose(computeHorizontalGapMinSpeed(8.0, 10.0, 9.81, 0), 7.8302, 0.0005);
    assertRelClose(computeSpeedForProjectileRange(18, 30, 9.81), 14.2793, 0.0005);
    assert.equal(getChallengesBySport("skate").length, 2);
    assert.equal(getChallengesBySport("snow").length, 3);
    assert.equal(getChallengesBySport("surf").length, 2);
    assert.equal(getChallengesBySport("bike").length, 2);

    for (const c of CHALLENGE_LIST) {
      assert.ok(
        c.mathLibStory && c.mathLibStory.length > 20,
        `${c.id} missing canonical mathLibStory`
      );
      assert.ok(
        c.equationTemplate && c.equationTemplate.includes("?"),
        `${c.id} equationTemplate must contain '?'`
      );

      const exactEval = c.evaluateAnswer(c.exactAnswer);
      assert.equal(exactEval.passed, true, `${c.id} exact answer must pass`);
      assert.equal(exactEval.stars, 3, `${c.id} exact answer must earn 3 stars`);

      const lowEval = c.evaluateAnswer(c.min);
      assert.equal(lowEval.direction, "too_low");
      assert.equal(lowEval.passed, false);

      const highEval = c.evaluateAnswer(c.max);
      assert.equal(highEval.direction, "too_high");
      assert.equal(highEval.passed, false);
    }
  });

  it("skate-10-stair-gap: 6.93 m/s roll-off AND 4.29 m/s with 0.45 m ollie clear 4.20 m at 120 Hz", () => {
    const spec = getChallengeById("skate-10-stair-gap");
    assertAbsClose(spec.exactAnswer, 6.93, 0.01);

    // 1. Roll-off simulated at 120 Hz
    const rollOffPred = predictTrajectory(
      { x: 0, y: 1.8, z: 0 },
      { x: 0, y: 0, z: -spec.exactAnswer },
      STANDARD_GRAVITY_MS2
    );
    assertRelClose(rollOffPred.horizontalRangeM, 4.2, 0.005, "10-stair roll-off range");

    // 2. With 0.45 m ollie simulated at 120 Hz
    const ollieSol = solveSkate10StairGap(0.45, STANDARD_GRAVITY_MS2);
    assertAbsClose(ollieSol.withOllieSpeedMs, 4.285, 0.01);
    const olliePred = predictTrajectory(
      { x: 0, y: 1.8, z: 0 },
      { x: 0, y: ollieSol.ollieVyMs, z: -ollieSol.withOllieSpeedMs },
      STANDARD_GRAVITY_MS2
    );
    assertRelClose(olliePred.horizontalRangeM, 4.2, 0.005, "10-stair ollie range");
  });

  it("skate-planet-ollie: 195.3 N·s impulse clears 0.54 m on Earth & 3.27 m on Moon at 120 Hz", () => {
    const spec = getChallengeById("skate-planet-ollie");
    assertAbsClose(spec.exactAnswer, 195.3, 0.1);

    const earthSol = solvePlanetOllie("earth", 60, 0.54);
    const moonSol = solvePlanetOllie("moon", 60, 0.54);

    // Earth simulation at 120 Hz
    const earthVy = spec.exactAnswer / 60;
    const earthPred = predictTrajectory(
      { x: 0, y: 0, z: 0 },
      { x: 0, y: earthVy, z: -4 },
      PLANET_PRESETS.earth.gravityMs2
    );
    assertRelClose(earthPred.apexHeightM, 0.54, 0.005, "Earth ollie height");

    // Same impulse on Moon simulation at 120 Hz
    const moonPred = predictTrajectory(
      { x: 0, y: 0, z: 0 },
      { x: 0, y: earthVy, z: -4 },
      PLANET_PRESETS.moon.gravityMs2
    );
    assertRelClose(
      moonPred.apexHeightM,
      moonSol.earthImpulseHeightOnPlanetM,
      0.005,
      "Moon ollie height with Earth impulse"
    );
    assertRelClose(earthSol.requiredVyMs, computeOllieVelocity(0.54, 9.81), 1e-6);
  });

  it("snow-park-sweet-spot: 14.28 m/s at 30° stomps 18.0 m tabletop at 120 Hz", () => {
    const spec = getChallengeById("snow-park-sweet-spot");
    assertAbsClose(spec.exactAnswer, 14.28, 0.01);

    const rad = (30 * Math.PI) / 180;
    const pred = predictTrajectory(
      { x: 0, y: 0, z: 0 },
      { x: 0, y: spec.exactAnswer * Math.sin(rad), z: -spec.exactAnswer * Math.cos(rad) },
      STANDARD_GRAVITY_MS2
    );
    assertRelClose(pred.horizontalRangeM, 18.0, 0.005, "tabletop landing range");
  });

  it("snow-energy-drop: 20.0 m frictionless 30° in-run reaches 14.0 m/s at 120 Hz", () => {
    const spec = getChallengeById("snow-energy-drop");
    assertAbsClose(spec.exactAnswer, 19.98, 0.03);

    const slopeRad = (30 * Math.PI) / 180;
    const normal = { x: 0, y: Math.cos(slopeRad), z: -Math.sin(slopeRad) };
    const startDist = spec.exactAnswer;

    let s = 0;
    let vx = 0;
    let vy = 0;
    let vz = 0;
    let t = 0;

    // Integrate down the 30° frictionless ramp at 120 Hz until distance reaches startDist
    while (s < startDist && t < 10) {
      t = stepFixed120Hz(FIXED_STEP_DT, t, (dt) => {
        const forces = computeInclinedPlaneForces(
          75,
          STANDARD_GRAVITY_MS2,
          normal,
          vx,
          vz,
          0
        );
        const speedBefore = Math.hypot(vx, vy, vz);
        vx += forces.ax * dt;
        vy += forces.ay * dt;
        vz += forces.az * dt;
        const speedAfter = Math.hypot(vx, vy, vz);
        s += 0.5 * (speedBefore + speedAfter) * dt;
      });
    }

    const lipSpeed = Math.hypot(vx, vy, vz);
    assertRelClose(lipSpeed, 14.0, 0.005, "lip speed after 20 m frictionless 30° drop");
  });

  it("surf-hollow-barrel: 15.4 s period hits plunging Iribarren ξ = 1.50", () => {
    const spec = getChallengeById("surf-hollow-barrel");
    assertAbsClose(spec.exactAnswer, 15.4, 0.05);

    const wave = computeAiryWavePhysics(2.0, spec.exactAnswer, 1.8, 0.11, STANDARD_GRAVITY_MS2);
    assertRelClose(wave.iribarrenNumber, 1.5, 0.005, "Iribarren number");
    assert.equal(wave.breakerType, "plunging");
  });

  it("surf-buoyancy-catch: 34.15 L supports 50% of a 70 kg surfer in seawater", () => {
    const spec = getChallengeById("surf-buoyancy-catch");
    assertAbsClose(spec.exactAnswer, 34.15, 0.01);

    const buoy = computeSurfboardBuoyancy(spec.exactAnswer, 70, SEAWATER_DENSITY_KG_M3);
    assertRelClose(buoy.supportPercent, 50.0, 0.005, "buoyancy support percentage");
  });

  it("bike-canyon-drop: 7.83 m/s roll-off from 8.0 m cliff clears 10.0 m canyon at 120 Hz", () => {
    const spec = getChallengeById("bike-canyon-drop");
    assert.equal(spec.sport, "bike");
    assert.equal(spec.unit, "m/s");
    assertAbsClose(spec.exactAnswer, 7.83, 0.01);
    assert.equal(spec.params.dropM, 8.0);
    assert.equal(spec.params.gapM, 10.0);
    assert.equal(spec.params.massKg, 88);
    assert.equal(spec.params.catchSlopeDeg, 35);

    const sol = solveBikeCanyonDrop(8.0, 10.0, STANDARD_GRAVITY_MS2);
    assertRelClose(sol.fallTimeSec, 1.2771, 0.001, "canyon drop fall time");
    assertRelClose(sol.minRollOffSpeedMs, 7.8302, 0.001, "canyon drop speed");
    assertRelClose(sol.impactVerticalSpeedMs, 12.5284, 0.001, "canyon vertical impact speed");
    assertRelClose(sol.impactSpeedMs, 14.774, 0.001, "canyon total impact speed");

    const pred = predictTrajectory(
      { x: 0, y: 8.0, z: 0 },
      { x: 0, y: 0, z: -spec.exactAnswer },
      STANDARD_GRAVITY_MS2
    );
    assertRelClose(pred.horizontalRangeM, 10.0, 0.005, "120 Hz canyon drop range");
    assertRelClose(pred.flightTimeSec, sol.fallTimeSec, 0.005, "120 Hz canyon flight time");
  });
});

describe("4-Tier Guided Learning Ladder Curriculum", () => {
  it("exposes all 4 ordered LEARNING_TIERS with metadata and complete curricula for all 9 challenges", () => {
    const expectedIds: LearningTier[] = ["elementary", "middle", "high", "college"];
    assert.deepStrictEqual(
      LEARNING_TIERS.map((t) => t.id),
      expectedIds
    );
    for (const tier of expectedIds) {
      const meta = getLearningTierMeta(tier);
      assert.equal(meta.id, tier);
      assert.ok(meta.label.length > 0);
      assert.ok(meta.gradeBand.length > 0);
      assert.ok(meta.emoji.length > 0);
      assert.ok(meta.shortDesc.length > 0);
    }

    for (const spec of CHALLENGE_LIST) {
      const mults = expectedIds.map((t) => spec.guidedByTier[t].toleranceMult);
      assert.ok(
        mults[0] > mults[1] && mults[1] > mults[2] && mults[2] > mults[3],
        `${spec.id} tolerance multipliers must strictly tighten from elementary to college`
      );

      for (const tier of expectedIds) {
        const cur = spec.guidedByTier[tier];
        assert.equal(cur.tier, tier);
        assert.ok(cur.conceptHook.length > 20, `${spec.id}/${tier} missing conceptHook`);
        assert.ok(cur.prompt.length > 20, `${spec.id}/${tier} missing prompt`);
        assert.ok(cur.formula.length > 3, `${spec.id}/${tier} missing formula`);
        assert.ok(cur.workedSolution.length > 20, `${spec.id}/${tier} missing workedSolution`);
        assert.ok(cur.tooLowCoach.length > 10, `${spec.id}/${tier} missing tooLowCoach`);
        assert.ok(cur.tooHighCoach.length > 10, `${spec.id}/${tier} missing tooHighCoach`);
        assert.ok(cur.successCoach.length > 10, `${spec.id}/${tier} missing successCoach`);

        assert.equal(cur.steps.length, 3, `${spec.id}/${tier} must have 3 steps`);
        assert.deepStrictEqual(
          cur.steps.map((s) => s.stepNumber),
          [1, 2, 3]
        );

        const step1 = cur.steps[0];
        assert.ok(
          step1.checkPrompt && step1.checkPrompt.length > 10,
          `${spec.id}/${tier} Step 1 must have checkPrompt`
        );
        assert.ok(
          step1.checkChoices && step1.checkChoices.length === 3,
          `${spec.id}/${tier} Step 1 must have 3 checkChoices`
        );
        const correctCount = step1.checkChoices.filter((c) => c.isCorrect).length;
        assert.equal(
          correctCount,
          1,
          `${spec.id}/${tier} Step 1 must have exactly 1 correct choice`
        );
        for (const choice of step1.checkChoices) {
          assert.ok(choice.label.length > 3);
          assert.ok(choice.explanation.length > 10);
        }

        // Verify evaluateForTier behavior
        const exactEval = spec.evaluateForTier(spec.exactAnswer, tier);
        assert.equal(exactEval.passed, true);
        assert.equal(exactEval.stars, 3);
        assert.ok(exactEval.feedback.includes(cur.successCoach));

        const lowEval = spec.evaluateForTier(spec.min, tier);
        assert.equal(lowEval.passed, false);
        assert.equal(lowEval.direction, "too_low");
        assert.ok(lowEval.feedback.includes(cur.tooLowCoach));

        const highEval = spec.evaluateForTier(spec.max, tier);
        assert.equal(highEval.passed, false);
        assert.equal(highEval.direction, "too_high");
        assert.ok(highEval.feedback.includes(cur.tooHighCoach));
      }

      // Continuous challenges: 1.5 * baseTolerance must pass Elementary (2.2x) but fail High (1.0x) & College (0.65x).
      // Exact-integer math challenges (tolerance === 0): +/- 1 must fail across all tiers.
      if (spec.tolerance > 0) {
        const midOffsetVal = spec.exactAnswer + spec.tolerance * 1.5;
        assert.equal(
          spec.evaluateForTier(midOffsetVal, "elementary").passed,
          true,
          `${spec.id} 1.5x base tol must pass elementary`
        );
        assert.equal(
          spec.evaluateForTier(midOffsetVal, "high").passed,
          false,
          `${spec.id} 1.5x base tol must fail high`
        );
        assert.equal(
          spec.evaluateForTier(midOffsetVal, "college").passed,
          false,
          `${spec.id} 1.5x base tol must fail college`
        );
      } else {
        for (const tier of expectedIds) {
          assert.equal(
            spec.evaluateForTier(spec.exactAnswer - 1, tier).passed,
            false,
            `${spec.id}/${tier} exactAnswer - 1 must fail`
          );
          assert.equal(
            spec.evaluateForTier(spec.exactAnswer + 1, tier).passed,
            false,
            `${spec.id}/${tier} exactAnswer + 1 must fail`
          );
        }
      }
    }
  });
});

describe("Contract v1 Slugs & Dynamic Parametric Problem Generator", () => {
  const ALL_IDS: readonly ChallengeId[] = [
    "skate-10-stair-gap",
    "skate-planet-ollie",
    "snow-park-sweet-spot",
    "snow-energy-drop",
    "snow-algebra-gondola",
    "surf-hollow-barrel",
    "surf-buoyancy-catch",
    "bike-canyon-drop",
    "bike-fraction-bridge"
  ];
  const ALL_TIERS: readonly LearningTier[] = [
    "elementary",
    "middle",
    "high",
    "college"
  ];

  it("validates Contract v1 experimentId and skillId slugs for all 9 challenges", () => {
    const expectedSlugs: Record<
      ChallengeId,
      { experimentId: string; skillId: string }
    > = {
      "skate-10-stair-gap": {
        experimentId: "skate-lab.10-stair-gap",
        skillId: "physics.projectile-horizontal"
      },
      "skate-planet-ollie": {
        experimentId: "skate-lab.planet-ollie",
        skillId: "physics.impulse-momentum"
      },
      "snow-park-sweet-spot": {
        experimentId: "snow-lab.park-sweet-spot",
        skillId: "physics.projectile-range"
      },
      "snow-energy-drop": {
        experimentId: "snow-lab.energy-drop",
        skillId: "physics.energy-conservation"
      },
      "snow-algebra-gondola": {
        experimentId: "snow-lab.algebra-gondola",
        skillId: "math.algebra-linear"
      },
      "surf-hollow-barrel": {
        experimentId: "swell-lab.hollow-barrel",
        skillId: "physics.wave-breaking"
      },
      "surf-buoyancy-catch": {
        experimentId: "swell-lab.buoyancy-catch",
        skillId: "physics.buoyancy"
      },
      "bike-canyon-drop": {
        experimentId: "bike-lab.canyon-drop",
        skillId: "physics.cliff-drop-kinematics"
      },
      "bike-fraction-bridge": {
        experimentId: "bike-lab.fraction-bridge",
        skillId: "math.fractions"
      }
    };

    for (const id of ALL_IDS) {
      const spec = CHALLENGES[id];
      assert.equal(spec.experimentId, expectedSlugs[id].experimentId);
      assert.equal(spec.skillId, expectedSlugs[id].skillId);
      assert.ok(
        CONTRACT_SLUG_REGEX.test(spec.experimentId),
        `${id} experimentId "${spec.experimentId}" failed CONTRACT_SLUG_REGEX`
      );
      assert.ok(
        CONTRACT_SLUG_REGEX.test(spec.skillId),
        `${id} skillId "${spec.skillId}" failed CONTRACT_SLUG_REGEX`
      );
    }
  });

  it("generates deterministic, distinct, valid parametric challenges across all 9 experiments × 4 tiers", () => {
    const seeds = [101, 202, 303, 404, 505, 606, 707, 808];
    const masteryByTier: Record<LearningTier, number> = {
      elementary: 15,
      middle: 45,
      high: 75,
      college: 95
    };

    for (const id of ALL_IDS) {
      for (const tier of ALL_TIERS) {
        const mastery = masteryByTier[tier];

        // 1. Determinism check: identical inputs => identical problem
        const first = generateDynamicChallenge(id, tier, mastery, 4242);
        const second = generateDynamicChallenge(id, tier, mastery, 4242);
        assert.equal(first.exactAnswer, second.exactAnswer);
        assert.deepStrictEqual(first.params, second.params);
        assert.equal(first.min, second.min);
        assert.equal(first.max, second.max);
        assert.equal(first.defaultGuess, second.defaultGuess);
        assert.equal(first.prompt, second.prompt);
        assert.equal(first.mathLibStory, second.mathLibStory);
        assert.equal(first.equationTemplate, second.equationTemplate);
        assert.equal(first.answerDenominator, second.answerDenominator);
        assert.deepStrictEqual(first.guidedByTier, second.guidedByTier);

        // 2. Diversity & validity across seeds
        const seenSignatures = new Set<string>();
        for (const seed of seeds) {
          const spec = generateDynamicChallenge(id, tier, mastery, seed);
          seenSignatures.add(
            `${spec.exactAnswer}|${JSON.stringify(spec.params)}`
          );

          // Contract slugs preserved & valid
          assert.equal(spec.experimentId, CHALLENGES[id].experimentId);
          assert.equal(spec.skillId, CHALLENGES[id].skillId);
          assert.ok(CONTRACT_SLUG_REGEX.test(spec.experimentId));
          assert.ok(CONTRACT_SLUG_REGEX.test(spec.skillId));
          assert.ok(
            spec.mathLibStory && spec.mathLibStory.length > 20,
            `${id}/${tier}/seed=${seed} missing mathLibStory`
          );
          assert.ok(
            spec.equationTemplate && spec.equationTemplate.includes("?"),
            `${id}/${tier}/seed=${seed} equationTemplate must contain '?'`
          );

          // Bounds & defaultGuess sanity
          assert.ok(
            spec.min < spec.exactAnswer && spec.exactAnswer < spec.max,
            `${id}/${tier}/seed=${seed}: exactAnswer ${spec.exactAnswer} not inside (${spec.min}, ${spec.max})`
          );
          assert.ok(
            spec.defaultGuess >= spec.min && spec.defaultGuess <= spec.max,
            `${id}/${tier}/seed=${seed}: defaultGuess ${spec.defaultGuess} outside [${spec.min}, ${spec.max}]`
          );
          assert.equal(
            spec.evaluateForTier(spec.defaultGuess, tier).passed,
            false,
            `${id}/${tier}/seed=${seed}: defaultGuess ${spec.defaultGuess} must not trivially pass`
          );

          // Exact answer passes with 3 stars across all 4 tiers; min/max fail
          for (const evalTier of ALL_TIERS) {
            const exactEval = spec.evaluateForTier(spec.exactAnswer, evalTier);
            assert.equal(exactEval.passed, true);
            assert.equal(exactEval.stars, 3);

            const lowEval = spec.evaluateForTier(spec.min, evalTier);
            assert.equal(lowEval.passed, false);
            assert.equal(lowEval.direction, "too_low");

            const highEval = spec.evaluateForTier(spec.max, evalTier);
            assert.equal(highEval.passed, false);
            assert.equal(highEval.direction, "too_high");

            const cur = spec.guidedByTier[evalTier];
            assert.equal(cur.steps.length, 3);
            assert.equal(
              cur.steps[0].checkChoices?.filter((c) => c.isCorrect).length,
              1
            );
          }

          // Verify analytical physics accuracy & dynamic param interpolation in prompt + workedSolution
          const tierCur = spec.guidedByTier[tier];
          const allText = `${spec.prompt} ${tierCur.prompt} ${tierCur.workedSolution}`;

          switch (id) {
            case "skate-10-stair-gap": {
              const { stairCount, dropM, gapM, gravityMs2 } = spec.params;
              assert.ok(stairCount >= 6 && stairCount <= 14);
              const expected = computeHorizontalGapMinSpeed(
                dropM,
                gapM,
                gravityMs2,
                0
              );
              assertRelClose(spec.exactAnswer, expected, 0.005, `${id} exact`);
              assert.ok(
                tierCur.prompt.includes(dropM.toFixed(2)) &&
                  tierCur.prompt.includes(gapM.toFixed(2)),
                `${id}/${tier} prompt missing generated dropM/gapM (${dropM}, ${gapM})`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(2)),
                `${id}/${tier} workedSolution missing exactAnswer ${spec.exactAnswer.toFixed(2)}`
              );
              break;
            }
            case "bike-canyon-drop": {
              const { dropM, gapM, catchSlopeDeg, gravityMs2 } = spec.params;
              assert.ok(dropM >= 5.0 && dropM <= 12.0);
              assert.ok(gapM >= 7.0 && gapM <= 15.5);
              assert.ok(catchSlopeDeg >= 32 && catchSlopeDeg <= 38);
              const sol = solveBikeCanyonDrop(dropM, gapM, gravityMs2);
              assertRelClose(
                spec.exactAnswer,
                sol.minRollOffSpeedMs,
                0.005,
                `${id} exact`
              );
              assert.ok(
                tierCur.prompt.includes(dropM.toFixed(1)) &&
                  tierCur.prompt.includes(gapM.toFixed(1)),
                `${id}/${tier} prompt missing dropM/gapM (${dropM}, ${gapM})`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(2)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "snow-park-sweet-spot": {
              const { angleDeg, targetRangeM, gravityMs2 } = spec.params;
              assert.ok(angleDeg >= 24 && angleDeg <= 36);
              assert.ok(targetRangeM >= 12.0 && targetRangeM <= 26.0);
              const expected = computeSpeedForProjectileRange(
                targetRangeM,
                angleDeg,
                gravityMs2
              );
              assertRelClose(spec.exactAnswer, expected, 0.005, `${id} exact`);
              assert.ok(
                tierCur.prompt.includes(String(angleDeg)) &&
                  tierCur.prompt.includes(targetRangeM.toFixed(1)),
                `${id}/${tier} prompt missing angleDeg/targetRangeM`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(2)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "snow-energy-drop": {
              const { slopeDeg, targetSpeedMs, gravityMs2 } = spec.params;
              assert.ok(slopeDeg >= 22 && slopeDeg <= 36);
              assert.ok(targetSpeedMs >= 10.0 && targetSpeedMs <= 18.0);
              const expected =
                (targetSpeedMs * targetSpeedMs) /
                (2 * gravityMs2 * Math.sin((slopeDeg * Math.PI) / 180));
              assertRelClose(spec.exactAnswer, expected, 0.005, `${id} exact`);
              assert.ok(
                tierCur.prompt.includes(String(slopeDeg)) &&
                  tierCur.prompt.includes(targetSpeedMs.toFixed(1)),
                `${id}/${tier} prompt missing slopeDeg/targetSpeedMs`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(2)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "skate-planet-ollie": {
              const { massKg, targetHeightM } = spec.params;
              assert.ok(massKg >= 48 && massKg <= 76);
              assert.ok(targetHeightM >= 0.36 && targetHeightM <= 0.76);
              const sol = solvePlanetOllie("earth", massKg, targetHeightM);
              assertRelClose(
                spec.exactAnswer,
                sol.requiredImpulseNs,
                0.005,
                `${id} exact`
              );
              assert.ok(
                tierCur.prompt.includes(String(massKg)) &&
                  tierCur.prompt.includes(targetHeightM.toFixed(2)),
                `${id}/${tier} prompt missing massKg/targetHeightM`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(1)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "surf-hollow-barrel": {
              const { beachSlope, swellHeightM, targetXi, gravityMs2 } =
                spec.params;
              assert.ok(beachSlope >= 0.08 && beachSlope <= 0.14);
              assert.ok(swellHeightM >= 1.6 && swellHeightM <= 3.4);
              assert.equal(targetXi, 1.5);
              const expected = solvePeriodForIribarren(
                targetXi,
                beachSlope,
                swellHeightM,
                gravityMs2
              );
              assertRelClose(spec.exactAnswer, expected, 0.01, `${id} exact`);
              assert.ok(
                tierCur.prompt.includes(swellHeightM.toFixed(1)) &&
                  allText.includes(String(beachSlope)),
                `${id}/${tier} prompt missing swellHeightM/beachSlope`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(1)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "surf-buoyancy-catch": {
              const { massKg, targetSupportRatio, seawaterDensityKgM3 } =
                spec.params;
              assert.ok(massKg >= 48 && massKg <= 88);
              assert.ok(targetSupportRatio >= 0.4 && targetSupportRatio <= 0.6);
              const expected = solveMinimumBoardVolumeL(
                massKg,
                targetSupportRatio,
                seawaterDensityKgM3
              );
              assertRelClose(spec.exactAnswer, expected, 0.005, `${id} exact`);
              assert.ok(
                tierCur.prompt.includes(String(massKg)),
                `${id}/${tier} prompt missing massKg`
              );
              assert.ok(
                tierCur.workedSolution.includes(spec.exactAnswer.toFixed(2)),
                `${id}/${tier} workedSolution missing exactAnswer`
              );
              break;
            }
            case "bike-fraction-bridge": {
              const {
                denominator,
                existingNum,
                targetNum,
                helperFracANum,
                helperFracADen,
                helperFracBNum,
                helperFracBDen,
                modeCode
              } = spec.params;
              assert.equal(spec.answerDenominator, denominator);
              assert.equal(spec.unit, `/ ${denominator}`);
              assert.equal(spec.step, 1);
              assert.equal(spec.tolerance, 0);
              assert.ok(Number.isInteger(spec.exactAnswer));
              assert.equal(spec.exactAnswer, targetNum - existingNum);
              assert.ok(spec.exactAnswer > 0 && spec.exactAnswer < denominator);
              if (tier === "elementary") {
                assert.equal(modeCode, 0);
                assert.ok([4, 6, 8].includes(denominator));
                assert.equal(targetNum, denominator);
              } else if (tier === "middle") {
                assert.ok(modeCode === 1 || modeCode === 2);
                if (modeCode === 1) {
                  assert.equal(existingNum, 0);
                  assert.equal(
                    spec.exactAnswer * helperFracADen,
                    helperFracANum * denominator
                  );
                } else {
                  assert.equal(targetNum, denominator);
                  assert.equal(
                    existingNum,
                    (helperFracANum * denominator) / helperFracADen +
                      (helperFracBNum * denominator) / helperFracBDen
                  );
                }
              } else if (tier === "high") {
                assert.equal(modeCode, 1);
                assert.ok([12, 16, 18, 20].includes(denominator));
                assert.equal(
                  spec.exactAnswer * helperFracADen,
                  helperFracANum * denominator
                );
              } else {
                assert.equal(modeCode, 3);
                assert.equal(
                  spec.exactAnswer * helperFracADen * helperFracBDen,
                  helperFracANum * helperFracBNum * denominator
                );
              }
              assert.ok(
                tierCur.workedSolution.includes(String(spec.exactAnswer)),
                `${id}/${tier} workedSolution missing exactAnswer ${spec.exactAnswer}`
              );
              break;
            }
            case "snow-algebra-gondola": {
              const {
                leftCoeffA,
                leftConstB,
                rightCoeffC,
                rightConstD,
                exactX
              } = spec.params;
              assert.equal(spec.unit, "kg");
              assert.equal(spec.step, 1);
              assert.equal(spec.tolerance, 0);
              assert.ok(Number.isInteger(spec.exactAnswer));
              assert.equal(spec.exactAnswer, exactX);
              assert.equal(
                leftCoeffA * exactX + leftConstB,
                rightCoeffC * exactX + rightConstD,
                `${id}/${tier}: balance equation must hold at exactX`
              );
              const sol = solveLinearAlgebraBalance(
                leftCoeffA,
                leftConstB,
                rightCoeffC,
                rightConstD
              );
              assertAbsClose(spec.exactAnswer, sol.exactX, 1e-9);
              if (tier === "elementary") {
                assert.equal(leftCoeffA, 1);
                assert.equal(rightCoeffC, 0);
              } else if (tier === "middle") {
                assert.ok(leftCoeffA >= 2 && leftCoeffA <= 5);
                assert.equal(rightCoeffC, 0);
              } else {
                assert.ok(rightCoeffC >= 1 && leftCoeffA > rightCoeffC);
              }
              assert.ok(
                tierCur.workedSolution.includes(String(spec.exactAnswer)),
                `${id}/${tier} workedSolution missing exactAnswer ${spec.exactAnswer}`
              );
              break;
            }
          }
        }

        assert.ok(
          seenSignatures.size >= 3,
          `${id}/${tier}: expected distinct problems across seeds, got only ${seenSignatures.size}`
        );
      }
    }
  });
});

describe("Roadschool Atlas Math Labs, mathLibs & Symbolic Unknown Swapping", () => {
  it("bike-fraction-bridge: canonical 3/8 + ?/8 = 8/8 and all 4 dynamic tiers pass exact integer checks", () => {
    const canonical = getChallengeById("bike-fraction-bridge");
    assert.equal(canonical.sport, "bike");
    assert.equal(canonical.experimentId, "bike-lab.fraction-bridge");
    assert.equal(canonical.skillId, "math.fractions");
    assert.ok(CONTRACT_SLUG_REGEX.test(canonical.experimentId));
    assert.ok(CONTRACT_SLUG_REGEX.test(canonical.skillId));
    assert.equal(canonical.answerDenominator, 8);
    assert.equal(canonical.unit, "/ 8");
    assert.equal(canonical.exactAnswer, 5);
    assert.equal(canonical.equationTemplate, "3/8 + ?/8 = 8/8");
    assert.equal(solveFractionBridge(8, 3, 8).missingPlanks, 5);
    assert.equal(canonical.evaluateForTier(5, "elementary").stars, 3);
    assert.equal(canonical.evaluateForTier(4, "elementary").passed, false);
    assert.equal(canonical.evaluateForTier(6, "college").passed, false);

    // Middle tier alternates cleanly between Equivalent Fractions (modeCode=1) and Unlike-Denom Addition (modeCode=2)
    const midEven = generateDynamicChallenge("bike-fraction-bridge", "middle", 50, 100);
    const midOdd = generateDynamicChallenge("bike-fraction-bridge", "middle", 50, 101);
    assert.equal(midEven.params.modeCode, 1);
    assert.equal(midOdd.params.modeCode, 2);
    assert.ok(midEven.equationTemplate?.includes("= ?/"));
    assert.ok(midOdd.equationTemplate?.includes("= 1"));

    // High tier slope/ratio & College tier compound multiplication
    const highSpec = generateDynamicChallenge("bike-fraction-bridge", "high", 75, 204);
    assert.equal(highSpec.params.modeCode, 1);
    assert.ok([12, 16, 18, 20].includes(highSpec.answerDenominator ?? 0));

    const collegeSpec = generateDynamicChallenge("bike-fraction-bridge", "college", 95, 309);
    assert.equal(collegeSpec.params.modeCode, 3);
    assert.ok(collegeSpec.equationTemplate?.includes("×"));
    assert.ok(collegeSpec.equationTemplate?.includes("?"));
  });

  it("snow-algebra-gondola: canonical 2x + 4 = 14 (x = 5) and all 4 dynamic tiers balance exactly", () => {
    const canonical = getChallengeById("snow-algebra-gondola");
    assert.equal(canonical.sport, "snow");
    assert.equal(canonical.experimentId, "snow-lab.algebra-gondola");
    assert.equal(canonical.skillId, "math.algebra-linear");
    assert.ok(CONTRACT_SLUG_REGEX.test(canonical.experimentId));
    assert.ok(CONTRACT_SLUG_REGEX.test(canonical.skillId));
    assert.equal(canonical.unit, "kg");
    assert.equal(canonical.exactAnswer, 5);
    assert.equal(canonical.equationTemplate, "2·? + 4 = 14");
    assert.deepStrictEqual(canonical.params, {
      leftCoeffA: 2,
      leftConstB: 4,
      rightCoeffC: 0,
      rightConstD: 14,
      exactX: 5
    });
    assert.equal(solveLinearAlgebraBalance(2, 4, 0, 14).exactX, 5);
    assert.equal(canonical.evaluateForTier(5, "elementary").stars, 3);
    assert.equal(canonical.evaluateForTier(4, "elementary").passed, false);
    assert.equal(canonical.evaluateForTier(6, "college").passed, false);

    // College tier generates distributive equations on even seeds and expanded equations on odd seeds
    const collegeEven = generateDynamicChallenge("snow-algebra-gondola", "college", 95, 400);
    const collegeOdd = generateDynamicChallenge("snow-algebra-gondola", "college", 95, 401);
    assert.ok(
      collegeEven.equationTemplate?.includes("(") &&
        collegeEven.equationTemplate?.includes("?"),
      `Expected distributive equationTemplate on even seed, got "${collegeEven.equationTemplate}"`
    );
    assert.ok(
      collegeOdd.equationTemplate?.includes("?"),
      `Expected symbolic equationTemplate on odd seed, got "${collegeOdd.equationTemplate}"`
    );
    assert.equal(
      collegeEven.params.leftCoeffA * collegeEven.exactAnswer + collegeEven.params.leftConstB,
      collegeEven.params.rightCoeffC * collegeEven.exactAnswer + collegeEven.params.rightConstD
    );
    assert.equal(
      collegeOdd.params.leftCoeffA * collegeOdd.exactAnswer + collegeOdd.params.leftConstB,
      collegeOdd.params.rightCoeffC * collegeOdd.exactAnswer + collegeOdd.params.rightConstD
    );
  });

  it("rotates fresh mathLibStory word problems across sequential seeds for every experiment", () => {
    const allIds: readonly ChallengeId[] = [
      "skate-10-stair-gap",
      "skate-planet-ollie",
      "snow-park-sweet-spot",
      "snow-energy-drop",
      "snow-algebra-gondola",
      "surf-hollow-barrel",
      "surf-buoyancy-catch",
      "bike-canyon-drop",
      "bike-fraction-bridge"
    ];

    for (const id of allIds) {
      const stories = new Set<string>();
      for (let seed = 0; seed < 5; seed++) {
        const spec = generateDynamicChallenge(id, "middle", 50, seed);
        assert.ok(spec.mathLibStory && spec.mathLibStory.length > 25);
        stories.add(spec.mathLibStory);
      }
      assert.equal(
        stories.size,
        5,
        `${id} should rotate through 5 distinct mathLibStory templates across seeds 0..4`
      );
    }
  });

  it("swaps the symbolic '?' unknown position on skate-10-stair-gap and bike-canyon-drop when tier >= middle and seed % 3 === 2", () => {
    const swappableIds: readonly ChallengeId[] = [
      "skate-10-stair-gap",
      "bike-canyon-drop"
    ];
    const upperTiers: readonly LearningTier[] = ["middle", "high", "college"];

    for (const id of swappableIds) {
      // Elementary stays in kid-friendly division form even when seed % 3 === 2
      const elemSpec = generateDynamicChallenge(id, "elementary", 20, 5);
      assert.ok(
        elemSpec.equationTemplate?.includes("÷") &&
          elemSpec.equationTemplate?.endsWith("= ?"),
        `${id}/elementary seed=5 should stay division form, got "${elemSpec.equationTemplate}"`
      );

      for (const tier of upperTiers) {
        const stdSpec = generateDynamicChallenge(id, tier, 60, 4); // 4 % 3 === 1
        assert.ok(
          stdSpec.equationTemplate?.includes("÷") &&
            stdSpec.equationTemplate?.endsWith("= ?"),
          `${id}/${tier} seed=4 should use standard division form, got "${stdSpec.equationTemplate}"`
        );

        const swappedSpec = generateDynamicChallenge(id, tier, 60, 5); // 5 % 3 === 2
        assert.ok(
          swappedSpec.equationTemplate?.includes("= ? ×"),
          `${id}/${tier} seed=5 should use rearranged '= ? ×' form, got "${swappedSpec.equationTemplate}"`
        );
      }
    }
  });
});
