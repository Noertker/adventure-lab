/**
 * Verified "Solve-Then-Send" STEM challenge specifications across Skate Lab,
 * SnowLab, and SwellLab. Every `exactAnswer` is computed directly from the
 * analytical physics solvers in `@adventure-lab/physics`.
 */

import {
  PLANET_PRESETS,
  STANDARD_GRAVITY_MS2,
  type PlanetId
} from "./fidelity.js";
import {
  computeHorizontalGapMinSpeed,
  computeOllieHeight,
  computeOllieVelocity,
  computeSpeedForProjectileRange
} from "./kinematics.js";
import {
  SEAWATER_DENSITY_KG_M3,
  solveMinimumBoardVolumeL,
  solvePeriodForIribarren
} from "./surface.js";

export type ChallengeSport = "skate" | "snow" | "surf";

export type ChallengeTier = "Middle School" | "High School" | "AP Physics 1";

export type ChallengeId =
  | "skate-10-stair-gap"
  | "skate-planet-ollie"
  | "snow-park-sweet-spot"
  | "snow-energy-drop"
  | "surf-hollow-barrel"
  | "surf-buoyancy-catch";

export interface ChallengeEvaluation {
  passed: boolean;
  stars: 0 | 1 | 2 | 3;
  userValue: number;
  exactAnswer: number;
  errorAbs: number;
  errorPct: number;
  direction: "exact" | "too_low" | "too_high";
  feedback: string;
}

export interface ChallengeSpec {
  readonly id: ChallengeId;
  readonly sport: ChallengeSport;
  readonly tier: ChallengeTier;
  readonly title: string;
  readonly prompt: string;
  readonly variableLabel: string;
  readonly unit: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly defaultGuess: number;
  readonly exactAnswer: number;
  readonly tolerance: number;
  readonly formulaDisplay: string;
  readonly hints: readonly string[];
  readonly params: Readonly<Record<string, number>>;
  readonly evaluateAnswer: (userValue: number) => ChallengeEvaluation;
}

function roundTo(value: number, decimals: number): number {
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}

function createEvaluator(
  exactAnswer: number,
  tolerance: number,
  unit: string
): (userValue: number) => ChallengeEvaluation {
  return (userValue: number): ChallengeEvaluation => {
    const errorAbs = Math.abs(userValue - exactAnswer);
    const errorPct =
      Math.abs(exactAnswer) > 1e-9 ? (errorAbs / Math.abs(exactAnswer)) * 100 : 0;
    const passed = errorAbs <= tolerance;

    let direction: "exact" | "too_low" | "too_high" = "exact";
    if (errorAbs > tolerance * 0.15) {
      direction = userValue < exactAnswer ? "too_low" : "too_high";
    }

    let stars: 0 | 1 | 2 | 3;
    if (errorAbs <= tolerance * 0.5 || errorPct <= 1.0) {
      stars = 3;
    } else if (passed) {
      stars = 2;
    } else if (errorAbs <= tolerance * 2) {
      stars = 1;
    } else {
      stars = 0;
    }

    let feedback: string;
    if (stars === 3) {
      feedback = `Bullseye! ${userValue.toFixed(2)} ${unit} is within ${errorPct.toFixed(1)}% of the exact physics solution (${exactAnswer.toFixed(2)} ${unit}).`;
    } else if (stars === 2) {
      feedback = `Clean stomp! ${userValue.toFixed(2)} ${unit} clears the tolerance window (exact: ${exactAnswer.toFixed(2)} ${unit}).`;
    } else if (direction === "too_low") {
      feedback = `Too low by ${errorAbs.toFixed(2)} ${unit} (${errorPct.toFixed(1)}%). Increase your value and re-check the equation.`;
    } else {
      feedback = `Too high by ${errorAbs.toFixed(2)} ${unit} (${errorPct.toFixed(1)}%). Dial it back and re-check the equation.`;
    }

    return {
      passed,
      stars,
      userValue,
      exactAnswer,
      errorAbs,
      errorPct,
      direction,
      feedback
    };
  };
}

/**
 * Computes exact minimum approach speed to clear the 10-stair gap
 * (`dropM = 1.80 m`, `gapM = 4.20 m`) for either roll-off (`ollieHeightM = 0`)
 * or with an ollie (e.g., `ollieHeightM = 0.45 m` => `4.285 m/s` / `4.29 m/s`).
 */
export function solveSkate10StairGap(
  ollieHeightM = 0,
  gravityMs2 = STANDARD_GRAVITY_MS2
): { rollOffSpeedMs: number; withOllieSpeedMs: number; ollieVyMs: number } {
  const dropM = 1.8;
  const gapM = 4.2;
  const rollOffSpeedMs = computeHorizontalGapMinSpeed(dropM, gapM, gravityMs2, 0);
  const ollieVyMs = computeOllieVelocity(ollieHeightM, gravityMs2);
  const withOllieSpeedMs = computeHorizontalGapMinSpeed(
    dropM,
    gapM,
    gravityMs2,
    ollieVyMs
  );
  return { rollOffSpeedMs, withOllieSpeedMs, ollieVyMs };
}

export interface PlanetOllieSolution {
  planetId: PlanetId;
  gravityMs2: number;
  massKg: number;
  targetHeightM: number;
  requiredVyMs: number;
  requiredImpulseNs: number;
  earthImpulseHeightOnPlanetM: number;
}

/**
 * Dynamic solver for `skate-planet-ollie`: computes required vertical velocity
 * and impulse `J = m · v_y` to clear `targetHeightM` on any planet, plus the
 * height reached if you apply Earth's impulse on that planet.
 */
export function solvePlanetOllie(
  planetId: PlanetId,
  massKg = 60,
  targetHeightM = 0.54
): PlanetOllieSolution {
  const planet = PLANET_PRESETS[planetId];
  const requiredVyMs = computeOllieVelocity(targetHeightM, planet.gravityMs2);
  const requiredImpulseNs = massKg * requiredVyMs;
  const earthVy = computeOllieVelocity(targetHeightM, STANDARD_GRAVITY_MS2);
  const earthImpulseHeightOnPlanetM = computeOllieHeight(
    earthVy,
    planet.gravityMs2
  );
  return {
    planetId,
    gravityMs2: planet.gravityMs2,
    massKg,
    targetHeightM,
    requiredVyMs,
    requiredImpulseNs,
    earthImpulseHeightOnPlanetM
  };
}

// Compute exact answers directly from analytical solvers
const SKATE_10_STAIR_ROLLOFF = roundTo(
  computeHorizontalGapMinSpeed(1.8, 4.2, STANDARD_GRAVITY_MS2, 0),
  2
); // 6.93 m/s
const SKATE_10_STAIR_OLLIE = roundTo(
  computeHorizontalGapMinSpeed(
    1.8,
    4.2,
    STANDARD_GRAVITY_MS2,
    computeOllieVelocity(0.45, STANDARD_GRAVITY_MS2)
  ),
  2
); // 4.28 / 4.29 m/s

const SKATE_PLANET_OLLIE_EARTH = solvePlanetOllie("earth", 60, 0.54);
const SKATE_PLANET_IMPULSE_EXACT = roundTo(
  SKATE_PLANET_OLLIE_EARTH.requiredImpulseNs,
  1
); // 195.3 N·s

const SNOW_SWEET_SPOT_EXACT = roundTo(
  computeSpeedForProjectileRange(18.0, 30, STANDARD_GRAVITY_MS2),
  2
); // 14.28 m/s

const SNOW_ENERGY_DROP_EXACT = roundTo(
  (14.0 * 14.0) / (2 * STANDARD_GRAVITY_MS2 * Math.sin((30 * Math.PI) / 180)),
  2
); // 19.98 m (~20.0 m)

const SURF_BARREL_PERIOD_EXACT = roundTo(
  solvePeriodForIribarren(1.5, 0.11, 2.0, STANDARD_GRAVITY_MS2),
  1
); // 15.4 s

const SURF_BUOYANCY_EXACT = roundTo(
  solveMinimumBoardVolumeL(70, 0.5, SEAWATER_DENSITY_KG_M3),
  2
); // 34.15 L

export const CHALLENGES: Readonly<Record<ChallengeId, ChallengeSpec>> = {
  "skate-10-stair-gap": {
    id: "skate-10-stair-gap",
    sport: "skate",
    tier: "Middle School",
    title: "Clear the 10-Stair Gap",
    prompt:
      "A 10-stair concrete set drops Δy = 1.80 m vertically and spans Δz = 4.20 m horizontally on Earth (g = 9.81 m/s²). Calculate the minimum horizontal roll-off speed needed to clear the bottom step without ollieing! (Bonus: with a 0.45 m ollie, you only need 4.29 m/s.)",
    variableLabel: "Roll-Off Speed (v₀)",
    unit: "m/s",
    min: 2.0,
    max: 12.0,
    step: 0.01,
    defaultGuess: 5.5,
    exactAnswer: SKATE_10_STAIR_ROLLOFF,
    tolerance: 0.2,
    formulaDisplay: "t = √(2Δy / g),   v₀ = Δz / t",
    hints: [
      "Step 1: Find the fall time from Δy = ½·g·t² ⇒ t = √(2 × 1.80 / 9.81).",
      "Step 2: Fall time is t ≈ 0.606 s. Horizontal velocity stays constant in vacuum/air.",
      "Step 3: Divide horizontal gap by fall time: v₀ = 4.20 m / 0.606 s ≈ 6.93 m/s."
    ],
    params: {
      dropM: 1.8,
      gapM: 4.2,
      gravityMs2: STANDARD_GRAVITY_MS2,
      bonusOllieHeightM: 0.45,
      bonusOllieSpeedMs: SKATE_10_STAIR_OLLIE
    },
    evaluateAnswer: createEvaluator(SKATE_10_STAIR_ROLLOFF, 0.2, "m/s")
  },

  "skate-planet-ollie": {
    id: "skate-planet-ollie",
    sport: "skate",
    tier: "High School",
    title: "Moon vs. Earth Ollie Impulse",
    prompt:
      "A 60 kg skater needs to clear a 0.54 m handrail on Earth (g = 9.81 m/s²). Compute the required upward pop impulse J = m·v_y — then toggle to Moon gravity (1.62 m/s²) and watch that same impulse launch over 3.27 m high!",
    variableLabel: "Upward Impulse (J)",
    unit: "N·s",
    min: 60,
    max: 320,
    step: 0.1,
    defaultGuess: 160,
    exactAnswer: SKATE_PLANET_IMPULSE_EXACT,
    tolerance: 6.0,
    formulaDisplay: "v_y = √(2·g·h),   J = m·v_y",
    hints: [
      "Step 1: Solve takeoff vertical velocity from energy conservation: v_y = √(2 × 9.81 × 0.54).",
      "Step 2: v_y ≈ 3.255 m/s upward off the tail pop.",
      "Step 3: Multiply by skater mass: J = 60 kg × 3.255 m/s ≈ 195.3 N·s."
    ],
    params: {
      massKg: 60,
      targetHeightM: 0.54,
      gravityMs2: STANDARD_GRAVITY_MS2,
      requiredVyMs: roundTo(SKATE_PLANET_OLLIE_EARTH.requiredVyMs, 3)
    },
    evaluateAnswer: createEvaluator(SKATE_PLANET_IMPULSE_EXACT, 6.0, "N·s")
  },

  "snow-park-sweet-spot": {
    id: "snow-park-sweet-spot",
    sport: "snow",
    tier: "High School",
    title: "Stomp the Park Sweet Spot",
    prompt:
      "You're hitting a 30° park kicker aimed at an 18.0 m level tabletop landing on Earth (g = 9.81 m/s², neglecting drag). Solve the exact lip takeoff speed v₀ required to land right on the sweet spot!",
    variableLabel: "Takeoff Speed (v₀)",
    unit: "m/s",
    min: 6.0,
    max: 24.0,
    step: 0.01,
    defaultGuess: 12.0,
    exactAnswer: SNOW_SWEET_SPOT_EXACT,
    tolerance: 0.35,
    formulaDisplay: "R = (v₀² · sin(2α)) / g  ⇒  v₀ = √(R·g / sin(2α))",
    hints: [
      "Step 1: Compute sin(2α) = sin(60°) ≈ 0.8660.",
      "Step 2: Rearrange the range formula: v₀² = (18.0 × 9.81) / 0.8660 ≈ 203.9 m²/s².",
      "Step 3: Take the square root: v₀ = √203.9 ≈ 14.28 m/s."
    ],
    params: {
      angleDeg: 30,
      targetRangeM: 18.0,
      gravityMs2: STANDARD_GRAVITY_MS2
    },
    evaluateAnswer: createEvaluator(SNOW_SWEET_SPOT_EXACT, 0.35, "m/s")
  },

  "snow-energy-drop": {
    id: "snow-energy-drop",
    sport: "snow",
    tier: "Middle School",
    title: "Start-Gate Energy Drop",
    prompt:
      "To hit 14.0 m/s at the jump lip from rest on a frictionless 30° snow in-run (g = 9.81 m/s²), how far up the ramp (slope distance d) must you place the start gate?",
    variableLabel: "Ramp Distance (d)",
    unit: "m",
    min: 5.0,
    max: 40.0,
    step: 0.1,
    defaultGuess: 15.0,
    exactAnswer: SNOW_ENERGY_DROP_EXACT,
    tolerance: 0.5,
    formulaDisplay: "m·g·(d·sinθ) = ½·m·v²  ⇒  d = v² / (2·g·sinθ)",
    hints: [
      "Step 1: Mass cancels! Vertical drop needed is h = v² / (2g) = 14.0² / (2 × 9.81) ≈ 9.99 m.",
      "Step 2: On a 30° ramp, vertical height h = d · sin(30°) = 0.5 · d.",
      "Step 3: Multiply height by 2: d = 9.99 / 0.5 ≈ 20.0 m."
    ],
    params: {
      slopeDeg: 30,
      targetSpeedMs: 14.0,
      gravityMs2: STANDARD_GRAVITY_MS2
    },
    evaluateAnswer: createEvaluator(SNOW_ENERGY_DROP_EXACT, 0.5, "m")
  },

  "surf-hollow-barrel": {
    id: "surf-hollow-barrel",
    sport: "surf",
    tier: "AP Physics 1",
    title: "Dial the Hollow Barrel",
    prompt:
      "A shallow reef has effective seabed slope tan(β) = 0.11 and an incoming H₀ = 2.0 m swell. Solve the swell period T needed to hit a plunging Iribarren number ξ = 1.50 for a clean hollow barrel!",
    variableLabel: "Swell Period (T)",
    unit: "s",
    min: 6.0,
    max: 24.0,
    step: 0.1,
    defaultGuess: 12.0,
    exactAnswer: SURF_BARREL_PERIOD_EXACT,
    tolerance: 0.4,
    formulaDisplay:
      "L₀ = g·T²/(2π),  ξ = tan(β)/√(H₀/L₀)  ⇒  T = (ξ/tanβ)·√(2πH₀/g)",
    hints: [
      "Step 1: Solve for required deep-water wavelength: L₀ = H₀ · (ξ / tanβ)² = 2.0 × (1.50 / 0.11)² ≈ 371.9 m.",
      "Step 2: Invert Airy deep-water dispersion: T² = (2π · L₀) / g ≈ 238.2 s².",
      "Step 3: Take the square root: T ≈ 15.4 s."
    ],
    params: {
      beachSlope: 0.11,
      swellHeightM: 2.0,
      targetXi: 1.5,
      gravityMs2: STANDARD_GRAVITY_MS2
    },
    evaluateAnswer: createEvaluator(SURF_BARREL_PERIOD_EXACT, 0.4, "s")
  },

  "surf-buoyancy-catch": {
    id: "surf-buoyancy-catch",
    sport: "surf",
    tier: "High School",
    title: "Shaping Room Buoyancy",
    prompt:
      "A 70 kg surfer wants a shortboard whose displaced seawater (ρ = 1025 kg/m³) provides at least 50% of their body weight in buoyant support (F_B = 0.50·F_g). What minimum board volume (in Liters) must you shape?",
    variableLabel: "Board Volume (V)",
    unit: "L",
    min: 18.0,
    max: 60.0,
    step: 0.05,
    defaultGuess: 28.0,
    exactAnswer: SURF_BUOYANCY_EXACT,
    tolerance: 0.75,
    formulaDisplay: "F_B = ρ·V·g = 0.50·m·g  ⇒  V(L) = (0.50·m·1000) / ρ",
    hints: [
      "Step 1: Gravity g cancels on both sides of ρ · V_m³ · g = 0.50 · m · g!",
      "Step 2: Solve volume in cubic meters: V_m³ = (0.50 × 70) / 1025 ≈ 0.03415 m³.",
      "Step 3: Convert to Liters (1 m³ = 1000 L): V ≈ 34.15 L."
    ],
    params: {
      massKg: 70,
      targetSupportRatio: 0.5,
      seawaterDensityKgM3: SEAWATER_DENSITY_KG_M3
    },
    evaluateAnswer: createEvaluator(SURF_BUOYANCY_EXACT, 0.75, "L")
  }
} as const;

export const CHALLENGE_LIST: readonly ChallengeSpec[] = [
  CHALLENGES["skate-10-stair-gap"],
  CHALLENGES["skate-planet-ollie"],
  CHALLENGES["snow-park-sweet-spot"],
  CHALLENGES["snow-energy-drop"],
  CHALLENGES["surf-hollow-barrel"],
  CHALLENGES["surf-buoyancy-catch"]
];

export function getChallengeById(id: ChallengeId): ChallengeSpec {
  return CHALLENGES[id];
}

export function getChallengesBySport(sport: ChallengeSport): ChallengeSpec[] {
  return CHALLENGE_LIST.filter((c) => c.sport === sport);
}
