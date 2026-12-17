/**
 * Verified "Solve-Then-Send" STEM challenge specifications across Skate Lab,
 * SnowLab, SwellLab, and Bike Lab — each equipped with a 4-tier Guided Learning
 * Ladder (`elementary` | `middle` | `high` | `college`). Every `exactAnswer`
 * is computed directly from the analytical physics solvers in `@adventure-lab/physics`.
 */

import {
  PLANET_PRESETS,
  STANDARD_GRAVITY_MS2,
  type PlanetId
} from "./fidelity.js";
import { clamp, mulberry32 } from "./integrator.js";
import {
  computeHorizontalGapMinSpeed,
  computeOllieHeight,
  computeOllieVelocity,
  computeProjectileRange,
  computeSpeedForProjectileRange
} from "./kinematics.js";
import {
  SEAWATER_DENSITY_KG_M3,
  solveMinimumBoardVolumeL,
  solvePeriodForIribarren
} from "./surface.js";

/**
 * Roadschool Atlas Suite Contract v1 slug validator for `experimentId` and `skillId`.
 */
export const CONTRACT_SLUG_REGEX = /^[a-z0-9][a-z0-9_.-]{0,63}$/;

export type LearningTier = "elementary" | "middle" | "high" | "college";

export interface LearningTierMeta {
  readonly id: LearningTier;
  readonly label: string;
  readonly gradeBand: string;
  readonly emoji: string;
  readonly shortDesc: string;
}

export const LEARNING_TIERS: readonly LearningTierMeta[] = [
  {
    id: "elementary",
    label: "Elementary",
    gradeBand: "Grades K–5",
    emoji: "🌱",
    shortDesc: "Visual intuition, estimation & simple math"
  },
  {
    id: "middle",
    label: "Middle School",
    gradeBand: "Grades 6–8",
    emoji: "🧭",
    shortDesc: "Speed = distance / time, ratios & gravity"
  },
  {
    id: "high",
    label: "High School",
    gradeBand: "Grades 9–12",
    emoji: "📐",
    shortDesc: "Trig projectiles, conservation of energy & impulse"
  },
  {
    id: "college",
    label: "College / AP-C",
    gradeBand: "AP / Univ",
    emoji: "🚀",
    shortDesc: "Air drag, hydrodynamics, damping & exact tolerances"
  }
];

export function getLearningTierMeta(tier: LearningTier): LearningTierMeta {
  const found = LEARNING_TIERS.find((t) => t.id === tier);
  return found ?? LEARNING_TIERS[1];
}

export interface GuidedStep {
  readonly stepNumber: 1 | 2 | 3;
  readonly title: string;
  readonly instruction: string;
  readonly checkPrompt?: string;
  readonly checkChoices?: readonly {
    readonly label: string;
    readonly isCorrect: boolean;
    readonly explanation: string;
  }[];
}

export interface TierCurriculum {
  readonly tier: LearningTier;
  readonly conceptHook: string;
  readonly prompt: string;
  readonly formula: string;
  readonly steps: readonly GuidedStep[];
  readonly workedSolution: string;
  readonly toleranceMult: number; // elementary: 2.2, middle: 1.4, high: 1.0, college: 0.65
  readonly tooLowCoach: string;
  readonly tooHighCoach: string;
  readonly successCoach: string;
}

export type ChallengeSport = "skate" | "snow" | "surf" | "bike";

export type ChallengeTier = "Middle School" | "High School" | "AP Physics 1";

export type ChallengeId =
  | "skate-10-stair-gap"
  | "skate-planet-ollie"
  | "snow-park-sweet-spot"
  | "snow-energy-drop"
  | "snow-algebra-gondola"
  | "surf-hollow-barrel"
  | "surf-buoyancy-catch"
  | "bike-canyon-drop"
  | "bike-fraction-bridge";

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
  readonly experimentId: string;
  readonly skillId: string;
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
  readonly mathLibStory?: string;
  readonly answerDenominator?: number;
  readonly equationTemplate?: string;
  readonly hints: readonly string[];
  readonly params: Readonly<Record<string, number>>;
  readonly guidedByTier: Readonly<Record<LearningTier, TierCurriculum>>;
  readonly evaluateAnswer: (userValue: number) => ChallengeEvaluation;
  readonly evaluateForTier: (
    userValue: number,
    tier: LearningTier
  ) => ChallengeEvaluation;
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
  const fmtVal = (v: number): string =>
    tolerance === 0 && Number.isInteger(v) ? String(v) : v.toFixed(2);

  return (userValue: number): ChallengeEvaluation => {
    const errorAbs = Math.abs(userValue - exactAnswer);
    const errorPct =
      Math.abs(exactAnswer) > 1e-9 ? (errorAbs / Math.abs(exactAnswer)) * 100 : 0;
    const passed = tolerance === 0 ? errorAbs < 1e-9 : errorAbs <= tolerance;

    let direction: "exact" | "too_low" | "too_high" = "exact";
    if (errorAbs > (tolerance === 0 ? 1e-9 : tolerance * 0.15)) {
      direction = userValue < exactAnswer ? "too_low" : "too_high";
    }

    let stars: 0 | 1 | 2 | 3;
    if (
      passed &&
      (errorAbs <= (tolerance === 0 ? 1e-9 : tolerance * 0.5) ||
        errorPct <= 1.0)
    ) {
      stars = 3;
    } else if (passed) {
      stars = 2;
    } else if (tolerance > 0 && errorAbs <= tolerance * 2) {
      stars = 1;
    } else {
      stars = 0;
    }

    let feedback: string;
    if (stars === 3) {
      feedback = `Bullseye! ${fmtVal(userValue)} ${unit} is within ${errorPct.toFixed(1)}% of the exact physics solution (${fmtVal(exactAnswer)} ${unit}).`;
    } else if (stars === 2) {
      feedback = `Clean stomp! ${fmtVal(userValue)} ${unit} clears the tolerance window (exact: ${fmtVal(exactAnswer)} ${unit}).`;
    } else if (direction === "too_low") {
      feedback = `Too low by ${fmtVal(errorAbs)} ${unit} (${errorPct.toFixed(1)}%). Increase your value and re-check the equation.`;
    } else {
      feedback = `Too high by ${fmtVal(errorAbs)} ${unit} (${errorPct.toFixed(1)}%). Dial it back and re-check the equation.`;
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

function createTierEvaluator(
  exactAnswer: number,
  baseTolerance: number,
  unit: string,
  guidedByTier: Readonly<Record<LearningTier, TierCurriculum>>
): (userValue: number, tier: LearningTier) => ChallengeEvaluation {
  const fmtVal = (v: number): string =>
    baseTolerance === 0 && Number.isInteger(v) ? String(v) : v.toFixed(2);

  return (userValue: number, tier: LearningTier): ChallengeEvaluation => {
    const tierSpec = guidedByTier[tier];
    const effectiveTolerance = baseTolerance * tierSpec.toleranceMult;
    const errorAbs = Math.abs(userValue - exactAnswer);
    const errorPct =
      Math.abs(exactAnswer) > 1e-9 ? (errorAbs / Math.abs(exactAnswer)) * 100 : 0;
    const passed =
      effectiveTolerance === 0 ? errorAbs < 1e-9 : errorAbs <= effectiveTolerance;

    let direction: "exact" | "too_low" | "too_high" = "exact";
    if (errorAbs > (effectiveTolerance === 0 ? 1e-9 : effectiveTolerance * 0.15)) {
      direction = userValue < exactAnswer ? "too_low" : "too_high";
    }

    let stars: 0 | 1 | 2 | 3;
    if (
      passed &&
      (errorAbs <=
        (effectiveTolerance === 0 ? 1e-9 : effectiveTolerance * 0.5) ||
        errorPct <= 1.0)
    ) {
      stars = 3;
    } else if (passed) {
      stars = 2;
    } else if (effectiveTolerance > 0 && errorAbs <= effectiveTolerance * 2) {
      stars = 1;
    } else {
      stars = 0;
    }

    let feedback: string;
    if (stars === 3) {
      feedback = `${tierSpec.successCoach} (${fmtVal(userValue)} ${unit} is within ${errorPct.toFixed(1)}% of exact ${fmtVal(exactAnswer)} ${unit}.)`;
    } else if (stars === 2) {
      feedback = `${tierSpec.successCoach} (${fmtVal(userValue)} ${unit} hits the target zone; exact: ${fmtVal(exactAnswer)} ${unit}.)`;
    } else if (direction === "too_low") {
      feedback = `${tierSpec.tooLowCoach} (Short by ${fmtVal(errorAbs)} ${unit}, ${errorPct.toFixed(1)}%.)`;
    } else {
      feedback = `${tierSpec.tooHighCoach} (Over by ${fmtVal(errorAbs)} ${unit}, ${errorPct.toFixed(1)}%.)`;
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

export interface BikeCanyonDropSolution {
  dropM: number;
  gapM: number;
  gravityMs2: number;
  fallTimeSec: number;
  minRollOffSpeedMs: number;
  impactVerticalSpeedMs: number;
  impactSpeedMs: number;
}

/**
 * Analytical solver for `bike-canyon-drop`: horizontal roll-off (0°) from a
 * `dropM` cliff deck across a `gapM` canyon gap onto the steep catch-slope.
 */
export function solveBikeCanyonDrop(
  dropM = 8.0,
  gapM = 10.0,
  gravityMs2 = STANDARD_GRAVITY_MS2
): BikeCanyonDropSolution {
  const g = Math.max(0.1, gravityMs2);
  const safeDrop = Math.max(0, dropM);
  const fallTimeSec = Math.sqrt((2 * safeDrop) / g);
  const minRollOffSpeedMs = computeHorizontalGapMinSpeed(safeDrop, gapM, g, 0);
  const impactVerticalSpeedMs = g * fallTimeSec;
  const impactSpeedMs = Math.hypot(minRollOffSpeedMs, impactVerticalSpeedMs);
  return {
    dropM: safeDrop,
    gapM,
    gravityMs2: g,
    fallTimeSec,
    minRollOffSpeedMs,
    impactVerticalSpeedMs,
    impactSpeedMs
  };
}

export interface FractionBridgeSolution {
  denominator: number;
  existingNum: number;
  targetNum: number;
  missingPlanks: number;
  fractionDisplay: string;
}

/**
 * Analytical solver for `bike-fraction-bridge`: computes the exact integer
 * count of `1/denominator` planks required to span from `existingNum` to `targetNum`.
 */
export function solveFractionBridge(
  denominator = 8,
  existingNum = 3,
  targetNum = 8
): FractionBridgeSolution {
  const safeDenom = Math.max(1, Math.round(denominator));
  const missingPlanks = targetNum - existingNum;
  return {
    denominator: safeDenom,
    existingNum,
    targetNum,
    missingPlanks,
    fractionDisplay: `${missingPlanks}/${safeDenom}`
  };
}

export interface LinearAlgebraBalanceSolution {
  leftCoeffA: number;
  leftConstB: number;
  rightCoeffC: number;
  rightConstD: number;
  netCoeff: number;
  netConst: number;
  exactX: number;
  balancedWeightKg: number;
}

/**
 * Analytical solver for `snow-algebra-gondola`: solves the linear balance
 * equation `leftCoeffA * x + leftConstB = rightCoeffC * x + rightConstD`.
 */
export function solveLinearAlgebraBalance(
  leftCoeffA = 2,
  leftConstB = 4,
  rightCoeffC = 0,
  rightConstD = 14
): LinearAlgebraBalanceSolution {
  const netCoeff = leftCoeffA - rightCoeffC;
  const netConst = rightConstD - leftConstB;
  const exactX = Math.abs(netCoeff) > 1e-9 ? netConst / netCoeff : 0;
  const balancedWeightKg = leftCoeffA * exactX + leftConstB;
  return {
    leftCoeffA,
    leftConstB,
    rightCoeffC,
    rightConstD,
    netCoeff,
    netConst,
    exactX,
    balancedWeightKg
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

const BIKE_CANYON_DROP_SOL = solveBikeCanyonDrop(8.0, 10.0, STANDARD_GRAVITY_MS2);
const BIKE_CANYON_DROP_EXACT = roundTo(BIKE_CANYON_DROP_SOL.minRollOffSpeedMs, 2); // 7.83 m/s

// ---------------------------------------------------------------------------
// 4-Tier Guided Curricula for all 7 Adventure Lab experiments
// ---------------------------------------------------------------------------

const SKATE_10_STAIR_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Gravity pulls you down at the exact same speed no matter how fast you roll forward—so rolling faster carries you farther before your wheels touch down!",
    prompt:
      "You roll off a 10-stair drop (1.8 m tall, about a grown-up's height) and spend just over half a second (0.6 s) in the air. How fast do you need to roll to fly across all 4.2 meters of stairs?",
    formula: "Speed ≈ Distance ÷ Air Time   (4.2 m ÷ 0.6 s)",
    steps: [
      {
        stepNumber: 1,
        title: "Build Intuition: Roll Faster, Fly Farther!",
        instruction:
          "Before moving the slider, think about what happens to your air time when you roll faster off a flat ledge.",
        checkPrompt:
          "If you roll TWICE as fast off the top stair, what happens to your air time?",
        checkChoices: [
          {
            label: "It stays the same, so you fly twice as far!",
            isCorrect: true,
            explanation:
              "Spot on! Gravity only pulls straight down, so rolling faster forward keeps the exact same air time and carries you twice as far!"
          },
          {
            label: "You stay in the air twice as long.",
            isCorrect: false,
            explanation:
              "Good guess, but sideways speed doesn't fight gravity—only an upward ollie jump adds air time!"
          },
          {
            label: "You drop straight down faster.",
            isCorrect: false,
            explanation:
              "Gravity pulls down at the same rate whether you're stopped or zooming forward!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Estimate the Roll-Off Speed",
        instruction:
          "Think of 4.2 ÷ 0.6 just like 42 ÷ 6 = 7! Slide the Roll-Off Speed right around 6.9 to 7.0 m/s."
      },
      {
        stepNumber: 3,
        title: "Send It & Watch Gravity!",
        instruction:
          "Hit 🚀 SEND IT! Watch your skater arc past the bottom concrete step while the red gravity arrow pulls down the entire flight."
      }
    ],
    workedSolution:
      "1) Air time for a 1.8 m drop is about 0.6 seconds.\n2) Think of 4.2 ÷ 0.6 just like 42 ÷ 6 = 7!\n3) Because the exact air time is slightly longer (0.606 s), the exact speed is 6.93 m/s — right next to 7 m/s!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Oof, clipped the bottom stairs! Try rolling a little faster—think 42 ÷ 6 = 7 m/s!",
    tooHighCoach:
      "Whoa, way past the stairs! Dial your speed back closer to 7 m/s (4.2 ÷ 0.6).",
    successCoach:
      "Awesome stomp! You cleared all 10 stairs cleanly with your speed estimate!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Horizontal motion and vertical gravity act independently, so fall time depends only on stair height while gap clearance equals speed times fall time.",
    prompt:
      "A 10-stair set drops Δy = 1.80 m and spans Δz = 4.20 m. Given fall time t ≈ 0.606 s on Earth (g = 9.81 m/s²), solve v₀ = Δz / t to clear the bottom step!",
    formula: "t = √(2·Δy / g) ≈ 0.606 s,   v₀ = Δz / t",
    steps: [
      {
        stepNumber: 1,
        title: "Check Independence of Motion",
        instruction:
          "Lock in how vertical air time controls the minimum roll-off speed.",
        checkPrompt:
          "Which change would let you clear the same 4.20 m gap at a SLOWER forward speed?",
        checkChoices: [
          {
            label: "Popping an upward ollie to stay in the air longer",
            isCorrect: true,
            explanation:
              "Exactly! More air time t means v₀ = Δz / t gets smaller—a 0.45 m ollie drops the needed speed all the way to 4.29 m/s!"
          },
          {
            label: "Carrying a heavier backpack",
            isCorrect: false,
            explanation:
              "Mass cancels in free-fall! A heavier skater falls in the exact same 0.606 s."
          },
          {
            label: "Changing deck width without changing speed",
            isCorrect: false,
            explanation:
              "Your center of mass still falls 1.80 m in 0.606 s, so you still need the same forward speed."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Calculate v₀ = Distance ÷ Time",
        instruction:
          "Divide the 4.20 m horizontal gap by the 0.606 s fall time, then dial the slider to your answer."
      },
      {
        stepNumber: 3,
        title: "Launch & Inspect 3D Physics",
        instruction:
          "Hit 🚀 SEND IT! Watch the real-time trajectory arc and check your landing distance past the bottom stair."
      }
    ],
    workedSolution:
      "1) Find fall time: t = √(2 × 1.80 / 9.81) = √(0.367) ≈ 0.606 s.\n2) Use Speed = Distance ÷ Time: v₀ = 4.20 m / 0.606 s = 6.93 m/s.\n3) Check: 6.93 m/s × 0.606 s = 4.20 m!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Short of the landing! Re-check 4.20 ÷ 0.606 and boost your forward speed.",
    tooHighCoach:
      "Overshot the exact minimum speed! Divide 4.20 m by 0.606 s and dial it back.",
    successCoach:
      "Clean clearance! Your v = d / t calculation nailed the 10-stair gap!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Zero initial vertical velocity turns a 2D stair gap into two decoupled 1D kinematic equations linked by the shared flight time t.",
    prompt:
      "Solve the exact horizontal launch speed v₀ needed to clear Δz = 4.20 m across a Δy = 1.80 m concrete stair set (v_y0 = 0, g = 9.81 m/s², neglecting drag).",
    formula: "Δy = ½·g·t²  ⇒  v₀ = Δz · √(g / 2Δy)",
    steps: [
      {
        stepNumber: 1,
        title: "Scaling Law Check",
        instruction:
          "Inspect the coupled projectile expression v₀ = Δz·√(g / 2Δy) before plugging in numbers.",
        checkPrompt:
          "If you double the stair drop height Δy while keeping Δz fixed, how does the required roll-off speed v₀ change?",
        checkChoices: [
          {
            label: "It decreases by a factor of √2 (about 0.707×)",
            isCorrect: true,
            explanation:
              "Correct! Doubling Δy multiplies flight time t = √(2Δy/g) by √2, so v₀ = Δz/t scales by 1/√2."
          },
          {
            label: "It cuts exactly in half (0.5×)",
            isCorrect: false,
            explanation:
              "Remember Δy is proportional to t², not t—so doubling Δy increases t by √2, not 2."
          },
          {
            label: "It stays unchanged because x and y are independent",
            isCorrect: false,
            explanation:
              "While accelerations decouple, both axes share the flight time t determined by Δy!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve Analytically & Dial Slider",
        instruction:
          "Compute t = √(3.60 / 9.81) and v₀ = 4.20 / t to two decimal places, then set the slider."
      },
      {
        stepNumber: 3,
        title: "Verify in 3D & Check Energy",
        instruction:
          "Hit 🚀 SEND IT! Confirm your 120 Hz parabola clears 4.20 m and watch potential energy convert to vertical kinetic energy."
      }
    ],
    workedSolution:
      "1) Vertical kinematics: 1.80 = ½(9.81)t² ⇒ t = √(3.60 / 9.81) = 0.6058 s.\n2) Horizontal kinematics: v₀ = Δz / t = 4.20 / 0.6058 = 6.93 m/s.\n3) Bonus check: adding a 0.45 m ollie gives v_y0 = √(2·9.81·0.45) = 2.97 m/s, extending flight time to 0.980 s and dropping v₀ to 4.29 m/s.",
    toleranceMult: 1.0,
    tooLowCoach:
      "Clipped the 10th step! Recompute t = √(2·1.80 / 9.81) and v₀ = 4.20 / t.",
    tooHighCoach:
      "Too hot for the exact minimum threshold! Verify v₀ = 4.20 · √(9.81 / 3.60).",
    successCoach:
      "Textbook kinematics! Your exact horizontal launch velocity cleared the 10-stair set!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Under vacuum kinematics v₀ = Δz√(g/2Δy) is exact, while real-world quadratic air drag F_d = −½ρC_dA|v|v adds a small coupled ODE perturbation.",
    prompt:
      "Compute the exact vacuum-limit roll-off speed v₀ for Δy = 1.80 m, Δz = 4.20 m (g = 9.81 m/s²) within tight AP-C precision, then compare against quadratic drag in the 3D sim.",
    formula: "m·r̈ = m·g − ½ρC_dA|v|v   (vacuum limit: v₀ = Δz·√(g/2Δy))",
    steps: [
      {
        stepNumber: 1,
        title: "Order-of-Magnitude Drag Perturbation",
        instruction:
          "Estimate whether aerodynamic drag meaningfully shifts the 10-stair clearance before solving the vacuum limit.",
        checkPrompt:
          "In standard air (ρ = 1.225 kg/m³, C_dA ≈ 0.45 m², m = 65 kg), roughly how much does quadratic drag shorten the 4.20 m range over 0.606 s?",
        checkChoices: [
          {
            label: "Less than ~4 cm (< 1%), because drag impulse at 7 m/s over 0.6 s is small",
            isCorrect: true,
            explanation:
              "Exactly! a_dx ≈ −(½ρC_dAv₀²)/m ≈ −0.20 m/s², giving Δz_drag ≈ ½a_dx t² ≈ −0.037 m (< 0.9%)."
          },
          {
            label: "About 1.5 m (> 35%), making vacuum kinematics unusable",
            isCorrect: false,
            explanation:
              "Quadratic drag dominates at high speeds (20+ m/s) or long hang times, not a 0.6 s skate gap at 7 m/s."
          },
          {
            label: "Zero — quadratic drag only acts vertically",
            isCorrect: false,
            explanation:
              "Drag opposes the full 3D velocity vector (−v̂), coupling both x and y components."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Precision Analytical Evaluation",
        instruction:
          "Evaluate v₀ = 4.20 × √(9.81 / 3.60) to 0.01 m/s and position the slider squarely inside the narrow College tolerance window."
      },
      {
        stepNumber: 3,
        title: "Send & Audit Force Vectors + Work-Energy",
        instruction:
          "Hit 🚀 SEND IT! Inspect the 120 Hz drag vector and verify the work-energy residual E_i + W_drag = E_f."
      }
    ],
    workedSolution:
      "1) Exact analytical vacuum solution: t = √(2Δy/g) = √(3.60/9.81) = 0.60578 s ⇒ v₀ = 4.20 / 0.60578 = 6.933 m/s (6.93 m/s).\n2) First-order drag perturbation: a_dx ≈ −(½ρC_dAv₀²)/m ≈ −(0.5×1.225×0.45×48.1)/65 ≈ −0.204 m/s² ⇒ Δz_drag ≈ ½a_dx t² ≈ −0.037 m.\n3) Vacuum kinematics predicts clearance within 0.9%; exact solver target is 6.93 m/s.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Check significant figures in t = √(3.60 / 9.81) = 0.6058 s.",
    tooHighCoach:
      "Above tight AP-C tolerance. Re-evaluate v₀ = 4.20 / 0.60578 to 0.01 m/s precision.",
    successCoach:
      "Precision stomp! Within AP-C tolerance of the exact analytical solution!"
  }
};

const SKATE_PLANET_OLLIE_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "A stronger upward pop push launches you higher—and the exact same push sends you SIX times higher on the Moon where gravity is super weak!",
    prompt:
      "A 60 kg skater needs an upward jump speed of about 3.25 m/s to ollie onto a knee-high rail (0.54 m). Multiply mass (60) by jump speed (3.25) to find the pop push!",
    formula: "Pop Push (Impulse) = Mass × Jump Speed   (60 × 3.25)",
    steps: [
      {
        stepNumber: 1,
        title: "Moon Gravity Superpower",
        instruction:
          "Think about how gravity changes your jump height when you skate in outer space!",
        checkPrompt:
          "If you do the EXACT same ollie pop on the Moon as on Earth, what happens?",
        checkChoices: [
          {
            label: "You soar way higher (~6× higher!) because Moon gravity is weak!",
            isCorrect: true,
            explanation:
              "You got it! Weak Moon gravity takes way longer to slow you down, so your 0.54 m Earth ollie turns into a giant 3.27 m Moon launch!"
          },
          {
            label: "You jump the exact same height because your legs didn't change.",
            isCorrect: false,
            explanation:
              "Your takeoff speed is the same, but weaker gravity pulls down much less gently—so you climb way higher!"
          },
          {
            label: "You can't jump at all without air.",
            isCorrect: false,
            explanation:
              "You push off the solid ground, not the air—so ollies work great in a vacuum!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Chunk-Multiply 60 × 3.25",
        instruction:
          "Split 60 × 3.25 into easy pieces: 60 × 3 = 180, plus a quarter of 60 (15) = 195! Slide the Upward Impulse right near 195 N·s."
      },
      {
        stepNumber: 3,
        title: "Send on Earth — Then Try the Moon!",
        instruction:
          "Hit 🚀 SEND IT! Clear the 0.54 m rail on Earth, then switch planets to Moon gravity and watch yourself fly over 3 meters high!"
      }
    ],
    workedSolution:
      "1) Jump speed needed for 0.54 m is about 3.25 m/s.\n2) Split 60 × 3.25 into friendly pieces: 60 × 3 = 180, and a quarter of 60 is 15.\n3) Add them up: 180 + 15 = 195 N·s (exact: 195.3 N·s)!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Not quite high enough to clear the rail! Try adding 180 + 15 = 195 N·s.",
    tooHighCoach:
      "Whoa, way over the rail! Remember 60 × 3 = 180, plus 15 is 195 N·s.",
    successCoach:
      "Mega pop! You cleared the handrail cleanly—now toggle Moon gravity for liftoff!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Impulse is the total push (`mass × velocity change`) your legs deliver to the tail—more mass or higher jump speed requires proportionally more impulse.",
    prompt:
      "To clear a 0.54 m rail on Earth, a 60 kg skater must pop upward at v_y = 3.255 m/s. Calculate the required upward impulse J = m · v_y!",
    formula: "v_y = √(2·g·h) ≈ 3.255 m/s,   J = m · v_y",
    steps: [
      {
        stepNumber: 1,
        title: "Mass & Impulse Ratio",
        instruction:
          "Check how impulse scales when two different skaters clear the same rail.",
        checkPrompt:
          "If a 30 kg younger skater ollies to the SAME 0.54 m rail on Earth, how much upward impulse J do they need?",
        checkChoices: [
          {
            label: "Half as much (97.7 N·s) because they have half the mass for the same v_y",
            isCorrect: true,
            explanation:
              "Right! Both skaters need the same takeoff speed v_y = 3.255 m/s, so half the mass means half the impulse J = m·v_y."
          },
          {
            label: "The exact same 195.3 N·s because the rail height is identical",
            isCorrect: false,
            explanation:
              "Height sets takeoff speed v_y, but impulse J = m·v_y still depends directly on mass m."
          },
          {
            label: "Twice as much because lighter skaters need more pop",
            isCorrect: false,
            explanation:
              "Less mass takes less push to reach the same speed!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Compute J = m · v_y",
        instruction:
          "Multiply 60 kg × 3.255 m/s and set the Upward Impulse slider to your result."
      },
      {
        stepNumber: 3,
        title: "Send & Compare Planets",
        instruction:
          "Hit 🚀 SEND IT! Watch the 0.54 m Earth apex, then toggle Moon (1.62 m/s²) to see that exact impulse reach 3.27 m!"
      }
    ],
    workedSolution:
      "1) Takeoff vertical speed for 0.54 m on Earth: v_y = √(2 × 9.81 × 0.54) = 3.255 m/s.\n2) Impulse = mass × velocity change: J = 60 kg × 3.255 m/s = 195.3 N·s.\n3) On the Moon (g = 1.62 m/s²), that same 3.255 m/s reaches h = 3.255² / (2 × 1.62) = 3.27 m!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Clipped the handrail! Multiply 60 kg × 3.255 m/s and boost your pop impulse.",
    tooHighCoach:
      "Over-popped past the exact target! Re-check 60 × 3.255 and dial it back.",
    successCoach:
      "Locked on! Your impulse J = m·v_y cleared the rail with precision!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Combining the impulse-momentum theorem (`J = Δp = m·v_y`) with energy conservation (`½mv_y² = mgh`) links leg push directly to ollie apex height across any planet.",
    prompt:
      "A 60 kg skater ollies over a 0.54 m rail on Earth (g = 9.81 m/s²). Solve the vertical impulse J = m·√(2gh) required at pop takeoff.",
    formula: "½m·v_y² = m·g·h  ⇒  J = m·√(2·g·h)",
    steps: [
      {
        stepNumber: 1,
        title: "Gravitational Scaling Check",
        instruction:
          "Express apex height h in terms of fixed impulse J, mass m, and gravity g.",
        checkPrompt:
          "With constant impulse J applied on different planets, how does apex height h scale with surface gravity g?",
        checkChoices: [
          {
            label: "Inversely proportional (h ∝ 1/g), since h = J² / (2m²g)",
            isCorrect: true,
            explanation:
              "Spot on! Fixed impulse fixes v_y = J/m, so h = v_y²/(2g) = J²/(2m²g) scales as 1/g—6.06× higher on the Moon!"
          },
          {
            label: "Inversely with √g (h ∝ 1/√g)",
            isCorrect: false,
            explanation:
              "That's the scaling for required J at fixed h; for fixed J, h = v_y²/(2g) is purely 1/g."
          },
          {
            label: "Directly proportional to g (h ∝ g)",
            isCorrect: false,
            explanation:
              "Stronger gravity pulls you down faster and reduces apex height."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve J = m·√(2gh)",
        instruction:
          "Evaluate v_y = √(2 × 9.81 × 0.54), multiply by 60 kg, and dial the slider to the nearest 0.1 N·s."
      },
      {
        stepNumber: 3,
        title: "Send & Watch KE ↔ PE Exchange",
        instruction:
          "Hit 🚀 SEND IT! Track kinetic-to-potential energy swap at the 0.54 m apex, then switch to Moon/Mars/Jupiter!"
      }
    ],
    workedSolution:
      "1) Energy conservation: v_y = √(2·g·h) = √(2 × 9.81 × 0.54) = √(10.5948) = 3.255 m/s.\n2) Impulse-momentum theorem: J = Δp_y = m·v_y = 60 × 3.255 = 195.3 N·s.\n3) Planet scaling check: g_Earth / g_Moon = 9.81 / 1.62 = 6.056 ⇒ h_Moon = 0.54 × 6.056 = 3.27 m.",
    toleranceMult: 1.0,
    tooLowCoach:
      "Below 0.54 m clearance! Recompute J = 60 · √(2 × 9.81 × 0.54).",
    tooHighCoach:
      "Above the exact required impulse! Check √(10.595) ≈ 3.255 m/s times 60 kg.",
    successCoach:
      "Nailed the impulse-momentum equation! Now test h ∝ 1/g on the Moon!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Net impulse ∫(F_N − mg)dt equals m·v_y at liftoff, so ground-reaction force during a ~0.12 s tail snap must exceed weight by J/Δt to impart target vertical momentum.",
    prompt:
      "Determine the exact net vertical impulse J = ∫F_net,y dt required for a 60 kg skater to elevate their center of mass by Δh = 0.54 m on Earth (g = 9.81 m/s²).",
    formula: "J_net = ∫(F_N − mg)dt = m·√(2gΔh),   h(g) = J_net² / (2m²g)",
    steps: [
      {
        stepNumber: 1,
        title: "Ground-Reaction Force Analysis",
        instruction:
          "Distinguish net vertical impulse J_net from total normal-force impulse during push-off.",
        checkPrompt:
          "If the skater's tail pop push lasts Δt = 0.12 s, what average TOTAL normal force F_N must the ground exert?",
        checkChoices: [
          {
            label: "F_N = mg + J/Δt ≈ 589 N + 1628 N ≈ 2216 N (~3.8 bodyweights)",
            isCorrect: true,
            explanation:
              "Exactly! The ground must first support weight mg = 588.6 N AND deliver net upward force J/Δt = 1627.5 N to accelerate the skater."
          },
          {
            label: "F_N = J/Δt ≈ 1628 N only, ignoring weight during pop",
            isCorrect: false,
            explanation:
              "Gravity continues acting throughout the 0.12 s push-off, so F_net = F_N − mg ⇒ F_N = mg + J/Δt."
          },
          {
            label: "F_N = mg ≈ 589 N, because normal force always equals weight",
            isCorrect: false,
            explanation:
              "If F_N = mg, net vertical acceleration is zero and the skater never leaves the ground!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Compute J_net to 0.1 N·s",
        instruction:
          "Evaluate J_net = 60 × √(2 × 9.81 × 0.54) and lock the slider inside the narrow AP-C window."
      },
      {
        stepNumber: 3,
        title: "Send & Audit Peak Energy J²/(2m)",
        instruction:
          "Hit 🚀 SEND IT! Verify peak vertical kinetic energy J²/(2m) = 317.8 J equals mgh on Earth and Moon alike."
      }
    ],
    workedSolution:
      "1) From W_g = −ΔK: v_y0 = √(2gΔh) = √(2 × 9.81 × 0.54) = 3.25497 m/s.\n2) Net impulse: J_net = m·v_y0 = 60 × 3.25497 = 195.30 N·s.\n3) Total normal impulse over Δt = 0.12 s is J_N = J_net + mgΔt = 195.3 + 70.6 = 265.9 N·s (F_N,avg ≈ 2.22 kN). On the Moon (g = 1.62 m/s²), h = J_net²/(2m²g) = 3.270 m.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Verify 60 × √(10.5948) = 195.3 N·s.",
    tooHighCoach:
      "Above tight AP-C tolerance. Re-check J_net = 60 × 3.2550 N·s.",
    successCoach:
      "Exact impulse-momentum solution! 317.8 J of vertical takeoff energy verified!"
  }
};

const SNOW_SWEET_SPOT_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Every park jump has a sweet spot—too slow and you land short on the flat deck (knuckle!), too fast and you overshoot past the landing!",
    prompt:
      "You're hitting a 30° snow jump to reach an 18-meter tabletop landing. At 10 m/s you only fly ~9 meters, while 14.3 m/s flies all 18 meters! Dial in the sweet-spot speed!",
    formula: "Double the jump distance ≈ 1.43 × the speed   (10 × 1.43 ≈ 14.3 m/s)",
    steps: [
      {
        stepNumber: 1,
        title: "Speed Boost Magic",
        instruction:
          "Before adjusting the slider, notice how jump distance grows super fast when you go a little quicker!",
        checkPrompt:
          "If 10 m/s lands halfway across the 18 m table (at ~9 m), what speed should you try next?",
        checkChoices: [
          {
            label: "Around 14 m/s — a little extra speed adds a LOT of jump distance!",
            isCorrect: true,
            explanation:
              "Boom! Extra speed makes you fly faster forward AND stay in the air longer, so 14.3 m/s doubles your jump distance!"
          },
          {
            label: "20 m/s — double the distance always needs double the speed.",
            isCorrect: false,
            explanation:
              "Whoa, 20 m/s would launch you 4× farther (~35 meters) — way past the landing!"
          },
          {
            label: "5 m/s — slower speeds float farther.",
            isCorrect: false,
            explanation:
              "Slower speeds mean less upward lift and shorter distance—you'd land right at the lip!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Dial In the Sweet Spot",
        instruction:
          "Because doubling distance needs about 1.43× the speed, slide Takeoff Speed right around 14.3 m/s!"
      },
      {
        stepNumber: 3,
        title: "Send the Park Tabletop!",
        instruction:
          "Hit 🚀 SEND IT! Watch your skier soar over the 18 m tabletop and stomp the landing sweet spot!"
      }
    ],
    workedSolution:
      "1) On this 30° kicker, 10 m/s flies about 8.8 meters.\n2) Because distance grows with speed × speed, going from 10 m/s to ~14.3 m/s doubles the jump distance to 18.0 meters!\n3) Exact sweet-spot speed: 14.28 m/s.",
    toleranceMult: 2.2,
    tooLowCoach:
      "Knuckled short on the flat deck! Bump your speed closer to 14.3 m/s.",
    tooHighCoach:
      "Overshot the sweet spot! Remember 20 m/s flies 4× farther—dial back near 14.3 m/s!",
    successCoach:
      "Stomped the sweet spot! Butter-smooth landing on the 18 m park jump!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "A 30° ramp splits your takeoff speed into upward lift (half your speed!) and forward speed (87% of your speed), creating a smooth parabolic arc.",
    prompt:
      "On a 30° snow kicker, jump distance follows R ≈ 0.0883 · v₀² on Earth. Solve what lip speed v₀ gives an exact R = 18.0 m tabletop landing!",
    formula: "v₀² = R ÷ 0.0883   ⇒   v₀ = √(18.0 ÷ 0.0883)",
    steps: [
      {
        stepNumber: 1,
        title: "Why Range Scales with Speed Squared",
        instruction:
          "Think about both the vertical and horizontal effects of speeding up on a ramp.",
        checkPrompt:
          "On a 30° ramp, why does doubling your takeoff speed v₀ make you jump 4× farther?",
        checkChoices: [
          {
            label: "You move 2× faster forward AND stay in the air 2× longer (2 × 2 = 4×)!",
            isCorrect: true,
            explanation:
              "Yes! Horizontal speed doubles AND vertical pop doubles (doubling hang time), so distance = speed × time quadruples!"
          },
          {
            label: "Gravity becomes 4× weaker when you go fast.",
            isCorrect: false,
            explanation:
              "Gravity stays fixed at 9.81 m/s² no matter how fast you launch."
          },
          {
            label: "Snow friction stops pulling you back in midair.",
            isCorrect: false,
            explanation:
              "True that snow friction ends at the lip, but the 4× jump comes from doubling both speed and air time!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Divide & Take the Square Root",
        instruction:
          "Compute 18.0 ÷ 0.0883 ≈ 203.9, then take √203.9 (hint: 14² = 196, 14.3² ≈ 204). Dial your slider!"
      },
      {
        stepNumber: 3,
        title: "Send & Inspect Apex + Air Time",
        instruction:
          "Hit 🚀 SEND IT! Watch your 3D flight across the 18 m tabletop and check the live air-time telemetry."
      }
    ],
    workedSolution:
      "1) For a 30° ramp on Earth, R / v₀² = sin(60°) / 9.81 ≈ 0.08828 s²/m.\n2) Solve v₀² = 18.0 / 0.08828 ≈ 203.9 m²/s².\n3) Take the square root: √203.9 = 14.28 m/s!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Landed short of 18 m! Check √(18.0 / 0.0883) ≈ √203.9 and raise your speed.",
    tooHighCoach:
      "Sent it past the sweet spot! Check √203.9 ≈ 14.28 m/s and dial it back.",
    successCoach:
      "Clean tabletop stomp! Your square-root speed solver hit 18.0 m right on cue!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Decomposing takeoff velocity into v_x = v₀cos(30°) and v_y = v₀sin(30°) yields the classic level-ground range formula R = v₀²sin(2α)/g.",
    prompt:
      "A park kicker launches at α = 30° toward a level R = 18.0 m landing sweet spot (g = 9.81 m/s², neglecting drag). Solve the exact takeoff speed v₀.",
    formula: "R = (v₀² · sin(2α)) / g   ⇒   v₀ = √(R·g / sin(60°))",
    steps: [
      {
        stepNumber: 1,
        title: "Optimal Launch Angle Check",
        instruction:
          "Analyze the trigonometric factor sin(2α) in the projectile range equation.",
        checkPrompt:
          "Which launch angle α maximizes horizontal range R on level ground for a fixed speed v₀ (neglecting drag)?",
        checkChoices: [
          {
            label: "45°, because sin(2α) = sin(90°) = 1 reaches its maximum",
            isCorrect: true,
            explanation:
              "Exactly! sin(2α) peaks at 2α = 90° (α = 45°), while complementary angles like 30° and 60° share sin(60°) = sin(120°) = 0.866."
          },
          {
            label: "30°, because sin(30°) = 0.5 splits velocity evenly",
            isCorrect: false,
            explanation:
              "At 30°, sin(2α) = sin(60°) ≈ 0.866, which is 86.6% of the maximum 45° range."
          },
          {
            label: "60°, because higher arcs always fly farther",
            isCorrect: false,
            explanation:
              "60° has longer flight time, but smaller horizontal speed—giving the exact same level range as 30°!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Invert the Range Formula",
        instruction:
          "Plug sin(60°) = 0.8660 into v₀ = √(18.0 × 9.81 / 0.8660) and set your slider to two decimal places."
      },
      {
        stepNumber: 3,
        title: "Send & Verify Flight Time",
        instruction:
          "Hit 🚀 SEND IT! Confirm your 120 Hz trajectory lands at R = 18.0 m with flight time T = 2v₀sin(30°)/g ≈ 1.46 s."
      }
    ],
    workedSolution:
      "1) sin(2α) = sin(60°) = 0.8660.\n2) Rearrange R = v₀²sin(2α)/g ⇒ v₀² = (18.0 × 9.81) / 0.8660 = 203.90 m²/s².\n3) Take the square root: v₀ = √203.90 = 14.28 m/s (flight time 1.46 s, apex 2.60 m).",
    toleranceMult: 1.0,
    tooLowCoach:
      "Short of the 18.0 m sweet spot! Recompute √(18.0 × 9.81 / sin 60°).",
    tooHighCoach:
      "Overshot the 18.0 m landing! Remember sin(2α) = sin(60°) = 0.8660, not sin(30°).",
    successCoach:
      "Dialed! Your trig projectile solution stomped the 18.0 m tabletop!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Level-ground range R = v₀²sin(2α)/g is symmetric in vacuum, whereas aerodynamic drag breaks parabola symmetry and shifts the optimal launch angle below 45°.",
    prompt:
      "Solve the exact vacuum takeoff speed v₀ for α = 30°, R = 18.0 m (g = 9.81 m/s²) to AP-C precision, and evaluate how alpine air drag alters the trajectory.",
    formula: "v₀ = √(R·g / sin(2α)),   F_d = −½ρC_dA|v|v",
    steps: [
      {
        stepNumber: 1,
        title: "Aerodynamic Asymmetry Check",
        instruction:
          "Consider how quadratic drag modifies the symmetric vacuum parabola.",
        checkPrompt:
          "When quadratic air drag is active on this 30° park jump, how does the trajectory change relative to vacuum?",
        checkChoices: [
          {
            label: "The descending leg becomes steeper than 30° and range shortens below 18.0 m",
            isCorrect: true,
            explanation:
              "Correct! Horizontal velocity decays monotonically under drag, so impact angle |atan(v_y/v_x)| exceeds 30° and range drops ~4–6%."
          },
          {
            label: "The trajectory stays perfectly symmetric, just scaled smaller",
            isCorrect: false,
            explanation:
              "Drag breaks time-reversal symmetry: ascent is shorter and steeper deceleration on v_x makes descent steeper than ascent."
          },
          {
            label: "Air drag extends range by lifting the skis",
            isCorrect: false,
            explanation:
              "Pure drag opposes velocity and strictly dissipates mechanical energy (W_drag < 0)."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Exact Analytical Inversion",
        instruction:
          "Compute v₀ = √(18.0 × 9.81 / (√3/2)) to 0.01 m/s and set the slider cleanly inside the tight AP-C band."
      },
      {
        stepNumber: 3,
        title: "Send & Compare Vacuum vs. Drag",
        instruction:
          "Hit 🚀 SEND IT! Compare the vacuum trajectory curve against the live 120 Hz aerodynamic drag simulation."
      }
    ],
    workedSolution:
      "1) Exact vacuum inversion: v₀ = √(R·g / sin60°) = √(176.58 / 0.866025) = √203.897 = 14.279 m/s (14.28 m/s).\n2) Flight time T = 2v₀sin(30°)/g = v₀/g = 1.456 s; apex y_max = v₀²sin²(30°)/(2g) = 2.598 m.\n3) With alpine drag (ρ ≈ 1.05–1.225 kg/m³, C_dA ≈ 0.55 m²), non-conservative work reduces range by ~4–6%.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Check √(176.58 / 0.866025) = 14.28 m/s.",
    tooHighCoach:
      "Above tight AP-C tolerance. Verify sin(60°) = √3/2 and re-solve to 0.01 m/s.",
    successCoach:
      "Surgical precision! Exact vacuum takeoff speed locked within AP-C tolerance!"
  }
};

const SNOW_ENERGY_DROP_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Height is stored speed! Dropping down a ramp turns your starting height into zoom at the bottom—just like a roller coaster!",
    prompt:
      "To hit 14 m/s at the bottom of a 30° ski ramp, you need a vertical drop of 10 meters. On a 30° ramp, you slide 2 meters along the snow for every 1 meter you drop. How far up the ramp should you start?",
    formula: "Ramp Distance = 2 × Vertical Drop   (2 × 10 m)",
    steps: [
      {
        stepNumber: 1,
        title: "The Gravity Race!",
        instruction:
          "Before moving the start gate, predict who wins a race on super-slick icy snow!",
        checkPrompt:
          "If a big adult skier and a small kid skier start from the same spot on a frictionless ramp, who reaches the bottom faster?",
        checkChoices: [
          {
            label: "They tie! Gravity speeds everyone up at the exact same rate.",
            isCorrect: true,
            explanation:
              "Whoa, cool science fact! Without friction or wind, heavy and light skiers drop at the exact same speed!"
          },
          {
            label: "The heavier skier goes twice as fast.",
            isCorrect: false,
            explanation:
              "Gravity pulls harder on more mass, but more mass is also harder to speed up—so they cancel out to a tie!"
          },
          {
            label: "The lighter skier goes twice as fast.",
            isCorrect: false,
            explanation:
              "Lighter mass has less gravity pull too, so both skiers arrive at the exact same speed!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Double the Vertical Drop",
        instruction:
          "Multiply the 10-meter vertical drop by 2 (2 × 10 = 20 m) and slide your Ramp Distance right to 20.0 m!"
      },
      {
        stepNumber: 3,
        title: "Drop In & Watch Energy Trade!",
        instruction:
          "Hit 🚀 SEND IT! Watch the Potential Energy bar empty into the Kinetic Energy bar as your skier accelerates to 14.0 m/s!"
      }
    ],
    workedSolution:
      "1) Reaching 14 m/s takes a 10-meter vertical drop.\n2) On a 30° ramp, the slope is twice as long as its height (a 2-to-1 triangle!).\n3) 10 m × 2 = 20.0 m up the ramp (exact with g = 9.81 is 19.98 m)!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Too close to the lip—not enough speed! Multiply 10 m × 2 = 20 m.",
    tooHighCoach:
      "Too high up the mountain—you'll zoom way past 14 m/s! Slide back near 20 m.",
    successCoach:
      "Perfect drop-in! You turned 10 m of height into 14 m/s of pure speed!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Gravitational potential energy (`mgh`) converts 100% into kinetic energy (`½mv²`) on frictionless snow—and mass cancels out completely!",
    prompt:
      "A frictionless 30° snow in-run has a 2-to-1 slope ratio (d = 2·h). Find the vertical drop h = v²/(2g) for v = 14.0 m/s, then double it to get start-gate distance d!",
    formula: "h = v² / (2·g),   d = 2 · h   (since sin 30° = 0.5)",
    steps: [
      {
        stepNumber: 1,
        title: "Where Did Mass Go?",
        instruction:
          "Notice that the prompt never mentions whether the skier weighs 45 kg or 95 kg!",
        checkPrompt:
          "Why didn't the problem give us the skier's mass in kilograms?",
        checkChoices: [
          {
            label: "Mass appears on both sides of m·g·h = ½·m·v², so it cancels out!",
            isCorrect: true,
            explanation:
              "Bingo! Dividing both sides by m leaves g·h = ½·v² — valid for any frictionless skier!"
          },
          {
            label: "Skis make your mass equal to zero on snow.",
            isCorrect: false,
            explanation:
              "Your mass is definitely still there—it just cancels algebraically between PE and KE!"
          },
          {
            label: "Mass only matters when going uphill.",
            isCorrect: false,
            explanation:
              "Mass cancels on frictionless uphill climbs too!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve Height h, Then Double for Ramp d",
        instruction:
          "Calculate h = 14² ÷ (2 × 9.81) = 196 ÷ 19.62 ≈ 9.99 m, then multiply by 2 for the 30° slope and set your slider!"
      },
      {
        stepNumber: 3,
        title: "Drop In & Check Lip Speed",
        instruction:
          "Hit 🚀 SEND IT! Watch your skier accelerate down the 30° ramp and hit 14.0 m/s right at the takeoff lip!"
      }
    ],
    workedSolution:
      "1) Vertical drop: h = v² / (2g) = 14.0² / (2 × 9.81) = 196 / 19.62 = 9.99 m.\n2) Since sin(30°) = 0.5, the ramp distance is twice the vertical drop: d = 9.99 / 0.5 = 19.98 m (≈ 20.0 m).",
    toleranceMult: 1.4,
    tooLowCoach:
      "Not enough drop to hit 14.0 m/s! Did you remember to double h ≈ 10 m for the 30° ramp?",
    tooHighCoach:
      "Too far up the in-run! Check h = 196 / 19.62 ≈ 10 m and d = 2·h ≈ 20.0 m.",
    successCoach:
      "Dialed start gate! Potential energy converted straight into 14.0 m/s at the lip!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Energy conservation on an inclined plane gives m·g·(d·sinθ) = ½mv², yielding identical results to Newton's 2nd law kinematics v² = 2(g·sinθ)d.",
    prompt:
      "Calculate the start-gate slope distance d along a frictionless 30° in-run needed to accelerate from rest to v = 14.0 m/s at the lip (g = 9.81 m/s²).",
    formula: "m·g·(d·sinθ) = ½·m·v²  ⇒  d = v² / (2·g·sinθ)",
    steps: [
      {
        stepNumber: 1,
        title: "Ramp Angle vs. Energy Drop",
        instruction:
          "Compare how vertical drop h and ramp length d respond if we redesign the in-run steeper.",
        checkPrompt:
          "If we steepen the frictionless in-run from 30° to 45° for the same 14.0 m/s target speed, what happens to h and d?",
        checkChoices: [
          {
            label: "Vertical drop h stays 9.99 m, while slope distance d shrinks to 14.1 m",
            isCorrect: true,
            explanation:
              "Exactly! Conservation of energy depends only on Δy = h = v²/(2g), so a steeper ramp reaches that same drop in a shorter distance d = h/sinθ."
          },
          {
            label: "Both vertical drop h and slope distance d stay unchanged",
            isCorrect: false,
            explanation:
              "h stays constant, but d = h / sin(θ) decreases as sin(θ) increases."
          },
          {
            label: "Vertical drop h increases because the slope is steeper",
            isCorrect: false,
            explanation:
              "Work by gravity depends only on vertical displacement Δy, not ramp angle."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Evaluate d = v² / (2g sin 30°)",
        instruction:
          "Compute 14.0² / (2 × 9.81 × 0.5) and dial the start-gate slider to 0.1 m."
      },
      {
        stepNumber: 3,
        title: "Send & Audit Conservation of Energy",
        instruction:
          "Hit 🚀 SEND IT! Confirm normal force does zero work (F_N ⊥ v) while total mechanical energy stays flat!"
      }
    ],
    workedSolution:
      "1) Cancel mass from m·g·d·sin(30°) = ½m·v².\n2) Solve d = v² / (2·g·sin30°) = 196 / (2 × 9.81 × 0.5) = 196 / 9.81 = 19.98 m.\n3) Kinematics check: a = g·sin(30°) = 4.905 m/s², v = √(2·a·d) = √(2 × 4.905 × 19.98) = 14.00 m/s.",
    toleranceMult: 1.0,
    tooLowCoach:
      "Lip speed came up short! Verify d = 14.0² / (2 × 9.81 × sin 30°).",
    tooHighCoach:
      "Too much starting PE! Check 196 / (9.81 × 1.0) = 19.98 m.",
    successCoach:
      "Clean energy drop! 14.0 m/s achieved right at the jump lip!"
  },
  college: {
    tier: "college",
    conceptHook:
      "By the work-energy theorem ΔK = W_g + W_f, adding kinetic snow friction μ_k extends start-gate distance by the factor 1 / (1 − μ_k cotθ).",
    prompt:
      "Solve the exact frictionless start-gate distance d for v = 14.0 m/s on a 30° plane (g = 9.81 m/s²), then analyze the non-conservative work penalty when wax friction μ_k > 0 is enabled.",
    formula: "d = v² / [2·g·(sinθ − μ_k·cosθ)]   (μ_k = 0 limit: v² / (2g sinθ))",
    steps: [
      {
        stepNumber: 1,
        title: "Non-Conservative Work Perturbation",
        instruction:
          "Quantify how much extra in-run distance real ski-wax friction demands.",
        checkPrompt:
          "With waxed snow friction μ_k = 0.05 on this 30° ramp, by roughly what percentage must you lengthen d to still hit 14.0 m/s?",
        checkChoices: [
          {
            label: "About +9.5%, since sin30° − 0.05·cos30° = 0.4567 vs. 0.5000",
            isCorrect: true,
            explanation:
              "Spot on! d/d₀ = 1 / (1 − μ_k cot30°) = 1 / (1 − 0.05√3) = 1.0948 (+9.5%, or 21.87 m)."
          },
          {
            label: "Exactly +5.0%, equal to μ_k",
            isCorrect: false,
            explanation:
              "Friction scales with N = mg cosθ while driving gravity scales with mg sinθ, introducing a cot(30°) = √3 ≈ 1.732 multiplier!"
          },
          {
            label: "+50%, because friction eats half the potential energy",
            isCorrect: false,
            explanation:
              "μ_k = 0.05 is low-friction waxed snow, dissipating under 9% of total gravitational work."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve Exact Frictionless Limit",
        instruction:
          "Compute d = 14.0² / (2 × 9.81 × 0.5000) to 0.1 m and place the slider inside the tight AP-C tolerance band."
      },
      {
        stepNumber: 3,
        title: "Send & Inspect Inclined-Plane FBD",
        instruction:
          "Hit 🚀 SEND IT! Track F_g, F_N, and E_i + W_friction = E_f live down the 30° slope."
      }
    ],
    workedSolution:
      "1) Frictionless analytical solution: d = v² / (2g sin30°) = 196 / 9.81 = 19.9796 m (19.98 m).\n2) With kinetic friction μ_k: a_∥ = g(sinθ − μ_k cosθ), so d(μ_k) = d₀ / (1 − μ_k cotθ).\n3) At μ_k = 0.05 and θ = 30° (cot30° = √3), d = 19.98 / (1 − 0.0866) = 21.87 m (+9.5% longer).",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Check 196 / 9.81 = 19.98 m (20.0 m).",
    tooHighCoach:
      "Above tight AP-C tolerance. Verify d = 14.0² / (2 × 9.81 × sin 30°) = 19.98 m.",
    successCoach:
      "Exact work-energy calibration! Start gate verified to AP-C tolerance!"
  }
};

const SURF_HOLLOW_BARREL_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Long-period ocean swells carry way more energy and stretch out farther—so when they hit a shallow reef, they pitch forward into a hollow tube you can surf inside!",
    prompt:
      "Short choppy waves (6–8 seconds apart) just crumble into mush. Big groundswells (14–17 seconds apart) pitch into hollow barrels! Dial the wave timer (period) to create a clean hollow tube on this reef!",
    formula: "Longer Wait Between Waves (Period T)  ⇒  Hollower, Faster Barrel!",
    steps: [
      {
        stepNumber: 1,
        title: "Wind Chop vs. Groundswell",
        instruction:
          "Oceanographers count the seconds between wave crests—that number is called the Swell Period!",
        checkPrompt:
          "If waves arrive every 15 seconds instead of every 7 seconds, how does the wave break on a shallow reef?",
        checkChoices: [
          {
            label: "It pitches out into a hollow, curling barrel!",
            isCorrect: true,
            explanation:
              "Yeww! Long-period groundswells feel the shallow reef early and throw their lip way out front to make a tube!"
          },
          {
            label: "It shrinks into tiny flat ripples.",
            isCorrect: false,
            explanation:
              "Actually the opposite! Longer periods mean faster, more powerful ocean swells!"
          },
          {
            label: "It travels backward out to sea.",
            isCorrect: false,
            explanation:
              "Swells always march toward the beach—longer periods just make them travel faster and pitch harder!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Dial In Groundswell Period",
        instruction:
          "Slide Swell Period past the choppy 10–12 s range into the sweet groundswell barrel zone around 15.4 s!"
      },
      {
        stepNumber: 3,
        title: "Send It Into the Barrel!",
        instruction:
          "Hit 🚀 SEND IT! Watch the 3D wave lip pitch overhead into a hollow plunging barrel!"
      }
    ],
    workedSolution:
      "1) Choppy wind waves (6–10 s) crumble gently.\n2) Groundswells around 15–16 seconds pack deep-ocean energy that pitches hard over our reef.\n3) The exact magic period for this 2 m reef barrel is 15.4 seconds!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Too choppy—the wave is crumbling instead of tubing! Slide Swell Period higher toward 15.4 s!",
    tooHighCoach:
      "Whoa, super-long tsunami-like period! Dial it back near 15.4 s for the cleanest barrel!",
    successCoach:
      "Pitted! You dialed in a dreamy hollow groundswell barrel!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Swell period T controls how long and fast waves travel in deep water (`L₀ ≈ 1.56·T²`), and surfers use the Iribarren number ξ to predict spilling vs. plunging barrels!",
    prompt:
      "Our shallow reef needs a deep-water wavelength of L₀ ≈ 372 m to pitch into a hollow barrel (ξ = 1.50). Using the oceanography shortcut L₀ ≈ 1.56 · T², solve the swell period T in seconds!",
    formula: "L₀ ≈ 1.56 · T²   ⇒   T ≈ √(372 ÷ 1.56)",
    steps: [
      {
        stepNumber: 1,
        title: "Wavelength & Period Shortcut",
        instruction:
          "Check how dramatically swell period stretches the distance between wave crests.",
        checkPrompt:
          "In deep ocean water, if you double swell period T from 8 s to 16 s, what happens to wavelength L₀?",
        checkChoices: [
          {
            label: "It becomes 4× longer (because L₀ grows with T²!)",
            isCorrect: true,
            explanation:
              "Exactly! At 8 s, L₀ ≈ 100 m; at 16 s, L₀ ≈ 400 m — four times the distance between crests!"
          },
          {
            label: "It becomes 2× longer.",
            isCorrect: false,
            explanation:
              "Wave speed doubles (2×), and period doubles (2×), so wavelength = speed × period quadruples (4×)!"
          },
          {
            label: "It stays the same.",
            isCorrect: false,
            explanation:
              "Ocean gravity waves are dispersive—longer periods always mean much longer wavelengths!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve T = √(372 ÷ 1.56)",
        instruction:
          "Divide 372 ÷ 1.56 ≈ 238.5, then take the square root (hint: 15² = 225, 15.5² ≈ 240). Set your Swell Period slider!"
      },
      {
        stepNumber: 3,
        title: "Send & Watch the Plunging Lip",
        instruction:
          "Hit 🚀 SEND IT! Confirm your breaker badge reads PLUNGING (ξ ≈ 1.50) as your surfer carves into the barrel!"
      }
    ],
    workedSolution:
      "1) Required wavelength for ξ = 1.50 on this reef: L₀ = 2.0 × (1.50 / 0.11)² ≈ 371.9 m.\n2) Deep-water shortcut: T² = L₀ / 1.56 = 371.9 / 1.56 ≈ 238.4 s².\n3) Take the square root: T = √238.4 ≈ 15.4 s!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Period too short for ξ = 1.50! Re-check √(372 / 1.56) ≈ 15.4 s.",
    tooHighCoach:
      "Period too long for ξ = 1.50! Check √238.4 ≈ 15.4 s and dial it back.",
    successCoach:
      "Clean barrel! Your wavelength shortcut hit the plunging ξ = 1.50 sweet spot!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Linear Airy wave dispersion links deep-water wavelength to period via L₀ = gT²/(2π), while the surf-similarity (Iribarren) number ξ = tan(β)/√(H₀/L₀) classifies the breaker shape.",
    prompt:
      "For a reef of slope tan(β) = 0.11 and deep-water swell height H₀ = 2.0 m, invert the Iribarren equation to find the swell period T that hits ξ = 1.50 (plunging barrel).",
    formula: "ξ = tan(β) / √(H₀ / L₀),  L₀ = g·T²/(2π)  ⇒  T = (ξ/tanβ)·√(2πH₀/g)",
    steps: [
      {
        stepNumber: 1,
        title: "Reef Bathymetry Check",
        instruction:
          "See how seabed slope tan(β) shapes the surf-similarity number ξ.",
        checkPrompt:
          "Holding swell height H₀ and period T fixed, what happens to ξ if the swell hits a STEEPER reef (larger tan β)?",
        checkChoices: [
          {
            label: "ξ increases, making the wave pitch harder (more plunging/surging)",
            isCorrect: true,
            explanation:
              "Right! Because ξ = tan(β)/√(H₀/L₀) is directly proportional to tan(β), steeper reefs like Pipeline and Teahupo'o throw heavy hollow lips!"
          },
          {
            label: "ξ decreases, turning the wave into a gentle spilling beach break",
            isCorrect: false,
            explanation:
              "Gentle shallow-slope beaches (small tan β) give low ξ < 0.5 spilling waves, not steep reefs!"
          },
          {
            label: "ξ is independent of seabed slope",
            isCorrect: false,
            explanation:
              "Bathymetry slope tan(β) is right in the numerator of the Iribarren number!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Invert Airy Dispersion & Iribarren",
        instruction:
          "Compute (1.50 / 0.11) × √(2π × 2.0 / 9.81) and set the Swell Period slider to 0.1 s."
      },
      {
        stepNumber: 3,
        title: "Send & Inspect Live Wave Telemetry",
        instruction:
          "Hit 🚀 SEND IT! Check deep wavelength L₀ ≈ 372 m, phase speed c₀ ≈ 24.1 m/s, and plunging Iribarren ξ = 1.50!"
      }
    ],
    workedSolution:
      "1) Rearrange ξ = tan(β)/√(H₀/L₀) for wavelength: L₀ = H₀(ξ/tanβ)² = 2.0 × (1.50/0.11)² = 371.90 m.\n2) Invert L₀ = gT²/(2π): T = √(2πL₀/g) = √(2π × 371.90 / 9.81) = √238.20 = 15.43 s (15.4 s).\n3) Check: ξ = 1.50 sits right in the hollow plunging window (0.5 < ξ < 3.3).",
    toleranceMult: 1.0,
    tooLowCoach:
      "ξ came out below 1.50! Re-check T = (1.50 / 0.11) · √(4π / 9.81).",
    tooHighCoach:
      "ξ came out above 1.50! Verify √(2π·2.0 / 9.81) ≈ 1.132 times 13.64.",
    successCoach:
      "Hollow perfection! Your Airy dispersion + Iribarren solution nailed ξ = 1.50!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Deep-water gravity waves obey the dispersive relation ω² = gk (so group velocity c_g = ½c₀), and shoaling onto slope tanβ triggers plunging instability controlled by ξ₀ = tanβ / √(H₀/L₀).",
    prompt:
      "Solve the exact deep-water swell period T satisfying ξ₀ = 1.50 for H₀ = 2.0 m and tan(β) = 0.11 under Airy linear wave theory (g = 9.81 m/s²).",
    formula: "ω² = g·k·tanh(kh) → L₀ = gT²/(2π),   T = (ξ₀/tanβ)·√(2πH₀/g)",
    steps: [
      {
        stepNumber: 1,
        title: "Dispersive Group Velocity Check",
        instruction:
          "Recall how storm swell energy propagates across an ocean basin in deep water.",
        checkPrompt:
          "A 15.4 s groundswell travels from a storm 3000 km away. At what speed does the wave-energy PACKET arrive?",
        checkChoices: [
          {
            label: "At group velocity c_g = c₀/2 = gT/(4π) ≈ 12.0 m/s (half crest speed!)",
            isCorrect: true,
            explanation:
              "Exactly! Since ω = √(gk), c_g = dω/dk = ½√(g/k) = c₀/2. Individual crests outrun the swell set and vanish at the front!"
          },
          {
            label: "At phase velocity c₀ = gT/(2π) ≈ 24.1 m/s",
            isCorrect: false,
            explanation:
              "c₀ = 24.1 m/s is the individual crest speed; energy propagates at c_g = dω/dk = c₀/2 in deep water."
          },
          {
            label: "At shallow-water speed √(gh) throughout the open ocean",
            isCorrect: false,
            explanation:
              "√(gh) is the non-dispersive shallow-water limit (kh ≪ 1), not deep ocean swell (kh ≫ 1)."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Precision Dispersion Inversion",
        instruction:
          "Evaluate T = (1.50 / 0.11) × √(4π / 9.81) to 0.1 s and set the slider inside the tight AP-C tolerance band."
      },
      {
        stepNumber: 3,
        title: "Send & Audit Shoaling Transition",
        instruction:
          "Hit 🚀 SEND IT! Watch the wave transition from deep-water phase speed c₀ ≈ 24.1 m/s down to shallow breaking speed √(g(h + 0.38H₀))."
      }
    ],
    workedSolution:
      "1) Deep-water dispersion (kh ≫ 1, tanh(kh) → 1): L₀ = gT²/(2π) ⇒ H₀/L₀ = 2πH₀/(gT²).\n2) Substitute into ξ₀ = tanβ / √(H₀/L₀): T = (ξ₀ / tanβ)·√(2πH₀ / g) = (1.50 / 0.11)·√(12.5664 / 9.81) = 13.6364 × 1.1318 = 15.434 s (15.4 s).\n3) Deep phase speed c₀ = gT/(2π) = 24.10 m/s; group velocity c_g = 12.05 m/s; L₀ = 371.9 m.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Check (1.50 / 0.11) × √(4π / 9.81) = 15.43 s.",
    tooHighCoach:
      "Above tight AP-C tolerance. Re-verify deep dispersion inversion T = 15.4 s.",
    successCoach:
      "Hydrodynamic bullseye! Plunging surf-similarity ξ₀ = 1.50 verified!"
  }
};

const SURF_BUOYANCY_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Every 1 Liter of foam inside a surfboard pushes up with about 1 kilogram of floating power—just like pushing a beach ball underwater!",
    prompt:
      "A 70 kg surfer wants their surfboard to hold up HALF their body weight (35 kg of float!). Because salty ocean water pushes up slightly harder than freshwater, how many Liters of foam should we shape?",
    formula: "Half of 70 kg = 35 kg  ⇒  Just under 35 Liters in salty water!",
    steps: [
      {
        stepNumber: 1,
        title: "Salty Ocean Super-Float!",
        instruction:
          "Think about floating in the salty ocean compared to a freshwater swimming pool!",
        checkPrompt:
          "Why is it slightly EASIER to float in the salty ocean than in a freshwater swimming pool?",
        checkChoices: [
          {
            label: "Salt makes ocean water heavier (denser), so it pushes up harder!",
            isCorrect: true,
            explanation:
              "You nailed it! Salty water packs extra weight into every Liter (1.025 kg vs. 1.000 kg), giving your board extra upward bounce!"
          },
          {
            label: "Ocean waves hold you up even when the water is flat.",
            isCorrect: false,
            explanation:
              "Even in glassy flat ocean water, you still float higher because of dissolved salt!"
          },
          {
            label: "Surfboards puff up and get bigger in saltwater.",
            isCorrect: false,
            explanation:
              "The board stays the exact same size—it's the denser saltwater that pushes up harder!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Find Half of 70, Then Adjust for Salt",
        instruction:
          "Half of 70 is 35! Since salty water floats a tiny bit better, slide Board Volume just under 35 — right around 34.2 L!"
      },
      {
        stepNumber: 3,
        title: "Paddle Out & Watch Buoyancy!",
        instruction:
          "Hit 🚀 SEND IT! Watch the cyan buoyancy arrow lift your custom-shaped shortboard as you paddle into the wave!"
      }
    ],
    workedSolution:
      "1) Half of the surfer's 70 kg mass is 35 kg.\n2) Each Liter of seawater pushes up with 1.025 kg of float!\n3) 35 ÷ 1.025 = 34.15 Liters (just under 35 L)!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Board is sinking too deep! Half of 70 is 35, so shape closer to 34.2 Liters!",
    tooHighCoach:
      "That's a big cruiser! Half of 70 is 35, so trim volume back near 34.2 Liters!",
    successCoach:
      "Master shaper! Your shortboard floats 50% of the surfer's weight!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Archimedes' principle says buoyant lift equals the weight of seawater your board pushes aside—1 Liter of seawater weighs 1.025 kg!",
    prompt:
      "A 70 kg surfer needs buoyant support equal to 50% of their weight (35 kg of displaced seawater). Since seawater has density 1.025 kg/L, solve the board volume V in Liters!",
    formula: "Target Displaced Mass = 0.50 × 70 kg = 35 kg,   V = 35 ÷ 1.025",
    steps: [
      {
        stepNumber: 1,
        title: "Volume & Float Ratio",
        instruction:
          "See how board volume directly scales the percentage of your weight it floats.",
        checkPrompt:
          "If you shape a 68.3 L longboard (double the volume) for the same 70 kg surfer, what percent of their body weight can it support?",
        checkChoices: [
          {
            label: "100% — it can float their entire body right on the surface!",
            isCorrect: true,
            explanation:
              "Exactly! Double the displaced volume means double the buoyant force—which is why beginner longboards feel super floaty!"
          },
          {
            label: "Still 50%, because the surfer's weight didn't change.",
            isCorrect: false,
            explanation:
              "Buoyant force grows directly with board volume V, so doubling V doubles the support percent!"
          },
          {
            label: "25%, because bigger boards are harder to push.",
            isCorrect: false,
            explanation:
              "Bigger volume displaces more seawater and lifts MORE weight, not less."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Divide 35 kg by 1.025 kg/L",
        instruction:
          "Calculate 35 ÷ 1.025 and slide the Board Volume dial to your exact answer in Liters."
      },
      {
        stepNumber: 3,
        title: "Send & Compare Force Arrows",
        instruction:
          "Hit 🚀 SEND IT! Watch the upward cyan Buoyancy arrow (F_B) equal exactly half of the downward red Gravity arrow (F_g)!"
      }
    ],
    workedSolution:
      "1) Target displaced seawater mass: 0.50 × 70 kg = 35.0 kg.\n2) Seawater density: 1025 kg/m³ = 1.025 kg/L.\n3) Volume: V = 35.0 / 1.025 = 34.15 L!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Under 50% float! Divide 35.0 kg by 1.025 kg/L and add more foam volume.",
    tooHighCoach:
      "More than 50% float! Remember seawater is 1.025 kg/L, so V = 35 / 1.025 ≈ 34.15 L.",
    successCoach:
      "Dialed board shape! Archimedes' principle hit 50% buoyant support!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Setting Archimedes' buoyant force F_B = ρVg equal to a target fraction of weight f·mg cancels gravity g—meaning the same board floats the same fraction of you on Earth or Mars!",
    prompt:
      "Solve the minimum surfboard volume V (in Liters) needed for displaced seawater (ρ = 1025 kg/m³) to supply F_B = 0.50·F_g for a m = 70 kg surfer.",
    formula: "ρ·V_m³·g = 0.50·m·g  ⇒  V(L) = (0.50·m·1000) / ρ",
    steps: [
      {
        stepNumber: 1,
        title: "Gravity Cancellation Check",
        instruction:
          "Look at both sides of ρ·V·g = 0.50·m·g before plugging in values.",
        checkPrompt:
          "If you surfed a seawater ocean on Mars (g = 3.71 m/s²), how would the board volume needed for 50% weight support change?",
        checkChoices: [
          {
            label: "It wouldn't change at all (still 34.15 L) because g cancels on both sides!",
            isCorrect: true,
            explanation:
              "Spot on! Both your weight and the weight of displaced seawater shrink by the exact same factor, so float percentage is gravity-independent!"
          },
          {
            label: "You'd need a 2.6× smaller board because you weigh less on Mars.",
            isCorrect: false,
            explanation:
              "You weigh less, but the displaced seawater weighs less by the exact same ratio!"
          },
          {
            label: "You'd need a 2.6× larger board because buoyancy is weaker.",
            isCorrect: false,
            explanation:
              "Buoyant force shrinks with g, and your body weight shrinks with g in lockstep!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve in m³ & Convert to Liters",
        instruction:
          "Compute V_m³ = (0.50 × 70) / 1025, multiply by 1000 L/m³, and set the Board Volume slider."
      },
      {
        stepNumber: 3,
        title: "Send & Inspect FBD Balance",
        instruction:
          "Hit 🚀 SEND IT! Verify F_B = 343.4 N upward against F_g = 686.7 N downward (exact 50.0% support)!"
      }
    ],
    workedSolution:
      "1) Buoyancy equilibrium: ρ·V_m³·g = 0.50·m·g ⇒ V_m³ = (0.50 × 70) / 1025 = 0.034146 m³.\n2) Convert cubic meters to Liters: V = 0.034146 × 1000 = 34.15 L.\n3) Check forces: F_B = 1025 × 0.03415 × 9.81 = 343.4 N = 50% of 686.7 N.",
    toleranceMult: 1.0,
    tooLowCoach:
      "Buoyant support is under 50%! Check V = (0.50 × 70 × 1000) / 1025.",
    tooHighCoach:
      "Above the 50% minimum threshold! Verify 35000 / 1025 = 34.15 L.",
    successCoach:
      "Exact Archimedes balance! 343.4 N of buoyant lift verified!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Hydrostatic buoyancy integrates pressure p = ρgz over the wetted hull (∮ −p dA = ρV_sub g k̂), and accounting for board mass m_b gives net payload support (ρV − m_b)g.",
    prompt:
      "Compute the exact displaced-volume threshold V (in Liters) for 50% static buoyant support of a 70 kg surfer in seawater (ρ = 1025 kg/m³), and account for real board-mass overhead.",
    formula: "F_B = ∮(−p n̂)dA = ρ·V·g = f·m·g   ⇒   V(L) = 1000·f·m / ρ",
    steps: [
      {
        stepNumber: 1,
        title: "Board-Mass Overhead Correction",
        instruction:
          "Analyze how a non-zero surfboard mass modifies net payload buoyancy.",
        checkPrompt:
          "If the finished fiberglass board itself has mass m_b = 3.0 kg, how much extra volume ΔV is needed to preserve 35 kg net support for the surfer?",
        checkChoices: [
          {
            label: "+2.93 L (ΔV = m_b / ρ = 3.0 / 1.025), bringing total volume to ~37.1 L",
            isCorrect: true,
            explanation:
              "Exactly! Net payload lift is (ρV − m_b)g = 0.50·m·g ⇒ V = (0.50·m + m_b)/ρ = 37.07 L."
          },
          {
            label: "+3.00 L in seawater, independent of fluid density",
            isCorrect: false,
            explanation:
              "3.00 L applies to freshwater (1000 kg/m³); denser seawater needs 3.0 / 1.025 = 2.93 L."
          },
          {
            label: "Zero extra volume, because the foam is sealed in fiberglass",
            isCorrect: false,
            explanation:
              "Gravity still pulls down on the board's 3.0 kg mass, consuming 29.4 N of its own buoyant lift."
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve Exact Idealized Threshold",
        instruction:
          "Evaluate V = (0.50 × 70 × 1000) / 1025 to 0.05 L precision and set the slider inside the narrow AP-C band."
      },
      {
        stepNumber: 3,
        title: "Send & Audit Hydrostatic + Drag Vectors",
        instruction:
          "Hit 🚀 SEND IT! Inspect live hydrostatic buoyancy, paddle thrust, and quadratic hull drag in SwellLab."
      }
    ],
    workedSolution:
      "1) By Gauss's divergence theorem on hydrostatic pressure: F_B = ∬(−ρgz)n̂ dA = ρV_sub g k̂.\n2) Idealized 50% support: V = 1000 × (0.50 × 70) / 1025 = 34.1463 L (34.15 L).\n3) Freshwater comparison (ρ = 1000 kg/m³) requires 35.00 L (+2.5%), and a 3.0 kg board adds +2.93 L.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Check 35000 / 1025 = 34.15 L.",
    tooHighCoach:
      "Above tight AP-C tolerance. Re-verify V = 1000 · (0.50 · 70) / 1025 = 34.15 L.",
    successCoach:
      "Precision hydrostatics! 34.15 L exact displacement verified!"
  }
};

const BIKE_CANYON_DROP_GUIDED: Readonly<Record<LearningTier, TierCurriculum>> = {
  elementary: {
    tier: "elementary",
    conceptHook:
      "Rolling off a high cliff gives you more hang time in the air—so you just need enough forward speed to sail across the whole canyon before reaching the dirt landing ramp!",
    prompt:
      "You roll flat off an 8-meter desert cliff deck over a 10-meter canyon gap! Dropping 8 meters gives you about 1.28 seconds in the air. How fast must you roll to cover 10 meters in ~1.28 seconds?",
    formula: "Speed = Canyon Gap ÷ Air Time   (10 m ÷ 1.28 s)",
    steps: [
      {
        stepNumber: 1,
        title: "Predict the Canyon Flight!",
        instruction:
          "Before touching the slider, picture what happens when a mountain biker rolls off the Rampage cliff deck!",
        checkPrompt:
          "If you roll off the canyon deck TOO SLOWLY (only 5 m/s), where does your mountain bike go?",
        checkChoices: [
          {
            label: "You come up short and crash before reaching the 10 m landing ramp!",
            isCorrect: true,
            explanation:
              "Exactly! At 5 m/s for 1.28 seconds you only travel about 6.4 meters — way short of the 10-meter canyon gap!"
          },
          {
            label: "You float across slowly and land softly on the ramp.",
            isCorrect: false,
            explanation:
              "Gravity doesn't wait for slow bikes! You still drop 8 meters in 1.28 seconds."
          },
          {
            label: "You fly way past the landing slope.",
            isCorrect: false,
            explanation:
              "Rolling too slowly makes you come up short—going too fast makes you overshoot!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Estimate 10 ÷ 1.28",
        instruction:
          "Quick trick: 10 ÷ 1.25 = 8! Because 1.28 is a tiny bit bigger than 1.25, the speed is just under 8 — slide right around 7.8 m/s!"
      },
      {
        stepNumber: 3,
        title: "Send the Rampage Canyon Drop!",
        instruction:
          "Hit 🚀 SEND IT! Watch your freeride MTB soar across the red-rock canyon and stomp the steep 35° dirt catch-slope!"
      }
    ],
    workedSolution:
      "1) Falling 8 meters takes about 1.28 seconds.\n2) Quick check: 10 ÷ 1.25 = 8 m/s, and since 1.28 is slightly bigger than 1.25, the answer is just under 8!\n3) Exact roll-off speed: 7.83 m/s!",
    toleranceMult: 2.2,
    tooLowCoach:
      "Cased the canyon gap! Remember 10 ÷ 1.25 = 8, so roll faster near 7.8 m/s!",
    tooHighCoach:
      "Whoa, overshot into the canyon floor! Dial speed back near 7.8 m/s (10 ÷ 1.28).",
    successCoach:
      "Rampage legend! You cleared the 10-meter canyon right onto the dirt catch-slope!"
  },
  middle: {
    tier: "middle",
    conceptHook:
      "Horizontal launch speed never changes fall time—so air time comes purely from the 8.0 m cliff height, and gap clearance is simply `v₀ × t`!",
    prompt:
      "You roll horizontally (0°) off an 8.0 m Red Bull Rampage cliff deck over a 10.0 m canyon gap (g = 9.81 m/s²). Fall time is t = √(2×8.0/9.81) ≈ 1.277 s. Solve v₀ = Δz / t!",
    formula: "t = √(2·Δy / g) ≈ 1.277 s,   v₀ = Δz / t",
    steps: [
      {
        stepNumber: 1,
        title: "Why Steep Catch-Slopes Save Your Suspension",
        instruction:
          "Think about how Rampage trail builders shape the landing ramp across the canyon.",
        checkPrompt:
          "Why do trail builders shape the landing into a steep 35° downhill dirt slope instead of flat ground?",
        checkChoices: [
          {
            label: "Matching the bike's downward flight angle softens the suspension impact!",
            isCorrect: true,
            explanation:
              "Spot on! Landing on a slope that matches your downward dive lets your tires roll forward smoothly instead of slamming straight into flat dirt!"
          },
          {
            label: "A steeper landing makes the canyon gap shorter.",
            isCorrect: false,
            explanation:
              "The canyon gap to the lip is still 10.0 m—the slope is all about absorbing impact smoothly!"
          },
          {
            label: "Flat ground makes gravity pull harder.",
            isCorrect: false,
            explanation:
              "Gravity is always 9.81 m/s²—the slope just redirects your momentum along the trail!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Calculate v₀ = 10.0 ÷ 1.277",
        instruction:
          "Divide the 10.0 m canyon gap by the 1.277 s fall time, then slide Roll-Off Speed to your answer."
      },
      {
        stepNumber: 3,
        title: "Send & Watch Velocity Vectors",
        instruction:
          "Hit 🚀 SEND IT! Watch your mountain bike fly across the canyon and check your downward vs. forward speed at touchdown!"
      }
    ],
    workedSolution:
      "1) Find air time from the 8.0 m drop: t = √(2 × 8.0 / 9.81) = √(1.631) = 1.277 s.\n2) Divide gap distance by air time: v₀ = 10.0 m / 1.277 s = 7.83 m/s.\n3) Check: 7.83 m/s × 1.277 s = 10.0 m right onto the catch-slope lip!",
    toleranceMult: 1.4,
    tooLowCoach:
      "Came up short of the canyon lip! Divide 10.0 m by 1.277 s and boost your roll-off speed.",
    tooHighCoach:
      "Overshot past the catch-slope sweet spot! Re-check 10.0 ÷ 1.277 ≈ 7.83 m/s.",
    successCoach:
      "Clean canyon clearance! Your v = d / t calculation stomped the 35° transition!"
  },
  high: {
    tier: "high",
    conceptHook:
      "Rolling horizontally off a cliff (θ₀ = 0°) decouples vertical free-fall Δy = ½gt² from constant horizontal velocity v₀, giving v₀ = Δz√(g / 2Δy) and impact speed √(v₀² + 2gΔy).",
    prompt:
      "Solve the exact minimum horizontal roll-off speed v₀ (0° lip) to clear a Δz = 10.0 m canyon gap from a Δy = 8.0 m Rampage cliff deck (g = 9.81 m/s², neglecting drag).",
    formula: "t = √(2Δy / g),   v₀ = Δz / t = Δz·√(g / 2Δy)",
    steps: [
      {
        stepNumber: 1,
        title: "Vertical Impact Velocity Check",
        instruction:
          "Compute how fast gravity accelerates you downward during the 8.0 m cliff drop.",
        checkPrompt:
          "At touchdown after falling 8.0 m from a 7.83 m/s horizontal roll-off, what is your downward vertical speed v_y?",
        checkChoices: [
          {
            label: "12.53 m/s downward (from v_y = √(2gΔy)), faster than your forward speed!",
            isCorrect: true,
            explanation:
              "Exactly! v_y = g·t = √(2 × 9.81 × 8.0) = 12.53 m/s, giving a 58° downward impact trajectory and 14.77 m/s total speed!"
          },
          {
            label: "7.83 m/s downward, matching the horizontal launch speed",
            isCorrect: false,
            explanation:
              "Vertical speed grows purely with gravity (√(2gΔy) = 12.53 m/s) regardless of v₀."
          },
          {
            label: "Zero, because you rolled off horizontally at 0°",
            isCorrect: false,
            explanation:
              "v_y starts at 0 at the lip, but 1.28 s of free-fall accelerates it to 12.53 m/s downward!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Solve v₀ = Δz·√(g / 2Δy)",
        instruction:
          "Compute t = √(16.0 / 9.81) = 1.277 s and v₀ = 10.0 / 1.277, then dial your Roll-Off Speed slider."
      },
      {
        stepNumber: 3,
        title: "Send & Verify Impact Speed",
        instruction:
          "Hit 🚀 SEND IT! Watch your bike clear 10.0 m and verify the live energy transfer (ΔPE = 6.91 kJ) and 14.77 m/s touchdown speed!"
      }
    ],
    workedSolution:
      "1) Free-fall time: t = √(2 × 8.0 / 9.81) = √1.6310 = 1.2771 s.\n2) Horizontal clearance speed: v₀ = Δz / t = 10.0 / 1.2771 = 7.83 m/s.\n3) Impact kinematics: v_y = −g·t = −12.53 m/s, total impact speed v = √(7.83² + 12.53²) = 14.77 m/s at 58° below horizontal (only 23° into the 35° catch-slope!).",
    toleranceMult: 1.0,
    tooLowCoach:
      "Short of the 10.0 m canyon lip! Recompute t = √(16.0 / 9.81) and v₀ = 10.0 / t.",
    tooHighCoach:
      "Overshot the exact minimum speed! Verify 10.0 × √(9.81 / 16.0) = 7.83 m/s.",
    successCoach:
      "Stomped! Exact horizontal projectile solution cleared the Rampage canyon!"
  },
  college: {
    tier: "college",
    conceptHook:
      "Exact horizontal clearance solves v₀ = Δz√(g/2Δy), while the 35° catch-slope cuts normal suspension impulse J_⊥ = m·v·sin(φ − θ_slope) by over 50% compared to a flat landing.",
    prompt:
      "Compute the exact vacuum roll-off speed v₀ for the 8.0 m drop / 10.0 m canyon gap (g = 9.81 m/s²), and analyze normal suspension impact into the 35° catch-slope and desert air drag.",
    formula: "v₀ = Δz·√(g / 2Δy),   v_⊥ = v_imp·sin(atan2(√(2gΔy), v₀) − 35°)",
    steps: [
      {
        stepNumber: 1,
        title: "Normal Suspension Impact Decomposition",
        instruction:
          "Project the touchdown velocity vector onto the normal of the 35° catch-slope.",
        checkPrompt:
          "Your 88 kg bike+rider touches down on the 35° catch-slope at 14.77 m/s directed 58° below horizontal. What normal velocity v_⊥ must the suspension absorb?",
        checkChoices: [
          {
            label: "14.77 × sin(58° − 35°) ≈ 5.77 m/s — cutting normal impact energy by ~79% vs. flat!",
            isCorrect: true,
            explanation:
              "Exactly! The relative angle is only 23°, shrinking normal impact energy ½mv_⊥² from 6.91 kJ (flat) down to 1.47 kJ!"
          },
          {
            label: "14.77 × cos(35°) ≈ 12.10 m/s",
            isCorrect: false,
            explanation:
              "You must take the sine of the angle BETWEEN the velocity vector (58°) and the slope tangent (35°), i.e., sin(23°)."
          },
          {
            label: "Full 14.77 m/s, because total speed doesn't depend on landing slope",
            isCorrect: false,
            explanation:
              "The tangent component (14.77·cos23° = 13.6 m/s) rolls cleanly down the trail—only the normal component compresses the suspension!"
          }
        ]
      },
      {
        stepNumber: 2,
        title: "Precision Analytical Evaluation",
        instruction:
          "Compute v₀ = 10.0 × √(9.81 / 16.0) to 0.01 m/s and set the slider squarely inside the tight AP-C tolerance band."
      },
      {
        stepNumber: 3,
        title: "Send & Audit 120 Hz Canyon Dynamics",
        instruction:
          "Hit 🚀 SEND IT! Inspect full 3D force vectors, energy budget (ΔPE = 6.91 kJ), and aerodynamic drag loss across the canyon."
      }
    ],
    workedSolution:
      "1) Exact vacuum solution: t = √(16.0 / 9.81) = 1.27710 s ⇒ v₀ = 10.0 / 1.27710 = 7.830 m/s (7.83 m/s).\n2) Touchdown velocity: v_x = 7.83 m/s, v_y = −12.53 m/s ⇒ |v| = 14.77 m/s at φ = 58.0° below horizontal.\n3) Catch-slope normal impact: v_⊥ = 14.77·sin(58.0° − 35.0°) = 5.77 m/s (cutting normal energy from 6.91 kJ to 1.47 kJ!). In desert air (C_dA ≈ 0.55 m², m = 88 kg), drag steals ~0.19 m of range, so real riders add ~+0.15 m/s margin.",
    toleranceMult: 0.65,
    tooLowCoach:
      "Below tight AP-C tolerance. Verify 10.0 × √(9.81 / 16.0) = 7.83 m/s.",
    tooHighCoach:
      "Above tight AP-C tolerance. Re-check v₀ = 10.0 / 1.2771 = 7.83 m/s.",
    successCoach:
      "Precision canyon drop! Analytical vacuum speed verified within AP-C tolerance!"
  }
};

// ---------------------------------------------------------------------------
// Roadschool Atlas `mathLibs` Rotating Story Pools & Symbolic Formatters
// ---------------------------------------------------------------------------

function pickStoryBySeed(seed: number, templates: readonly string[]): string {
  const n = templates.length;
  const idx = ((Math.floor(seed) % n) + n) % n;
  return templates[idx];
}

function isSwappedUnknownSeed(seed: number): boolean {
  return ((Math.floor(seed) % 3) + 3) % 3 === 2;
}

function formatLinearSide(coeff: number, constant: number, sym: string): string {
  if (coeff === 0) {
    return constant < 0 ? `−${Math.abs(constant)}` : String(constant);
  }
  const coeffPart =
    coeff === 1 ? sym : sym === "?" ? `${coeff}·?` : `${coeff}${sym}`;
  if (constant === 0) return coeffPart;
  return constant > 0
    ? `${coeffPart} + ${constant}`
    : `${coeffPart} − ${Math.abs(constant)}`;
}

function buildSkate10StairStory(
  seed: number,
  stairCount: number,
  dropStr: string,
  gapStr: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake is filming a golden-hour skate line at Venice Beach Plaza over a ${stairCount}-stair set (${dropStr} m tall, ${gapStr} m long) — dial the exact roll-off speed to clear the bottom step!`,
    `Marshy spotted a fresh ${stairCount}-stair concrete drop (${dropStr} m down, ${gapStr} m across) in Downtown Moab and bet a smoothie you can solve the roll-off speed before sending it!`,
    `Zoe set up slow-mo cameras at Embarcadero to capture a clean roll-off over ${stairCount} stairs (${dropStr} m drop, ${gapStr} m gap) — lock in the velocity before the deck leaves the ledge!`,
    `Kai is warming up at Hollywood High's ${stairCount}-stair set (${dropStr} m drop, ${gapStr} m span) and needs your kinematics calculation to stomp the flat landing!`,
    `Milo rolled up to Barcelona MACBA's marble ${stairCount}-stair gap (${dropStr} m vertical, ${gapStr} m horizontal) — solve the exact horizontal launch speed so the wheels never clip!`
  ]);
}

function buildSkatePlanetOllieStory(
  seed: number,
  massKg: number,
  hStr: string,
  moonHStr: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake packed a ${massKg} kg space-suit skateboard to pop a ${hStr} m Earth handrail — solve the upward impulse before blasting off to Moon Crater Park (${moonHStr} m apex)!`,
    `Marshy bet Mission Control that a ${massKg} kg skater's exact ${hStr} m Earth ollie impulse will launch ${moonHStr} m high on the Moon — calculate the pop impulse to prove it!`,
    `Zoe rigged force plates under a ${hStr} m rail at Pasadena Jet Lab for a ${massKg} kg skater — compute the exact tail-pop impulse J = m·v_y before toggling Moon gravity!`,
    `Kai is testing lunar skatepark blueprints: find the vertical impulse for a ${massKg} kg skater clearing ${hStr} m on Earth, then watch that exact push soar ${moonHStr} m on the Moon!`,
    `Milo challenged the Roadschool crew to dial the exact pop impulse for a ${massKg} kg skater over a ${hStr} m rail — nail it on Earth, then launch to ${moonHStr} m under Lunar gravity!`
  ]);
}

function buildSnowParkSweetSpotStory(
  seed: number,
  angleDeg: number,
  rangeStr: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake is dropping into Whistler Blackcomb's ${angleDeg}° park kicker aimed at a ${rangeStr} m tabletop sweet spot — solve the exact lip speed so you never knuckle!`,
    `Marshy waxed the skis at Breckenridge Freeway for a ${angleDeg}° jump across a ${rangeStr} m tabletop — calculate the takeoff speed to land right in the soft transition!`,
    `Zoe is coaching the alpine freestyle crew at Zermatt Glacier Park on a ${angleDeg}° kicker (${rangeStr} m landing) — lock in the projectile speed before dropping in!`,
    `Kai is eyeing the golden-hour ${angleDeg}° booter at Aspen Buttermilk spanning ${rangeStr} m — compute the sweet-spot lip velocity for a butter-smooth stomp!`,
    `Milo sketched the parabola for Telluride Superpark's ${angleDeg}° tabletop (${rangeStr} m target) — solve the takeoff speed before the patrol drops the rope!`
  ]);
}

function buildSnowEnergyDropStory(
  seed: number,
  slopeDeg: number,
  vStr: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake needs exactly ${vStr} m/s at the Whistler jump lip on a glassy ${slopeDeg}° in-run — place the start gate at the exact ramp distance using energy conservation!`,
    `Marshy is setting the race start gate on Breckenridge Peak 8's ${slopeDeg}° chute to hit ${vStr} m/s at the bottom — calculate how far uphill to clip in!`,
    `Zoe measured a frictionless ${slopeDeg}° glacier ramp at Chamonix and needs ${vStr} m/s right at the takeoff lip — solve the exact slope distance d!`,
    `Kai is tuning Mammoth Unbound's ${slopeDeg}° drop-in ramp so riders arrive at ${vStr} m/s without a single pole push — compute the exact start-gate height and ramp distance!`,
    `Milo is mapping Jackson Hole's ${slopeDeg}° snow in-run for a ${vStr} m/s lip target — trade gravitational height for pure kinetic speed!`
  ]);
}

function buildSurfHollowBarrelStory(
  seed: number,
  heightStr: string,
  slopeStr: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake is checking the dawn buoy at Mavericks as a ${heightStr} m swell approaches a ${slopeStr} reef — solve the swell period T that pitches into a hollow barrel!`,
    `Marshy paddled out at Pipeline Reef (slope ${slopeStr}) watching ${heightStr} m sets march in — dial the exact groundswell period to lock in a plunging ξ = 1.50 tube!`,
    `Zoe is forecasting a ${heightStr} m South Pacific swell hitting Teahupo'o's ${slopeStr} coral shelf — calculate the period T that throws a clean hollow lip!`,
    `Kai charted a ${heightStr} m swell rolling over Cloudbreak Fiji (seabed slope ${slopeStr}) — invert Airy dispersion to find the magic barrel period!`,
    `Milo tuned the wave-tank reef to slope ${slopeStr} with ${heightStr} m deep-water swell — solve the swell period T for an all-time hollow plunging barrel!`
  ]);
}

function buildSurfBuoyancyCatchStory(
  seed: number,
  massKg: number,
  supportPct: number
): string {
  return pickStoryBySeed(seed, [
    `Snowflake is custom-shaping a shortboard in the Mavericks Shaping Bay for a ${massKg} kg surfer who wants ${supportPct}% buoyant float — solve the exact board volume in Liters!`,
    `Marshy fired up the foam planer at North Shore Boardworks for a ${massKg} kg charger needing ${supportPct}% weight support in salty ocean water — dial the exact Liters!`,
    `Zoe is designing a travel quiver at Venice Beach Glassing Room for a ${massKg} kg surfer aiming for ${supportPct}% buoyant lift — use Archimedes' principle to nail the volume!`,
    `Kai measured seawater density at Encinitas Surf Lab (1025 kg/m³) for a ${massKg} kg surfer requesting ${supportPct}% buoyant float — calculate the minimum foam Liters!`,
    `Milo is helping Byron Bay Shapers carve a crisp shortboard for a ${massKg} kg rider targeting ${supportPct}% seawater buoyancy — solve the board volume before glassing!`
  ]);
}

function buildBikeCanyonDropStory(
  seed: number,
  dropStr: string,
  gapStr: string,
  catchSlopeDeg: number
): string {
  return pickStoryBySeed(seed, [
    `Snowflake rolled up to the Virgin Red Rocks Rampage deck (${dropStr} m high) staring across a ${gapStr} m canyon onto a ${catchSlopeDeg}° catch-slope — solve the exact roll-off speed!`,
    `Marshy is scouting Moab's legendary red-rock drop (${dropStr} m cliff, ${gapStr} m gap, ${catchSlopeDeg}° landing) — calculate the launch speed before releasing the brakes!`,
    `Zoe tuned the suspension at Whistler Crankworx for a ${dropStr} m timber drop over a ${gapStr} m canyon onto a ${catchSlopeDeg}° dirt transition — nail the clearance speed!`,
    `Kai is filming a desert freeride line at Sedona Mesa (${dropStr} m vertical drop, ${gapStr} m horizontal gap) — compute v₀ so both tires kiss the ${catchSlopeDeg}° catch-slope!`,
    `Milo mapped Hurricane Cliffs' ${dropStr} m sandstone cliff deck spanning ${gapStr} m to a ${catchSlopeDeg}° landing — solve the horizontal speed to stomp the canyon!`
  ]);
}

function buildBikeFractionBridgeStory(
  seed: number,
  modeCode: number,
  denom: number,
  existingNum: number,
  bridgeLengthM: number,
  aNum: number,
  aDen: number,
  bNum: number,
  bDen: number
): string {
  const lenStr = bridgeLengthM.toFixed(1);
  if (modeCode === 0) {
    return pickStoryBySeed(seed, [
      `Snowflake's trail crew already bolted ${existingNum}/${denom} of the ${lenStr} m Moab Red-Rock Bridge — snap in the missing 1/${denom} planks so the mountain bikes can cross!`,
      `Marshy reached the Virgin Canyon Timber Crossing (${lenStr} m span) where ${existingNum}/${denom} of the deck is built — solve how many 1/${denom} planks complete the whole bridge!`,
      `Zoe is rebuilding Sedona Sandstone Gorge's ${lenStr} m bike bridge with ${existingNum}/${denom} already laid — how many more 1/${denom} cedar planks finish 1 full span?`,
      `Kai hauled fresh cedar planks up Whistler Creek (${lenStr} m gorge): ${existingNum}/${denom} of the crossing is done — calculate the missing 1/${denom} planks!`,
      `Milo inspected Fruita Rim Bridge (${lenStr} m wide) and counted ${existingNum}/${denom} planks locked in — snap the exact missing 1/${denom} planks to open the trail!`
    ]);
  }
  if (modeCode === 1) {
    return pickStoryBySeed(seed, [
      `Snowflake's glowing laser guide beam marks ${aNum}/${aDen} of the ${lenStr} m Moab canyon bridge — find how many 1/${denom} planks match that exact equivalent fraction!`,
      `Marshy's blueprint at Virgin Red Rocks specifies a ${aNum}/${aDen} timber truss ratio across a ${denom}-slot bridge — calculate the exact count of 1/${denom} planks!`,
      `Zoe aligned a ${aNum}/${aDen} structural guide beam across Sedona Gorge's ${denom}-plank frame — solve the equivalent numerator over ${denom}!`,
      `Kai is matching Whistler Trail Crew's ${aNum}/${aDen} ramp slope ratio using precision 1/${denom} bridge planks — how many planks lock into the guide?`,
      `Milo checked the Moab canyon engineering specs: ${aNum}/${aDen} must equal ?/${denom} across the ${lenStr} m span — bolt in the exact number of planks!`
    ]);
  }
  if (modeCode === 2) {
    return pickStoryBySeed(seed, [
      `Snowflake laid a ${aNum}/${aDen} steel beam and Marshy bolted a ${bNum}/${bDen} cedar beam across Moab Canyon (${lenStr} m) — how many 1/${denom} planks finish the remaining gap to 1 whole?`,
      `Zoe joined a ${aNum}/${aDen} deck section with a ${bNum}/${bDen} section over Virgin Red Rocks — convert to ${denom}ths and snap in the remaining 1/${denom} planks!`,
      `Kai spanned ${aNum}/${aDen} + ${bNum}/${bDen} of Sedona Gorge's ${lenStr} m bike bridge — solve how many 1/${denom} planks complete the full crossing!`,
      `Milo combined a ${aNum}/${aDen} approach beam and a ${bNum}/${bDen} mid-beam at Whistler Canyon — find the missing 1/${denom} planks to reach 1 whole bridge!`,
      `Roadschool Trail Crew placed ${aNum}/${aDen} and ${bNum}/${bDen} beams over Fruita Rim (${lenStr} m) — solve the exact count of 1/${denom} planks to finish the deck!`
    ]);
  }
  return pickStoryBySeed(seed, [
    `Snowflake engaged a compound MTB drivetrain reduction of (${aNum}/${aDen}) × (${bNum}/${bDen}) to hoist the ${lenStr} m Moab Canyon Bridge — express the exact torque fraction over ${denom}!`,
    `Marshy tuned a two-stage pulley rig multiplying (${aNum}/${aDen}) × (${bNum}/${bDen}) at Virgin Red Rocks — how many 1/${denom} plank units does the compound fraction equal?`,
    `Zoe calculated a compound gear-ratio load of (${aNum}/${aDen}) × (${bNum}/${bDen}) across Sedona Gorge's ${denom}-slot bridge — solve the exact numerator over ${denom}!`,
    `Kai coupled a ${aNum}/${aDen} chainring step with a ${bNum}/${bDen} cassette step on Whistler's timber truss — snap the exact number of 1/${denom} planks matching their product!`,
    `Milo verified the dual-stage suspension leverage (${aNum}/${aDen}) × (${bNum}/${bDen}) for Fruita Canyon Bridge — convert the product cleanly to ?/${denom}!`
  ]);
}

function buildSnowAlgebraGondolaStory(
  seed: number,
  algebraEq: string
): string {
  return pickStoryBySeed(seed, [
    `Snowflake is loading mystery alpine rescue crates (x kg each) onto the Whistler Gondola Balance Scale so ${algebraEq} — solve x to level the beam!`,
    `Marshy needs to balance Breckenridge's Summit Supply Gondola before the storm rolls in: the live cable scale reads ${algebraEq} — find each mystery crate's weight x!`,
    `Zoe is calibrating Zermatt's Alpine Tram counterweights where the left and right pans balance at ${algebraEq} — solve the mystery crate weight x in kg!`,
    `Kai checked the Telluride Ski Patrol gondola beam reading ${algebraEq} — unlock the exact integer mass x (kg) of each mystery gear crate so the lift clears safety!`,
    `Milo loaded Aspen Ajax Gondola's twin pans so ${algebraEq} — isolate x to find the exact weight of one mystery snow-patrol crate!`
  ]);
}

// ---------------------------------------------------------------------------
// Shared 4-Tier Guided Curricula Builders for the 2 Math Adventure Labs
// ---------------------------------------------------------------------------

interface FractionBridgeGuidedInput {
  denominator: number;
  existingNum: number;
  targetNum: number;
  exactAnswer: number;
  bridgeLengthM: number;
  helperFracANum: number;
  helperFracADen: number;
  helperFracBNum: number;
  helperFracBDen: number;
  modeCode: number;
  equationTemplate: string;
}

function buildFractionBridgeGuided(
  cfg: FractionBridgeGuidedInput
): Readonly<Record<LearningTier, TierCurriculum>> {
  const {
    denominator,
    existingNum,
    targetNum,
    exactAnswer,
    bridgeLengthM,
    helperFracANum,
    helperFracADen,
    helperFracBNum,
    helperFracBDen,
    modeCode,
    equationTemplate
  } = cfg;
  const lenStr = bridgeLengthM.toFixed(1);
  const scaleFactor =
    helperFracADen > 0 ? roundTo(denominator / helperFracADen, 2) : 1;
  const partAInDenom =
    helperFracADen > 0 ? Math.round((helperFracANum * denominator) / helperFracADen) : 0;
  const partBInDenom =
    helperFracBDen > 0 ? Math.round((helperFracBNum * denominator) / helperFracBDen) : 0;
  const prodNum = helperFracANum * helperFracBNum;
  const prodDen = helperFracADen * helperFracBDen;
  const scaleCollege = prodDen > 0 ? roundTo(denominator / prodDen, 2) : 1;

  const modeSummary =
    modeCode === 0
      ? `${existingNum}/${denominator} of the ${lenStr} m canyon bridge is already built — solve ${equationTemplate} to complete 1 whole!`
      : modeCode === 1
        ? `Match the glowing ${helperFracANum}/${helperFracADen} guide beam across the ${lenStr} m canyon using 1/${denominator} planks: solve ${equationTemplate}!`
        : modeCode === 2
          ? `Two helper beams (${helperFracANum}/${helperFracADen} and ${helperFracBNum}/${helperFracBDen}) already span part of the ${lenStr} m canyon — solve ${equationTemplate}!`
          : `Multiply the compound gear-reduction fractions (${helperFracANum}/${helperFracADen}) × (${helperFracBNum}/${helperFracBDen}) and express over ${denominator}: solve ${equationTemplate}!`;

  const workedElementary =
    modeCode === 0
      ? `1) A full bridge cut into ${denominator} equal planks is ${denominator}/${denominator} = 1 whole.\n2) ${existingNum}/${denominator} planks are already bolted down.\n3) Subtract the numerators: ${denominator} − ${existingNum} = ${exactAnswer}, so you need ${exactAnswer}/${denominator} planks!`
      : `1) Count how many 1/${denominator} planks fill the target zone (${targetNum}/${denominator}) minus the ${existingNum}/${denominator} already built.\n2) ${targetNum} − ${existingNum} = ${exactAnswer} planks.\n3) Exact answer: ${exactAnswer}/${denominator}!`;

  const workedMiddle =
    modeCode === 1
      ? `1) Compare denominators: ${helperFracADen} × ${scaleFactor} = ${denominator}.\n2) Multiply the numerator by the same factor ${scaleFactor}: ${helperFracANum} × ${scaleFactor} = ${exactAnswer}.\n3) Check: ${helperFracANum}/${helperFracADen} = ${exactAnswer}/${denominator}!`
      : modeCode === 2
        ? `1) Convert both helper beams to denominator ${denominator}: ${helperFracANum}/${helperFracADen} = ${partAInDenom}/${denominator} and ${helperFracBNum}/${helperFracBDen} = ${partBInDenom}/${denominator}.\n2) Add existing planks: ${partAInDenom}/${denominator} + ${partBInDenom}/${denominator} = ${existingNum}/${denominator}.\n3) Subtract from 1 whole (${denominator}/${denominator}): ${denominator} − ${existingNum} = ${exactAnswer}, giving ${exactAnswer}/${denominator}!`
        : workedElementary;

  const workedHigh =
    modeCode === 1
      ? `1) Cross-multiply the proportion ${helperFracANum}/${helperFracADen} = ?/${denominator}: ${helperFracADen}·? = ${helperFracANum} × ${denominator} = ${helperFracANum * denominator}.\n2) Divide by ${helperFracADen}: ? = ${helperFracANum * denominator} ÷ ${helperFracADen} = ${exactAnswer}.\n3) Ratio check: ${exactAnswer}/${denominator} simplifies exactly to ${helperFracANum}/${helperFracADen}!`
      : workedMiddle;

  const workedCollege =
    modeCode === 3
      ? `1) Multiply numerators and denominators: (${helperFracANum} × ${helperFracBNum}) / (${helperFracADen} × ${helperFracBDen}) = ${prodNum}/${prodDen}.\n2) Rescale to denominator ${denominator}: (${prodNum}/${prodDen}) × ${denominator} = ${exactAnswer} (scale factor ${scaleCollege}).\n3) Exact compound ratio: ${exactAnswer}/${denominator}!`
      : workedHigh;

  return {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Every bridge plank is an equal-sized fraction piece (1/" +
        denominator +
        ") — line up enough equal planks side-by-side and you span 1 whole canyon!",
      prompt: modeSummary,
      formula: equationTemplate,
      steps: [
        {
          stepNumber: 1,
          title: "What Makes 1 Whole Bridge?",
          instruction: `Look at how the ${lenStr} m canyon bridge is sliced into ${denominator} equal plank slots.`,
          checkPrompt: `If a canyon bridge is divided into ${denominator} equal plank slots, which fraction equals 1 FULL bridge?`,
          checkChoices: [
            {
              label: `${denominator}/${denominator} (all ${denominator} equal planks!)`,
              isCorrect: true,
              explanation: `Spot on! When the top number (numerator) matches the bottom number (denominator), ${denominator}/${denominator} equals 1 complete bridge!`
            },
            {
              label: `1/${denominator} (just a single plank)`,
              isCorrect: false,
              explanation: `1/${denominator} is only ONE plank — your mountain bike would tumble straight into the canyon!`
            },
            {
              label: `${denominator}/1 (${denominator} whole bridges stacked!)`,
              isCorrect: false,
              explanation: `With 1 on the bottom, ${denominator}/1 means ${denominator} full bridges, not 1 bridge sliced into ${denominator} planks!`
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Count the Missing Planks",
          instruction: `Solve ${equationTemplate} to find the exact whole number of 1/${denominator} planks, then dial the Missing Planks slider to ${exactAnswer}!`
        },
        {
          stepNumber: 3,
          title: "Drop the Planks & Ride Across!",
          instruction:
            "Hit 🚀 SEND IT! Watch your timber planks snap into place across the canyon so the mountain biker can roll cleanly across!"
        }
      ],
      workedSolution: workedElementary,
      toleranceMult: 2.2,
      tooLowCoach: `Too few planks — there's still a gap in the canyon bridge! Re-check ${equationTemplate}.`,
      tooHighCoach: `Too many planks — they're piling past the target mark! Re-check ${equationTemplate}.`,
      successCoach: `Bridge locked in! ${exactAnswer}/${denominator} completed the canyon crossing cleanly!`
    },
    middle: {
      tier: "middle",
      conceptHook:
        modeCode === 1
          ? "Equivalent fractions represent the exact same length along the canyon—multiplying numerator and denominator by the same scale factor keeps the ratio unchanged!"
          : "Before adding or subtracting fractions with different denominators, rewrite each beam over the common denominator so every plank is the exact same size!",
      prompt: modeSummary,
      formula: equationTemplate,
      steps: [
        {
          stepNumber: 1,
          title:
            modeCode === 1
              ? "Equivalent Fraction Scale Check"
              : "Common Denominator Check",
          instruction:
            modeCode === 1
              ? `Check how scaling ${helperFracANum}/${helperFracADen} to denominator ${denominator} preserves bridge length.`
              : `Check why we convert beams to denominator ${denominator} before adding planks.`,
          checkPrompt:
            modeCode === 1
              ? `To rewrite ${helperFracANum}/${helperFracADen} with denominator ${denominator} without changing its value, what must you multiply the numerator by?`
              : `Why can't you just add the numerators directly when two beams have different denominators?`,
          checkChoices:
            modeCode === 1
              ? [
                  {
                    label: `Multiply top and bottom by the same factor (${scaleFactor}), keeping the value equal!`,
                    isCorrect: true,
                    explanation: `Exactly! Multiplying by ${scaleFactor}/${scaleFactor} = 1 preserves the exact fraction length: ${helperFracANum}×${scaleFactor} = ${exactAnswer} over ${denominator}!`
                  },
                  {
                    label: `Add ${denominator - helperFracADen} to both the numerator and denominator`,
                    isCorrect: false,
                    explanation:
                      "Adding the same number to top and bottom changes the fraction's ratio — always MULTIPLY top and bottom by the same factor!"
                  },
                  {
                    label: `Keep the numerator as ${helperFracANum} and only change the bottom to ${denominator}`,
                    isCorrect: false,
                    explanation: `Changing only the denominator shrinks the plank size without adding more planks, giving a smaller fraction!`
                  }
                ]
              : [
                  {
                    label:
                      "Because different denominators mean different plank sizes — you must match denominators first!",
                    isCorrect: true,
                    explanation: `Yes! Converting every section into 1/${denominator} planks makes every piece the exact same size so numerators add cleanly!`
                  },
                  {
                    label: "You should always add denominators together instead.",
                    isCorrect: false,
                    explanation:
                      "Never add denominators! Find a common denominator so all planks share one unit size."
                  },
                  {
                    label: "You can ignore denominators whenever the total is 1.",
                    isCorrect: false,
                    explanation:
                      "The denominator tells you how many planks make 1 whole — it's essential!"
                  }
                ]
        },
        {
          stepNumber: 2,
          title: "Solve for the Missing Numerator (?)",
          instruction: `Evaluate ${equationTemplate} cleanly to get the exact integer count of 1/${denominator} planks, then set your slider.`
        },
        {
          stepNumber: 3,
          title: "Build & Ride the Fraction Bridge",
          instruction:
            "Hit 🚀 SEND IT! Watch the color-coded fraction beams align and carry your bike across the red-rock canyon!"
        }
      ],
      workedSolution: workedMiddle,
      toleranceMult: 1.4,
      tooLowCoach: `Short of the target fraction! Re-solve ${equationTemplate} using denominator ${denominator}.`,
      tooHighCoach: `Overshot the exact plank count! Re-check ${equationTemplate} and dial the numerator back.`,
      successCoach: `Precision bridge craft! Your fraction solver nailed ${exactAnswer}/${denominator}!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Proportional reasoning (`a/b = ?/d ⇔ b·? = a·d`) governs ramp rise-over-run slopes, truss scaling, and exact rational equivalence across engineering spans.",
      prompt: modeSummary,
      formula:
        modeCode === 1
          ? `${equationTemplate}   ⇒   ? = (${helperFracANum} × ${denominator}) ÷ ${helperFracADen}`
          : equationTemplate,
      steps: [
        {
          stepNumber: 1,
          title: "Proportional Scaling Check",
          instruction: `Inspect the rational relationship in ${equationTemplate} before solving for ?.`,
          checkPrompt: `If you double BOTH the canyon bridge's total plank slots (denominator) and the target numerator, what happens to the fraction of the canyon covered?`,
          checkChoices: [
            {
              label: "It stays strictly invariant — (2n)/(2d) = n/d represents the exact same ratio!",
              isCorrect: true,
              explanation:
                "Exactly! Scaling numerator and denominator by any nonzero constant k leaves the rational ratio k·n / (k·d) = n/d unchanged."
            },
            {
              label: "It covers twice as much of the canyon",
              isCorrect: false,
              explanation:
                "Doubling the denominator cuts each plank length in half, which cancels doubling the plank count!"
            },
            {
              label: "It covers half as much of the canyon",
              isCorrect: false,
              explanation:
                "Both numerator and denominator doubled together, so the ratio stays identical."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve the Exact Rational Numerator",
          instruction: `Compute ? in ${equationTemplate} and snap the slider to the exact integer plank count.`
        },
        {
          stepNumber: 3,
          title: "Send & Verify Bridge Ratio in 3D",
          instruction: `Hit 🚀 SEND IT! Confirm ${exactAnswer}/${denominator} aligns flush with the canyon guide beam!`
        }
      ],
      workedSolution: workedHigh,
      toleranceMult: 1.0,
      tooLowCoach: `Under-built! Re-solve ${equationTemplate} over denominator ${denominator}.`,
      tooHighCoach: `Over-built! Re-check ${equationTemplate} and reduce the numerator.`,
      successCoach: `Exact rational match! ${exactAnswer}/${denominator} locked the canyon truss cleanly!`
    },
    college: {
      tier: "college",
      conceptHook:
        "In multi-stage mechanical drivetrains and structural trusses, cascaded rational ratios multiply directly `(a/b)(c/d) = (ac)/(bd)` and project cleanly onto any compatible modular grid `1/N`.",
      prompt: modeSummary,
      formula:
        modeCode === 3
          ? `${equationTemplate}   ⇒   ? = (${helperFracANum}·${helperFracBNum}·${denominator}) / (${helperFracADen}·${helperFracBDen})`
          : equationTemplate,
      steps: [
        {
          stepNumber: 1,
          title: "Compound Rational Multiplication Check",
          instruction:
            "Verify how two cascaded fractional reductions combine before projecting onto denominator " +
            denominator +
            ".",
          checkPrompt:
            "When two fractional reduction stages (a/b) and (c/d) act in series, how do you compute their net combined fraction?",
          checkChoices: [
            {
              label: "Multiply straight across: (a·c) / (b·d), then rescale to the target denominator",
              isCorrect: true,
              explanation:
                "Spot on! Cascaded linear ratios compose multiplicatively: (a/b)(c/d) = (ac)/(bd), which then converts cleanly to ?/" +
                denominator +
                "."
            },
            {
              label: "Add the two fractions: (a/b) + (c/d)",
              isCorrect: false,
              explanation:
                "Addition applies to side-by-side lengths; cascaded gear/torque reductions always multiply!"
            },
            {
              label: "Average the numerators and average the denominators",
              isCorrect: false,
              explanation:
                "Averaging numerators and denominators (the mediant) does not equal the product of two ratios."
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Project Exactly onto 1/${denominator} Planks`,
          instruction: `Evaluate ${equationTemplate} to the exact integer numerator and lock the slider.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Modular Bridge Span",
          instruction: `Hit 🚀 SEND IT! Verify the exact ${exactAnswer}/${denominator} modular span locks in under load!`
        }
      ],
      workedSolution: workedCollege,
      toleranceMult: 0.65,
      tooLowCoach: `Below exact integer numerator for ${equationTemplate}. Re-evaluate the rational product/sum.`,
      tooHighCoach: `Above exact integer numerator for ${equationTemplate}. Re-check your reduction to denominator ${denominator}.`,
      successCoach: `Exact rational synthesis! ${exactAnswer}/${denominator} verified with zero error!`
    }
  };
}

interface AlgebraGondolaGuidedInput {
  leftCoeffA: number;
  leftConstB: number;
  rightCoeffC: number;
  rightConstD: number;
  exactX: number;
  equationTemplate: string;
  algebraEq: string;
  distributiveNote?: string;
}

function buildAlgebraGondolaGuided(
  cfg: AlgebraGondolaGuidedInput
): Readonly<Record<LearningTier, TierCurriculum>> {
  const {
    leftCoeffA,
    leftConstB,
    rightCoeffC,
    rightConstD,
    exactX,
    equationTemplate,
    algebraEq,
    distributiveNote
  } = cfg;
  const netCoeff = leftCoeffA - rightCoeffC;
  const netConst = rightConstD - leftConstB;
  const panTotal = leftCoeffA * exactX + leftConstB;
  const invOpConst =
    leftConstB >= 0
      ? `subtract ${leftConstB}`
      : `add ${Math.abs(leftConstB)}`;

  const workedElementary =
    leftCoeffA === 1 && rightCoeffC === 0
      ? `1) Start with ${algebraEq}.\n2) To get x alone, ${invOpConst} from BOTH pans: x = ${rightConstD} ${leftConstB >= 0 ? `− ${leftConstB}` : `+ ${Math.abs(leftConstB)}`} = ${exactX}.\n3) Check balance: ${exactX} + ${leftConstB} = ${panTotal} kg on both sides!`
      : `1) Start with ${algebraEq}.\n2) Isolate the mystery crates: ${netCoeff}x = ${netConst}.\n3) Divide equally among ${netCoeff} crates: x = ${netConst} ÷ ${netCoeff} = ${exactX} kg!`;

  const workedMiddle =
    rightCoeffC === 0
      ? `1) Start with ${algebraEq}.\n2) Undo the constant by choosing to ${invOpConst} on both sides: ${leftCoeffA}x = ${netConst}.\n3) Divide both sides by ${leftCoeffA}: x = ${netConst} ÷ ${leftCoeffA} = ${exactX} kg.\n4) Balance check: ${leftCoeffA}(${exactX}) ${leftConstB >= 0 ? `+ ${leftConstB}` : `− ${Math.abs(leftConstB)}`} = ${panTotal} kg!`
      : `1) Move x-crates together: subtract ${rightCoeffC}x from both sides ⇒ ${netCoeff}x ${leftConstB >= 0 ? `+ ${leftConstB}` : `− ${Math.abs(leftConstB)}`} = ${rightConstD}.\n2) Undo the constant (${invOpConst} on both sides): ${netCoeff}x = ${netConst}.\n3) Divide by ${netCoeff}: x = ${exactX} kg!`;

  const workedHigh = `1) Equation: ${algebraEq}.\n2) Collect variable terms on the left: (${leftCoeffA} − ${rightCoeffC})x = ${netCoeff}x.\n3) Collect constants on the right: ${rightConstD} − (${leftConstB}) = ${netConst}.\n4) Solve: x = ${netConst} / ${netCoeff} = ${exactX} kg (both gondola pans balance at ${panTotal} kg!).`;

  const workedCollege = distributiveNote
    ? `1) Expand distributive form: ${distributiveNote} ⇒ ${formatLinearSide(leftCoeffA, leftConstB, "x")} = ${formatLinearSide(rightCoeffC, rightConstD, "x")}.\n2) Combine like terms: (${leftCoeffA} − ${rightCoeffC})x = ${rightConstD} − (${leftConstB}) ⇒ ${netCoeff}x = ${netConst}.\n3) Solve: x = ${netConst} / ${netCoeff} = ${exactX} kg (verified equilibrium: ${panTotal} kg = ${panTotal} kg).`
    : workedHigh;

  return {
    elementary: {
      tier: "elementary",
      conceptHook:
        "An equals sign (`=`) is just like a gondola balance beam—whatever weight you add or take away from one pan, do the EXACT same thing to the other pan so it stays level!",
      prompt: `The alpine gondola balance reads ${algebraEq}. What weight (x kg) must each mystery gear crate have so both pans balance perfectly?`,
      formula: equationTemplate,
      steps: [
        {
          stepNumber: 1,
          title: "Keep the Gondola Beam Level!",
          instruction:
            "Think about how a two-pan balance beam stays level when you remove extra weights.",
          checkPrompt:
            "If you take a 4 kg weight off the LEFT pan of a balanced gondola scale, what must you do to keep the beam level?",
          checkChoices: [
            {
              label: "Take 4 kg off the RIGHT pan too!",
              isCorrect: true,
              explanation:
                "Spot on! Doing the exact same operation to both sides keeps the equation balanced while revealing the mystery crate x!"
            },
            {
              label: "Add 4 kg to the RIGHT pan.",
              isCorrect: false,
              explanation:
                "That would make the right pan 8 kg heavier and tip the gondola completely sideways!"
            },
            {
              label: "Do nothing to the RIGHT pan.",
              isCorrect: false,
              explanation:
                "Taking weight off only one side immediately tilts the balance beam!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Find the Mystery Crate Weight (x)",
          instruction: `Solve ${equationTemplate} by keeping both pans equal, then set the Mystery Crate Weight slider to your integer answer in kg!`
        },
        {
          stepNumber: 3,
          title: "Load the Crates & Check Balance!",
          instruction:
            "Hit 🚀 SEND IT! Watch the twin gondola pans weigh both sides and level out dead-flat when x is exact!"
        }
      ],
      workedSolution: workedElementary,
      toleranceMult: 2.2,
      tooLowCoach: `Left pan is too light! Re-check ${equationTemplate} and try a heavier mystery crate weight.`,
      tooHighCoach: `Left pan is too heavy! Re-check ${equationTemplate} and try a lighter mystery crate weight.`,
      successCoach: `Dead-level gondola! x = ${exactX} kg balanced both pans at ${panTotal} kg!`
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Solving a linear equation peels back operations in reverse order: first undo addition/subtraction on both sides, then divide by the crate multiplier!",
      prompt: `Balance the ski-patrol gondola equation ${algebraEq} by solving for the mystery crate mass x (in kg).`,
      formula: `${equationTemplate}   ⇒   x = (${rightConstD} − (${leftConstB})) ÷ ${netCoeff}`,
      steps: [
        {
          stepNumber: 1,
          title: "Undo Operations in Reverse Order",
          instruction: `Inspect ${algebraEq} and decide the cleanest first step to isolate the x-crates.`,
          checkPrompt: `In a two-step balance like ${leftCoeffA}x + 4 = ${leftCoeffA * exactX + 4}, what is the cleanest FIRST move to isolate x?`,
          checkChoices: [
            {
              label: "Subtract 4 from BOTH sides first, then divide by " + leftCoeffA,
              isCorrect: true,
              explanation:
                "Exactly! Undoing the loose constant first leaves pure x-crates on one pan, so one quick division solves x!"
            },
            {
              label: "Divide only the left side by " + leftCoeffA,
              isCorrect: false,
              explanation:
                "Any operation must be applied to BOTH sides of the equals sign (and to every term)!"
            },
            {
              label: "Add 4 to the left side and subtract 4 from the right side",
              isCorrect: false,
              explanation:
                "Doing opposite operations breaks equality — always apply the SAME operation to both sides!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Isolate x & Verify by Plugging Back In",
          instruction: `Compute x from ${equationTemplate}, plug your value back in to check both sides equal ${panTotal}, and dial the slider!`
        },
        {
          stepNumber: 3,
          title: "Send & Level the Alpine Scale",
          instruction: `Hit 🚀 SEND IT! Watch the 3D gondola balance beam lock horizontal at ${panTotal} kg = ${panTotal} kg!`
        }
      ],
      workedSolution: workedMiddle,
      toleranceMult: 1.4,
      tooLowCoach: `Too light! Re-solve ${equationTemplate}: undo the constant first, then divide by ${netCoeff}.`,
      tooHighCoach: `Too heavy! Plug your guess into ${algebraEq} — you'll see the left side exceeds the right!`,
      successCoach: `Clean algebra balance! x = ${exactX} kg leveled the alpine gondola!`
    },
    high: {
      tier: "high",
      conceptHook:
        "When mystery crates appear on BOTH pans (`a·x + b = c·x + d`), subtracting the smaller `c·x` from both sides collapses the problem into a single-variable balance `(a − c)x = d − b`.",
      prompt: `Solve the two-sided linear balance equation ${algebraEq} for the exact integer crate weight x (kg).`,
      formula: `${equationTemplate}   ⇒   (${leftCoeffA} − ${rightCoeffC})·? = ${rightConstD} − (${leftConstB})`,
      steps: [
        {
          stepNumber: 1,
          title: "Variables on Both Sides Strategy",
          instruction:
            "Check how removing equal crates from both pans simplifies the equation.",
          checkPrompt:
            "When x appears on BOTH sides of ax + b = cx + d (with a > c), what happens when you subtract cx from both sides?",
          checkChoices: [
            {
              label: "The right pan loses its x terms, leaving (a − c)x + b = d cleanly on the left!",
              isCorrect: true,
              explanation:
                "Right! Pulling identical mystery crates off both pans preserves equilibrium and collects all variables onto one side."
            },
            {
              label: "The x terms cancel out completely to zero on both sides",
              isCorrect: false,
              explanation:
                "Since a > c, subtracting cx leaves (a − c)x > 0 on the left pan!"
            },
            {
              label: "You must multiply both sides by x first",
              isCorrect: false,
              explanation:
                "Multiplying by x turns a simple linear equation into a quadratic — subtraction keeps it linear!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Collect Like Terms & Solve x",
          instruction: `Evaluate (${leftCoeffA} − ${rightCoeffC})x = ${rightConstD} − (${leftConstB}), divide by ${netCoeff}, and set the slider to x.`
        },
        {
          stepNumber: 3,
          title: "Send & Verify Equilibrium Torque",
          instruction: `Hit 🚀 SEND IT! Confirm both pans reach exact static balance (${panTotal} kg = ${panTotal} kg)!`
        }
      ],
      workedSolution: workedHigh,
      toleranceMult: 1.0,
      tooLowCoach: `Beam tilted! Check (${leftCoeffA} − ${rightCoeffC})x = ${netConst} carefully.`,
      tooHighCoach: `Over-weighted! Verify x = ${netConst} / ${netCoeff} in ${algebraEq}.`,
      successCoach: `Exact linear equilibrium! x = ${exactX} kg balanced both pans cleanly!`
    },
    college: {
      tier: "college",
      conceptHook:
        "Linear equilibrium `a·x + b = c·x + d` (including distributive forms `k(mx + n)`) has a unique solution `x = (d − b)/(a − c)` whenever the net slope `a − c ≠ 0`.",
      prompt: `Expand and solve the multi-step alpine gondola balance equation ${algebraEq} for the exact crate mass x (kg).`,
      formula: `${equationTemplate}   ⇒   x = (d − b) / (a − c)`,
      steps: [
        {
          stepNumber: 1,
          title: "Distributive Expansion & Uniqueness Check",
          instruction:
            "Verify the distributive law and sign handling before isolating x.",
          checkPrompt:
            "When expanding k(mx − n) on the left pan of a balance equation, which expanded form is exact?",
          checkChoices: [
            {
              label: "k·m·x − k·n (distribute k to BOTH the variable term and the signed constant!)",
              isCorrect: true,
              explanation:
                "Spot on! Forgetting to multiply the constant term by k is the #1 algebra slip — always distribute across every term inside the parentheses."
            },
            {
              label: "k·m·x − n (only multiply the x coefficient by k)",
              isCorrect: false,
              explanation:
                "The factor k multiplies the ENTIRE grouped expression, including −n!"
            },
            {
              label: "(k + m)x − (k + n)",
              isCorrect: false,
              explanation:
                "Distribution multiplies rather than adds: k(mx − n) = kmx − kn."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve Exact Rational/Integer Root",
          instruction: `Reduce ${equationTemplate} to ${netCoeff}·? = ${netConst}, solve x = ${netConst} / ${netCoeff}, and lock the slider.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Static Gondola Balance",
          instruction: `Hit 🚀 SEND IT! Confirm net torque τ = 0 at x = ${exactX} kg (${panTotal} kg on both sides)!`
        }
      ],
      workedSolution: workedCollege,
      toleranceMult: 0.65,
      tooLowCoach: `Non-zero net torque (x too low). Re-check signs in ${netCoeff}x = ${netConst}.`,
      tooHighCoach: `Non-zero net torque (x too high). Verify ${algebraEq} at your value of x.`,
      successCoach: `Static equilibrium verified! Unique root x = ${exactX} kg balanced the gondola!`
    }
  };
}

const BIKE_FRACTION_BRIDGE_CANONICAL_SOL = solveFractionBridge(8, 3, 8);
const BIKE_FRACTION_BRIDGE_EXACT = BIKE_FRACTION_BRIDGE_CANONICAL_SOL.missingPlanks; // 5

const BIKE_FRACTION_BRIDGE_GUIDED = buildFractionBridgeGuided({
  denominator: 8,
  existingNum: 3,
  targetNum: 8,
  exactAnswer: BIKE_FRACTION_BRIDGE_EXACT,
  bridgeLengthM: 12.0,
  helperFracANum: 1,
  helperFracADen: 4,
  helperFracBNum: 1,
  helperFracBDen: 8,
  modeCode: 0,
  equationTemplate: "3/8 + ?/8 = 8/8"
});

const SNOW_ALGEBRA_GONDOLA_CANONICAL_SOL = solveLinearAlgebraBalance(2, 4, 0, 14);
const SNOW_ALGEBRA_GONDOLA_EXACT = SNOW_ALGEBRA_GONDOLA_CANONICAL_SOL.exactX; // 5

const SNOW_ALGEBRA_GONDOLA_GUIDED = buildAlgebraGondolaGuided({
  leftCoeffA: 2,
  leftConstB: 4,
  rightCoeffC: 0,
  rightConstD: 14,
  exactX: SNOW_ALGEBRA_GONDOLA_EXACT,
  equationTemplate: "2·? + 4 = 14",
  algebraEq: "2x + 4 = 14"
});

const CHALLENGE_CONTRACT_SLUGS: Readonly<
  Record<ChallengeId, { readonly experimentId: string; readonly skillId: string }>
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

export const CHALLENGES: Readonly<Record<ChallengeId, ChallengeSpec>> = {
  "skate-10-stair-gap": {
    id: "skate-10-stair-gap",
    ...CHALLENGE_CONTRACT_SLUGS["skate-10-stair-gap"],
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
    mathLibStory: buildSkate10StairStory(0, 10, "1.80", "4.20"),
    equationTemplate: "4.20 ÷ 0.606 = ?",
    hints: [
      "Step 1: Find the fall time from Δy = ½·g·t² ⇒ t = √(2 × 1.80 / 9.81).",
      "Step 2: Fall time is t ≈ 0.606 s. Horizontal velocity stays constant in vacuum/air.",
      "Step 3: Divide horizontal gap by fall time: v₀ = 4.20 m / 0.606 s ≈ 6.93 m/s."
    ],
    params: {
      stairCount: 10,
      dropM: 1.8,
      gapM: 4.2,
      gravityMs2: STANDARD_GRAVITY_MS2,
      bonusOllieHeightM: 0.45,
      bonusOllieSpeedMs: SKATE_10_STAIR_OLLIE
    },
    guidedByTier: SKATE_10_STAIR_GUIDED,
    evaluateAnswer: createEvaluator(SKATE_10_STAIR_ROLLOFF, 0.2, "m/s"),
    evaluateForTier: createTierEvaluator(
      SKATE_10_STAIR_ROLLOFF,
      0.2,
      "m/s",
      SKATE_10_STAIR_GUIDED
    )
  },

  "skate-planet-ollie": {
    id: "skate-planet-ollie",
    ...CHALLENGE_CONTRACT_SLUGS["skate-planet-ollie"],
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
    mathLibStory: buildSkatePlanetOllieStory(0, 60, "0.54", "3.27"),
    equationTemplate: "60 × 3.255 = ?",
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
    guidedByTier: SKATE_PLANET_OLLIE_GUIDED,
    evaluateAnswer: createEvaluator(SKATE_PLANET_IMPULSE_EXACT, 6.0, "N·s"),
    evaluateForTier: createTierEvaluator(
      SKATE_PLANET_IMPULSE_EXACT,
      6.0,
      "N·s",
      SKATE_PLANET_OLLIE_GUIDED
    )
  },

  "snow-park-sweet-spot": {
    id: "snow-park-sweet-spot",
    ...CHALLENGE_CONTRACT_SLUGS["snow-park-sweet-spot"],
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
    mathLibStory: buildSnowParkSweetSpotStory(0, 30, "18.0"),
    equationTemplate: "√(18.0 × 9.81 ÷ sin 60°) = ?",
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
    guidedByTier: SNOW_SWEET_SPOT_GUIDED,
    evaluateAnswer: createEvaluator(SNOW_SWEET_SPOT_EXACT, 0.35, "m/s"),
    evaluateForTier: createTierEvaluator(
      SNOW_SWEET_SPOT_EXACT,
      0.35,
      "m/s",
      SNOW_SWEET_SPOT_GUIDED
    )
  },

  "snow-energy-drop": {
    id: "snow-energy-drop",
    ...CHALLENGE_CONTRACT_SLUGS["snow-energy-drop"],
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
    mathLibStory: buildSnowEnergyDropStory(0, 30, "14.0"),
    equationTemplate: "14.0² ÷ (2 × 9.81 × sin 30°) = ?",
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
    guidedByTier: SNOW_ENERGY_DROP_GUIDED,
    evaluateAnswer: createEvaluator(SNOW_ENERGY_DROP_EXACT, 0.5, "m"),
    evaluateForTier: createTierEvaluator(
      SNOW_ENERGY_DROP_EXACT,
      0.5,
      "m",
      SNOW_ENERGY_DROP_GUIDED
    )
  },

  "surf-hollow-barrel": {
    id: "surf-hollow-barrel",
    ...CHALLENGE_CONTRACT_SLUGS["surf-hollow-barrel"],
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
    mathLibStory: buildSurfHollowBarrelStory(0, "2.0", "0.11"),
    equationTemplate: "(1.50 ÷ 0.11) × √(2π × 2.0 ÷ 9.81) = ?",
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
    guidedByTier: SURF_HOLLOW_BARREL_GUIDED,
    evaluateAnswer: createEvaluator(SURF_BARREL_PERIOD_EXACT, 0.4, "s"),
    evaluateForTier: createTierEvaluator(
      SURF_BARREL_PERIOD_EXACT,
      0.4,
      "s",
      SURF_HOLLOW_BARREL_GUIDED
    )
  },

  "surf-buoyancy-catch": {
    id: "surf-buoyancy-catch",
    ...CHALLENGE_CONTRACT_SLUGS["surf-buoyancy-catch"],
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
    mathLibStory: buildSurfBuoyancyCatchStory(0, 70, 50),
    equationTemplate: "(0.50 × 70 × 1000) ÷ 1025 = ?",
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
    guidedByTier: SURF_BUOYANCY_GUIDED,
    evaluateAnswer: createEvaluator(SURF_BUOYANCY_EXACT, 0.75, "L"),
    evaluateForTier: createTierEvaluator(
      SURF_BUOYANCY_EXACT,
      0.75,
      "L",
      SURF_BUOYANCY_GUIDED
    )
  },

  "bike-canyon-drop": {
    id: "bike-canyon-drop",
    ...CHALLENGE_CONTRACT_SLUGS["bike-canyon-drop"],
    sport: "bike",
    tier: "Middle School",
    title: "Rampage Canyon Drop",
    prompt:
      "You're rolling horizontally (0°) off an 8.0 m Red Bull Rampage wooden cliff deck over a 10.0 m desert canyon gap onto a steep 35° catch-slope (g = 9.81 m/s²). Calculate the minimum horizontal roll-off speed v₀ needed to clear the canyon lip!",
    variableLabel: "Roll-Off Speed (v₀)",
    unit: "m/s",
    min: 3.0,
    max: 16.0,
    step: 0.1,
    defaultGuess: 5.0,
    exactAnswer: BIKE_CANYON_DROP_EXACT,
    tolerance: 0.55,
    formulaDisplay: "t = √(2Δy / g),   v₀ = Δz / t",
    mathLibStory: buildBikeCanyonDropStory(0, "8.0", "10.0", 35),
    equationTemplate: "10.0 ÷ 1.277 = ?",
    hints: [
      "Step 1: Find the free-fall time from the 8.0 m cliff deck: t = √(2 × 8.0 / 9.81).",
      "Step 2: Fall time is t ≈ 1.277 s while horizontal speed stays constant.",
      "Step 3: Divide the 10.0 m canyon gap by fall time: v₀ = 10.0 / 1.277 ≈ 7.83 m/s."
    ],
    params: {
      dropM: 8.0,
      gapM: 10.0,
      massKg: 88,
      catchSlopeDeg: 35,
      gravityMs2: STANDARD_GRAVITY_MS2
    },
    guidedByTier: BIKE_CANYON_DROP_GUIDED,
    evaluateAnswer: createEvaluator(BIKE_CANYON_DROP_EXACT, 0.55, "m/s"),
    evaluateForTier: createTierEvaluator(
      BIKE_CANYON_DROP_EXACT,
      0.55,
      "m/s",
      BIKE_CANYON_DROP_GUIDED
    )
  },

  "bike-fraction-bridge": {
    id: "bike-fraction-bridge",
    ...CHALLENGE_CONTRACT_SLUGS["bike-fraction-bridge"],
    sport: "bike",
    tier: "Middle School",
    title: "Fraction Canyon Bridge",
    prompt:
      "A 12.0 m Moab canyon bike bridge is split into 8 equal plank slots, and 3/8 of the bridge is already built. Solve 3/8 + ?/8 = 8/8 to find how many missing 1/8 planks complete 1 whole bridge!",
    variableLabel: "Missing Planks (Numerator)",
    unit: "/ 8",
    min: 0,
    max: 8,
    step: 1,
    defaultGuess: 2,
    exactAnswer: BIKE_FRACTION_BRIDGE_EXACT,
    tolerance: 0,
    formulaDisplay: "existing/d + ?/d = target/d   ⇒   ? = target − existing",
    mathLibStory: buildBikeFractionBridgeStory(0, 0, 8, 3, 12.0, 1, 4, 1, 8),
    answerDenominator: 8,
    equationTemplate: "3/8 + ?/8 = 8/8",
    hints: [
      "Step 1: One whole canyon bridge sliced into 8 equal slots equals 8/8.",
      "Step 2: 3/8 of the bridge is already bolted down.",
      "Step 3: Subtract numerators: 8 − 3 = 5 missing planks (5/8)!"
    ],
    params: {
      denominator: 8,
      existingNum: 3,
      targetNum: 8,
      bridgeLengthM: 12.0,
      helperFracANum: 1,
      helperFracADen: 4,
      helperFracBNum: 1,
      helperFracBDen: 8,
      modeCode: 0
    },
    guidedByTier: BIKE_FRACTION_BRIDGE_GUIDED,
    evaluateAnswer: createEvaluator(BIKE_FRACTION_BRIDGE_EXACT, 0, "/ 8"),
    evaluateForTier: createTierEvaluator(
      BIKE_FRACTION_BRIDGE_EXACT,
      0,
      "/ 8",
      BIKE_FRACTION_BRIDGE_GUIDED
    )
  },

  "snow-algebra-gondola": {
    id: "snow-algebra-gondola",
    ...CHALLENGE_CONTRACT_SLUGS["snow-algebra-gondola"],
    sport: "snow",
    tier: "Middle School",
    title: "Alpine Balance Algebra",
    prompt:
      "The Whistler Ski Patrol gondola balance beam holds 2 mystery gear crates (x kg each) plus 4 kg on the left pan, balanced against 14 kg on the right pan (2x + 4 = 14). Solve the exact weight x (kg) of each mystery crate!",
    variableLabel: "Mystery Crate Weight (x)",
    unit: "kg",
    min: 0,
    max: 20,
    step: 1,
    defaultGuess: 2,
    exactAnswer: SNOW_ALGEBRA_GONDOLA_EXACT,
    tolerance: 0,
    formulaDisplay: "a·x + b = c·x + d   ⇒   x = (d − b) / (a − c)",
    mathLibStory: buildSnowAlgebraGondolaStory(0, "2x + 4 = 14"),
    equationTemplate: "2·? + 4 = 14",
    hints: [
      "Step 1: Keep both pans level by subtracting 4 kg from both sides: 2x = 10.",
      "Step 2: Divide equally among the 2 mystery crates: x = 10 ÷ 2 = 5 kg.",
      "Step 3: Check balance: 2(5) + 4 = 14 kg on both sides!"
    ],
    params: {
      leftCoeffA: 2,
      leftConstB: 4,
      rightCoeffC: 0,
      rightConstD: 14,
      exactX: 5
    },
    guidedByTier: SNOW_ALGEBRA_GONDOLA_GUIDED,
    evaluateAnswer: createEvaluator(SNOW_ALGEBRA_GONDOLA_EXACT, 0, "kg"),
    evaluateForTier: createTierEvaluator(
      SNOW_ALGEBRA_GONDOLA_EXACT,
      0,
      "kg",
      SNOW_ALGEBRA_GONDOLA_GUIDED
    )
  }
} as const;

export const CHALLENGE_LIST: readonly ChallengeSpec[] = [
  CHALLENGES["skate-10-stair-gap"],
  CHALLENGES["skate-planet-ollie"],
  CHALLENGES["snow-park-sweet-spot"],
  CHALLENGES["snow-energy-drop"],
  CHALLENGES["snow-algebra-gondola"],
  CHALLENGES["surf-hollow-barrel"],
  CHALLENGES["surf-buoyancy-catch"],
  CHALLENGES["bike-canyon-drop"],
  CHALLENGES["bike-fraction-bridge"]
];

export function getChallengeById(id: ChallengeId): ChallengeSpec {
  return CHALLENGES[id];
}

export function getChallengesBySport(sport: ChallengeSport): ChallengeSpec[] {
  return CHALLENGE_LIST.filter((c) => c.sport === sport);
}

// ---------------------------------------------------------------------------
// Dynamic Parametric Problem Generator (`generateDynamicChallenge`)
// ---------------------------------------------------------------------------

function pickOne<T>(rng: () => number, items: readonly T[]): T {
  const idx = Math.floor(rng() * items.length);
  return items[idx >= items.length ? items.length - 1 : idx];
}

function randInt(rng: () => number, min: number, max: number): number {
  const lo = Math.ceil(min);
  const hi = Math.floor(max);
  if (hi <= lo) return lo;
  return lo + Math.floor(rng() * (hi - lo + 1));
}

function randStepped(
  rng: () => number,
  min: number,
  max: number,
  step: number,
  decimals: number
): number {
  const steps = Math.max(0, Math.round((max - min) / step));
  const picked = Math.floor(rng() * (steps + 1));
  return roundTo(min + Math.min(picked, steps) * step, decimals);
}

function fmtSlope(slope: number): string {
  const scaled = Math.round(slope * 1000);
  return scaled % 10 === 0 ? slope.toFixed(2) : slope.toFixed(3);
}

function computeDynamicBoundsAndGuess(
  exactAnswer: number,
  tolerance: number,
  step: number,
  absMinFloor: number,
  snapDecimals: number,
  rng: () => number
): { min: number; max: number; defaultGuess: number } {
  // Ensure `min` and `max` sit safely outside Elementary's 2.2× tolerance window
  const minSafeGap = tolerance * 2.8;
  const padBelow = Math.max(minSafeGap * 1.45, exactAnswer * 0.35);
  const padAbove = Math.max(minSafeGap * 1.55, exactAnswer * 0.45);

  let rawMin = Math.max(absMinFloor, exactAnswer - padBelow);
  if (exactAnswer - rawMin < minSafeGap + step) {
    rawMin = Math.max(step, exactAnswer - minSafeGap - step * 2);
  }
  const min = roundTo(Math.floor(rawMin / step) * step, snapDecimals);

  let rawMax = exactAnswer + padAbove;
  if (rawMax - exactAnswer < minSafeGap + step) {
    rawMax = exactAnswer + minSafeGap + step * 2;
  }
  const max = roundTo(Math.ceil(rawMax / step) * step, snapDecimals);

  // Start guess comfortably away from exactAnswer (at least 2.6× tolerance off)
  const minOffset = tolerance * 2.6;
  const desiredOffset = Math.max(
    minOffset,
    exactAnswer * (0.18 + rng() * 0.12)
  );
  const preferBelow = rng() < 0.65;
  const roomBelow = exactAnswer - min - step * 2;
  const roomAbove = max - exactAnswer - step * 2;

  let guessRaw: number;
  if (preferBelow && roomBelow >= minOffset) {
    guessRaw = exactAnswer - Math.min(desiredOffset, roomBelow);
  } else if (!preferBelow && roomAbove >= minOffset) {
    guessRaw = exactAnswer + Math.min(desiredOffset, roomAbove);
  } else if (roomBelow >= roomAbove) {
    guessRaw = exactAnswer - Math.min(desiredOffset, Math.max(minOffset, roomBelow));
  } else {
    guessRaw = exactAnswer + Math.min(desiredOffset, Math.max(minOffset, roomAbove));
  }

  const clampedGuess = clamp(guessRaw, min + step, max - step);
  const defaultGuess = roundTo(
    Math.round(clampedGuess / step) * step,
    snapDecimals
  );

  return { min, max, defaultGuess };
}

function generateDynamicSkate10Stair(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const bonusOllieHeightM = 0.45;
  const slugs = CHALLENGE_CONTRACT_SLUGS["skate-10-stair-gap"];

  let stairCount: number;
  let dropM: number;
  let gapM: number;

  if (tier === "elementary") {
    // Kid-friendly presets where fall time rounds cleanly to 0.5 / 0.6 / 0.7 s
    // and gapM / tRounded yields exact whole speeds (5, 6, 7, or 8 m/s).
    const presets: readonly { stairCount: number; gapM: number }[] = [
      { stairCount: 7, gapM: 2.5 },
      { stairCount: 7, gapM: 3.0 },
      { stairCount: 7, gapM: 3.5 },
      { stairCount: 7, gapM: 4.0 },
      { stairCount: 10, gapM: 3.0 },
      { stairCount: 10, gapM: 3.6 },
      { stairCount: 10, gapM: 4.2 },
      { stairCount: 10, gapM: 4.8 },
      { stairCount: 13, gapM: 3.5 },
      { stairCount: 13, gapM: 4.2 },
      { stairCount: 13, gapM: 4.9 },
      { stairCount: 13, gapM: 5.6 }
    ];
    const picked = pickOne(rng, presets);
    stairCount = picked.stairCount;
    dropM = roundTo(stairCount * 0.18, 2);
    gapM = picked.gapM;
  } else if (tier === "middle" && masteryScore < 50) {
    stairCount = randInt(rng, 7, 12);
    dropM = roundTo(stairCount * 0.18, 2);
    gapM = roundTo(stairCount * 0.42, 2);
  } else {
    stairCount = randInt(rng, 6, 14);
    dropM = roundTo(stairCount * 0.18, 2);
    const useVariedTread =
      (tier === "high" || tier === "college") && masteryScore >= 40;
    const tread = useVariedTread
      ? pickOne(rng, [0.38, 0.4, 0.42, 0.44, 0.46])
      : 0.42;
    gapM = roundTo(stairCount * tread, 2);
  }

  const fallTime = Math.sqrt((2 * dropM) / g);
  const fallTimeRounded1 = roundTo(fallTime, 1);
  const friendlySpeed = roundTo(gapM / fallTimeRounded1, 1);
  const exactAnswer = roundTo(
    computeHorizontalGapMinSpeed(dropM, gapM, g, 0),
    2
  );
  const ollieVy = computeOllieVelocity(bonusOllieHeightM, g);
  const bonusOllieSpeedMs = roundTo(
    computeHorizontalGapMinSpeed(dropM, gapM, g, ollieVy),
    2
  );
  const ollieFlightTime =
    (ollieVy + Math.sqrt(ollieVy * ollieVy + 2 * g * dropM)) / g;

  const twoDrop = roundTo(2 * dropM, 2);
  const dragDecel = (0.5 * 1.225 * 0.45 * exactAnswer * exactAnswer) / 65;
  const dragRangeLossM = 0.5 * dragDecel * fallTime * fallTime;
  const dragRangeLossCm = Math.max(1, Math.round(dragRangeLossM * 100));
  const dragLossPct = (dragRangeLossM / gapM) * 100;

  const dropStr = dropM.toFixed(2);
  const gapStr = gapM.toFixed(2);
  const t3 = fallTime.toFixed(3);
  const t4 = fallTime.toFixed(4);
  const t1 = fallTimeRounded1.toFixed(1);
  const exactStr = exactAnswer.toFixed(2);
  const bonusStr = bonusOllieSpeedMs.toFixed(2);
  const friendlyStr = friendlySpeed.toFixed(1);
  const gap10 = Math.round(gapM * 10);
  const t10 = Math.round(fallTimeRounded1 * 10);

  const tolerance = Math.max(0.18, roundTo(exactAnswer * 0.03, 2));
  const step = 0.01;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    1.5,
    2,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Gravity pulls you down at the exact same speed no matter how fast you roll forward—so rolling faster carries you farther before your wheels touch down!",
      prompt: `You roll off a ${stairCount}-stair drop (${dropStr} m tall) and spend about ${t1} seconds in the air. How fast do you need to roll to fly across all ${gapStr} meters of stairs?`,
      formula: `Speed ≈ Distance ÷ Air Time   (${gapStr} m ÷ ${t1} s)`,
      steps: [
        {
          stepNumber: 1,
          title: "Build Intuition: Roll Faster, Fly Farther!",
          instruction:
            "Before moving the slider, think about what happens to your air time when you roll faster off a flat ledge.",
          checkPrompt:
            "If you roll TWICE as fast off the top stair, what happens to your air time?",
          checkChoices: [
            {
              label: "It stays the same, so you fly twice as far!",
              isCorrect: true,
              explanation:
                "Spot on! Gravity only pulls straight down, so rolling faster forward keeps the exact same air time and carries you twice as far!"
            },
            {
              label: "You stay in the air twice as long.",
              isCorrect: false,
              explanation:
                "Good guess, but sideways speed doesn't fight gravity—only an upward ollie jump adds air time!"
            },
            {
              label: "You drop straight down faster.",
              isCorrect: false,
              explanation:
                "Gravity pulls down at the same rate whether you're stopped or zooming forward!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Estimate the Roll-Off Speed",
          instruction: `Think of ${gapStr} ÷ ${t1} just like ${gap10} ÷ ${t10} ≈ ${friendlyStr}! Slide the Roll-Off Speed right near ${exactStr} m/s.`
        },
        {
          stepNumber: 3,
          title: "Send It & Watch Gravity!",
          instruction: `Hit 🚀 SEND IT! Watch your skater arc past all ${stairCount} concrete steps while the red gravity arrow pulls down the entire flight.`
        }
      ],
      workedSolution: `1) Air time for a ${dropStr} m drop is about ${t1} seconds (exact: ${t3} s).\n2) Divide ${gapStr} ÷ ${t1} (like ${gap10} ÷ ${t10} ≈ ${friendlyStr} m/s).\n3) Using the exact ${t3} s air time gives ${exactStr} m/s!`,
      toleranceMult: 2.2,
      tooLowCoach: `Oof, clipped the bottom stairs! Try rolling faster—think ${gapStr} ÷ ${t1} ≈ ${friendlyStr} m/s!`,
      tooHighCoach: `Whoa, way past the ${stairCount}-stair landing! Dial your speed back near ${friendlyStr} m/s (${gapStr} ÷ ${t1}).`,
      successCoach: `Awesome stomp! You cleared all ${stairCount} stairs cleanly with your speed estimate!`
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Horizontal motion and vertical gravity act independently, so fall time depends only on stair height while gap clearance equals speed times fall time.",
      prompt: `A ${stairCount}-stair set drops Δy = ${dropStr} m and spans Δz = ${gapStr} m. Given fall time t ≈ ${t3} s on Earth (g = 9.81 m/s²), solve v₀ = Δz / t to clear the bottom step!`,
      formula: `t = √(2·Δy / g) ≈ ${t3} s,   v₀ = Δz / t`,
      steps: [
        {
          stepNumber: 1,
          title: "Check Independence of Motion",
          instruction:
            "Lock in how vertical air time controls the minimum roll-off speed.",
          checkPrompt: `Which change would let you clear the same ${gapStr} m gap at a SLOWER forward speed?`,
          checkChoices: [
            {
              label: "Popping an upward ollie to stay in the air longer",
              isCorrect: true,
              explanation: `Exactly! More air time t means v₀ = Δz / t gets smaller—a 0.45 m ollie drops the needed speed all the way to ${bonusStr} m/s!`
            },
            {
              label: "Carrying a heavier backpack",
              isCorrect: false,
              explanation: `Mass cancels in free-fall! A heavier skater falls in the exact same ${t3} s.`
            },
            {
              label: "Changing deck width without changing speed",
              isCorrect: false,
              explanation: `Your center of mass still falls ${dropStr} m in ${t3} s, so you still need the same forward speed.`
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Calculate v₀ = Distance ÷ Time",
          instruction: `Divide the ${gapStr} m horizontal gap by the ${t3} s fall time, then dial the slider to your answer.`
        },
        {
          stepNumber: 3,
          title: "Launch & Inspect 3D Physics",
          instruction:
            "Hit 🚀 SEND IT! Watch the real-time trajectory arc and check your landing distance past the bottom stair."
        }
      ],
      workedSolution: `1) Find fall time: t = √(2 × ${dropStr} / 9.81) = √(${(twoDrop / g).toFixed(3)}) ≈ ${t3} s.\n2) Use Speed = Distance ÷ Time: v₀ = ${gapStr} m / ${t3} s = ${exactStr} m/s.\n3) Check: ${exactStr} m/s × ${t3} s = ${gapStr} m!`,
      toleranceMult: 1.4,
      tooLowCoach: `Short of the landing! Re-check ${gapStr} ÷ ${t3} and boost your forward speed.`,
      tooHighCoach: `Overshot the exact minimum speed! Divide ${gapStr} m by ${t3} s and dial it back.`,
      successCoach: `Clean clearance! Your v = d / t calculation nailed the ${stairCount}-stair gap!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Zero initial vertical velocity turns a 2D stair gap into two decoupled 1D kinematic equations linked by the shared flight time t.",
      prompt: `Solve the exact horizontal launch speed v₀ needed to clear Δz = ${gapStr} m across a ${stairCount}-stair drop of Δy = ${dropStr} m (v_y0 = 0, g = 9.81 m/s², neglecting drag).`,
      formula: "Δy = ½·g·t²  ⇒  v₀ = Δz · √(g / 2Δy)",
      steps: [
        {
          stepNumber: 1,
          title: "Scaling Law Check",
          instruction:
            "Inspect the coupled projectile expression v₀ = Δz·√(g / 2Δy) before plugging in numbers.",
          checkPrompt:
            "If you double the stair drop height Δy while keeping Δz fixed, how does the required roll-off speed v₀ change?",
          checkChoices: [
            {
              label: "It decreases by a factor of √2 (about 0.707×)",
              isCorrect: true,
              explanation:
                "Correct! Doubling Δy multiplies flight time t = √(2Δy/g) by √2, so v₀ = Δz/t scales by 1/√2."
            },
            {
              label: "It cuts exactly in half (0.5×)",
              isCorrect: false,
              explanation:
                "Remember Δy is proportional to t², not t—so doubling Δy increases t by √2, not 2."
            },
            {
              label: "It stays unchanged because x and y are independent",
              isCorrect: false,
              explanation:
                "While accelerations decouple, both axes share the flight time t determined by Δy!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve Analytically & Dial Slider",
          instruction: `Compute t = √(${twoDrop.toFixed(2)} / 9.81) and v₀ = ${gapStr} / t to two decimal places, then set the slider.`
        },
        {
          stepNumber: 3,
          title: "Verify in 3D & Check Energy",
          instruction: `Hit 🚀 SEND IT! Confirm your 120 Hz parabola clears ${gapStr} m and watch potential energy convert to vertical kinetic energy.`
        }
      ],
      workedSolution: `1) Vertical kinematics: ${dropStr} = ½(9.81)t² ⇒ t = √(${twoDrop.toFixed(2)} / 9.81) = ${t4} s.\n2) Horizontal kinematics: v₀ = Δz / t = ${gapStr} / ${t4} = ${exactStr} m/s.\n3) Bonus check: adding a 0.45 m ollie gives v_y0 = √(2·9.81·0.45) = 2.97 m/s, extending flight time to ${ollieFlightTime.toFixed(3)} s and dropping v₀ to ${bonusStr} m/s.`,
      toleranceMult: 1.0,
      tooLowCoach: `Clipped the bottom step! Recompute t = √(2·${dropStr} / 9.81) and v₀ = ${gapStr} / t.`,
      tooHighCoach: `Too hot for the exact minimum threshold! Verify v₀ = ${gapStr} · √(9.81 / ${twoDrop.toFixed(2)}).`,
      successCoach: `Textbook kinematics! Your exact horizontal launch velocity cleared the ${stairCount}-stair set!`
    },
    college: {
      tier: "college",
      conceptHook:
        "Under vacuum kinematics v₀ = Δz√(g/2Δy) is exact, while real-world quadratic air drag F_d = −½ρC_dA|v|v adds a small coupled ODE perturbation.",
      prompt: `Compute the exact vacuum-limit roll-off speed v₀ for a ${stairCount}-stair set with Δy = ${dropStr} m, Δz = ${gapStr} m (g = 9.81 m/s²) within tight AP-C precision, then compare against quadratic drag in the 3D sim.`,
      formula: "m·r̈ = m·g − ½ρC_dA|v|v   (vacuum limit: v₀ = Δz·√(g/2Δy))",
      steps: [
        {
          stepNumber: 1,
          title: "Order-of-Magnitude Drag Perturbation",
          instruction: `Estimate whether aerodynamic drag meaningfully shifts the ${stairCount}-stair clearance before solving the vacuum limit.`,
          checkPrompt: `In standard air (ρ = 1.225 kg/m³, C_dA ≈ 0.45 m², m = 65 kg), roughly how much does quadratic drag shorten the ${gapStr} m range over ${t3} s?`,
          checkChoices: [
            {
              label: `Only ~${dragRangeLossCm} cm (~${dragLossPct.toFixed(1)}%), because drag impulse over ${t3} s is small`,
              isCorrect: true,
              explanation: `Exactly! a_dx ≈ −(½ρC_dAv₀²)/m ≈ −${dragDecel.toFixed(2)} m/s², giving Δz_drag ≈ ½a_dx t² ≈ −${dragRangeLossM.toFixed(3)} m (~${dragLossPct.toFixed(1)}%).`
            },
            {
              label: "Over 35% of the gap, making vacuum kinematics unusable",
              isCorrect: false,
              explanation: `Quadratic drag dominates at high speeds (20+ m/s) or long hang times, not a ${t3} s skate gap at ${exactStr} m/s.`
            },
            {
              label: "Zero — quadratic drag only acts vertically",
              isCorrect: false,
              explanation:
                "Drag opposes the full 3D velocity vector (−v̂), coupling both x and y components."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Precision Analytical Evaluation",
          instruction: `Evaluate v₀ = ${gapStr} × √(9.81 / ${twoDrop.toFixed(2)}) to 0.01 m/s and position the slider squarely inside the narrow College tolerance window.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Force Vectors + Work-Energy",
          instruction:
            "Hit 🚀 SEND IT! Inspect the 120 Hz drag vector and verify the work-energy residual E_i + W_drag = E_f."
        }
      ],
      workedSolution: `1) Exact analytical vacuum solution: t = √(2Δy/g) = √(${twoDrop.toFixed(2)}/9.81) = ${t4} s ⇒ v₀ = ${gapStr} / ${t4} = ${exactStr} m/s.\n2) First-order drag perturbation: a_dx ≈ −(½ρC_dAv₀²)/m ≈ −${dragDecel.toFixed(3)} m/s² ⇒ Δz_drag ≈ ½a_dx t² ≈ −${dragRangeLossM.toFixed(3)} m.\n3) Vacuum kinematics predicts clearance within ${dragLossPct.toFixed(1)}%; exact solver target is ${exactStr} m/s.`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Check significant figures in t = √(${twoDrop.toFixed(2)} / 9.81) = ${t4} s.`,
      tooHighCoach: `Above tight AP-C tolerance. Re-evaluate v₀ = ${gapStr} / ${t4} to 0.01 m/s precision.`,
      successCoach:
        "Precision stomp! Within AP-C tolerance of the exact analytical solution!"
    }
  };

  return {
    id: "skate-10-stair-gap",
    ...slugs,
    sport: "skate",
    tier: "Middle School",
    title: `Clear the ${stairCount}-Stair Gap`,
    prompt: `A ${stairCount}-stair concrete set drops Δy = ${dropStr} m vertically and spans Δz = ${gapStr} m horizontally on Earth (g = 9.81 m/s²). Calculate the minimum horizontal roll-off speed needed to clear the bottom step without ollieing! (Bonus: with a 0.45 m ollie, you only need ${bonusStr} m/s.)`,
    variableLabel: "Roll-Off Speed (v₀)",
    unit: "m/s",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: "t = √(2Δy / g),   v₀ = Δz / t",
    mathLibStory: buildSkate10StairStory(seed, stairCount, dropStr, gapStr),
    equationTemplate:
      tier === "elementary"
        ? `${gapM.toFixed(1)} ÷ ${t1} = ?`
        : isSwappedUnknownSeed(seed)
          ? `${gapStr} = ? × ${t3}`
          : `${gapStr} ÷ ${t3} = ?`,
    hints: [
      `Step 1: Find the fall time from Δy = ½·g·t² ⇒ t = √(2 × ${dropStr} / 9.81).`,
      `Step 2: Fall time is t ≈ ${t3} s. Horizontal velocity stays constant in vacuum/air.`,
      `Step 3: Divide horizontal gap by fall time: v₀ = ${gapStr} m / ${t3} s ≈ ${exactStr} m/s.`
    ],
    params: {
      stairCount,
      dropM,
      gapM,
      gravityMs2: g,
      bonusOllieHeightM,
      bonusOllieSpeedMs
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "m/s"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "m/s", guidedByTier)
  };
}

function generateDynamicSkatePlanetOllie(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const slugs = CHALLENGE_CONTRACT_SLUGS["skate-planet-ollie"];

  let massKg: number;
  let targetHeightM: number;

  if (tier === "elementary") {
    // Clean masses & rail heights whose Earth takeoff speeds land near 2.75 / 3.00 / 3.25 / 3.50 / 3.75 m/s
    massKg = pickOne(rng, [50, 55, 60, 65, 70, 75]);
    targetHeightM = pickOne(rng, [0.38, 0.46, 0.54, 0.62, 0.72]);
  } else if (tier === "middle" && masteryScore < 50) {
    massKg = randStepped(rng, 50, 74, 2, 0);
    targetHeightM = randStepped(rng, 0.4, 0.7, 0.02, 2);
  } else {
    massKg = randInt(rng, 48, 76);
    targetHeightM = randStepped(rng, 0.36, 0.76, 0.02, 2);
  }

  const earthSol = solvePlanetOllie("earth", massKg, targetHeightM);
  const moonSol = solvePlanetOllie("moon", massKg, targetHeightM);
  const exactAnswer = roundTo(earthSol.requiredImpulseNs, 1);
  const requiredVyMs = roundTo(earthSol.requiredVyMs, 3);
  const vy2 = roundTo(earthSol.requiredVyMs, 2);
  const moonHeightM = roundTo(moonSol.earthImpulseHeightOnPlanetM, 2);

  const halfMass = roundTo(massKg / 2, 1);
  const halfImpulse = roundTo(exactAnswer / 2, 1);
  const twoGh = roundTo(2 * g * targetHeightM, 4);
  const weightN = roundTo(massKg * g, 0);
  const popForceN = roundTo(exactAnswer / 0.12, 0);
  const totalNormalN = roundTo(massKg * g + exactAnswer / 0.12, 0);
  const bwRatio = roundTo(totalNormalN / (massKg * g), 1);
  const takeoffEnergyJ = roundTo((exactAnswer * exactAnswer) / (2 * massKg), 1);
  const normalImpulseNs = roundTo(exactAnswer + massKg * g * 0.12, 1);

  const hStr = targetHeightM.toFixed(2);
  const vyStr = requiredVyMs.toFixed(3);
  const vy2Str = vy2.toFixed(2);
  const exactStr = exactAnswer.toFixed(1);
  const moonHStr = moonHeightM.toFixed(2);

  const tolerance = Math.max(4.5, roundTo(exactAnswer * 0.03, 1));
  const step = 0.1;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    40,
    1,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "A stronger upward pop push launches you higher—and the exact same push sends you SIX times higher on the Moon where gravity is super weak!",
      prompt: `A ${massKg} kg skater needs an upward jump speed of about ${vy2Str} m/s to ollie onto a ${hStr} m rail. Multiply mass (${massKg}) by jump speed (${vy2Str}) to find the pop push!`,
      formula: `Pop Push (Impulse) = Mass × Jump Speed   (${massKg} × ${vy2Str})`,
      steps: [
        {
          stepNumber: 1,
          title: "Moon Gravity Superpower",
          instruction:
            "Think about how gravity changes your jump height when you skate in outer space!",
          checkPrompt:
            "If you do the EXACT same ollie pop on the Moon as on Earth, what happens?",
          checkChoices: [
            {
              label: "You soar way higher (~6× higher!) because Moon gravity is weak!",
              isCorrect: true,
              explanation: `You got it! Weak Moon gravity takes way longer to slow you down, so your ${hStr} m Earth ollie turns into a giant ${moonHStr} m Moon launch!`
            },
            {
              label: "You jump the exact same height because your legs didn't change.",
              isCorrect: false,
              explanation:
                "Your takeoff speed is the same, but weaker gravity pulls down much less gently—so you climb way higher!"
            },
            {
              label: "You can't jump at all without air.",
              isCorrect: false,
              explanation:
                "You push off the solid ground, not the air—so ollies work great in a vacuum!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Multiply ${massKg} × ${vy2Str}`,
          instruction: `Estimate ${massKg} × ${vy2Str} ≈ ${exactStr} N·s and slide the Upward Impulse right near ${exactStr} N·s.`
        },
        {
          stepNumber: 3,
          title: "Send on Earth — Then Try the Moon!",
          instruction: `Hit 🚀 SEND IT! Clear the ${hStr} m rail on Earth, then switch planets to Moon gravity and watch yourself fly ${moonHStr} meters high!`
        }
      ],
      workedSolution: `1) Jump speed needed for ${hStr} m on Earth is about ${vy2Str} m/s (exact: ${vyStr} m/s).\n2) Multiply mass × jump speed: ${massKg} × ${vyStr} = ${exactStr} N·s.\n3) On the Moon, that same pop launches you ${moonHStr} m high!`,
      toleranceMult: 2.2,
      tooLowCoach: `Not quite high enough to clear the ${hStr} m rail! Multiply ${massKg} × ${vy2Str} ≈ ${exactStr} N·s.`,
      tooHighCoach: `Whoa, way over the ${hStr} m rail! Check ${massKg} × ${vy2Str} ≈ ${exactStr} N·s and dial it back.`,
      successCoach:
        "Mega pop! You cleared the handrail cleanly—now toggle Moon gravity for liftoff!"
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Impulse is the total push (`mass × velocity change`) your legs deliver to the tail—more mass or higher jump speed requires proportionally more impulse.",
      prompt: `To clear a ${hStr} m rail on Earth, a ${massKg} kg skater must pop upward at v_y = ${vyStr} m/s. Calculate the required upward impulse J = m · v_y!`,
      formula: `v_y = √(2·g·h) ≈ ${vyStr} m/s,   J = m · v_y`,
      steps: [
        {
          stepNumber: 1,
          title: "Mass & Impulse Ratio",
          instruction:
            "Check how impulse scales when two different skaters clear the same rail.",
          checkPrompt: `If a ${halfMass} kg younger skater ollies to the SAME ${hStr} m rail on Earth, how much upward impulse J do they need?`,
          checkChoices: [
            {
              label: `Half as much (${halfImpulse.toFixed(1)} N·s) because they have half the mass for the same v_y`,
              isCorrect: true,
              explanation: `Right! Both skaters need the same takeoff speed v_y = ${vyStr} m/s, so half the mass means half the impulse J = m·v_y.`
            },
            {
              label: `The exact same ${exactStr} N·s because the rail height is identical`,
              isCorrect: false,
              explanation:
                "Height sets takeoff speed v_y, but impulse J = m·v_y still depends directly on mass m."
            },
            {
              label: "Twice as much because lighter skaters need more pop",
              isCorrect: false,
              explanation:
                "Less mass takes less push to reach the same speed!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Compute J = m · v_y",
          instruction: `Multiply ${massKg} kg × ${vyStr} m/s and set the Upward Impulse slider to your result.`
        },
        {
          stepNumber: 3,
          title: "Send & Compare Planets",
          instruction: `Hit 🚀 SEND IT! Watch the ${hStr} m Earth apex, then toggle Moon (1.62 m/s²) to see that exact impulse reach ${moonHStr} m!`
        }
      ],
      workedSolution: `1) Takeoff vertical speed for ${hStr} m on Earth: v_y = √(2 × 9.81 × ${hStr}) = ${vyStr} m/s.\n2) Impulse = mass × velocity change: J = ${massKg} kg × ${vyStr} m/s = ${exactStr} N·s.\n3) On the Moon (g = 1.62 m/s²), that same ${vyStr} m/s reaches h = ${vyStr}² / (2 × 1.62) = ${moonHStr} m!`,
      toleranceMult: 1.4,
      tooLowCoach: `Clipped the handrail! Multiply ${massKg} kg × ${vyStr} m/s and boost your pop impulse.`,
      tooHighCoach: `Over-popped past the exact target! Re-check ${massKg} × ${vyStr} and dial it back.`,
      successCoach:
        "Locked on! Your impulse J = m·v_y cleared the rail with precision!"
    },
    high: {
      tier: "high",
      conceptHook:
        "Combining the impulse-momentum theorem (`J = Δp = m·v_y`) with energy conservation (`½mv_y² = mgh`) links leg push directly to ollie apex height across any planet.",
      prompt: `A ${massKg} kg skater ollies over a ${hStr} m rail on Earth (g = 9.81 m/s²). Solve the vertical impulse J = m·√(2gh) required at pop takeoff.`,
      formula: "½m·v_y² = m·g·h  ⇒  J = m·√(2·g·h)",
      steps: [
        {
          stepNumber: 1,
          title: "Gravitational Scaling Check",
          instruction:
            "Express apex height h in terms of fixed impulse J, mass m, and gravity g.",
          checkPrompt:
            "With constant impulse J applied on different planets, how does apex height h scale with surface gravity g?",
          checkChoices: [
            {
              label: "Inversely proportional (h ∝ 1/g), since h = J² / (2m²g)",
              isCorrect: true,
              explanation:
                "Spot on! Fixed impulse fixes v_y = J/m, so h = v_y²/(2g) = J²/(2m²g) scales as 1/g—6.06× higher on the Moon!"
            },
            {
              label: "Inversely with √g (h ∝ 1/√g)",
              isCorrect: false,
              explanation:
                "That's the scaling for required J at fixed h; for fixed J, h = v_y²/(2g) is purely 1/g."
            },
            {
              label: "Directly proportional to g (h ∝ g)",
              isCorrect: false,
              explanation:
                "Stronger gravity pulls you down faster and reduces apex height."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve J = m·√(2gh)",
          instruction: `Evaluate v_y = √(2 × 9.81 × ${hStr}), multiply by ${massKg} kg, and dial the slider to the nearest 0.1 N·s.`
        },
        {
          stepNumber: 3,
          title: "Send & Watch KE ↔ PE Exchange",
          instruction: `Hit 🚀 SEND IT! Track kinetic-to-potential energy swap at the ${hStr} m apex, then switch to Moon/Mars/Jupiter!`
        }
      ],
      workedSolution: `1) Energy conservation: v_y = √(2·g·h) = √(2 × 9.81 × ${hStr}) = √(${twoGh.toFixed(4)}) = ${vyStr} m/s.\n2) Impulse-momentum theorem: J = Δp_y = m·v_y = ${massKg} × ${vyStr} = ${exactStr} N·s.\n3) Planet scaling check: g_Earth / g_Moon = 9.81 / 1.62 = 6.056 ⇒ h_Moon = ${hStr} × 6.056 = ${moonHStr} m.`,
      toleranceMult: 1.0,
      tooLowCoach: `Below ${hStr} m clearance! Recompute J = ${massKg} · √(2 × 9.81 × ${hStr}).`,
      tooHighCoach: `Above the exact required impulse! Check √(${twoGh.toFixed(3)}) ≈ ${vyStr} m/s times ${massKg} kg.`,
      successCoach:
        "Nailed the impulse-momentum equation! Now test h ∝ 1/g on the Moon!"
    },
    college: {
      tier: "college",
      conceptHook:
        "Net impulse ∫(F_N − mg)dt equals m·v_y at liftoff, so ground-reaction force during a ~0.12 s tail snap must exceed weight by J/Δt to impart target vertical momentum.",
      prompt: `Determine the exact net vertical impulse J = ∫F_net,y dt required for a ${massKg} kg skater to elevate their center of mass by Δh = ${hStr} m on Earth (g = 9.81 m/s²).`,
      formula: "J_net = ∫(F_N − mg)dt = m·√(2gΔh),   h(g) = J_net² / (2m²g)",
      steps: [
        {
          stepNumber: 1,
          title: "Ground-Reaction Force Analysis",
          instruction:
            "Distinguish net vertical impulse J_net from total normal-force impulse during push-off.",
          checkPrompt:
            "If the skater's tail pop push lasts Δt = 0.12 s, what average TOTAL normal force F_N must the ground exert?",
          checkChoices: [
            {
              label: `F_N = mg + J/Δt ≈ ${weightN} N + ${popForceN} N ≈ ${totalNormalN} N (~${bwRatio} bodyweights)`,
              isCorrect: true,
              explanation: `Exactly! The ground must first support weight mg = ${(massKg * g).toFixed(1)} N AND deliver net upward force J/Δt = ${popForceN} N to accelerate the skater.`
            },
            {
              label: `F_N = J/Δt ≈ ${popForceN} N only, ignoring weight during pop`,
              isCorrect: false,
              explanation:
                "Gravity continues acting throughout the 0.12 s push-off, so F_net = F_N − mg ⇒ F_N = mg + J/Δt."
            },
            {
              label: `F_N = mg ≈ ${weightN} N, because normal force always equals weight`,
              isCorrect: false,
              explanation:
                "If F_N = mg, net vertical acceleration is zero and the skater never leaves the ground!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Compute J_net to 0.1 N·s",
          instruction: `Evaluate J_net = ${massKg} × √(2 × 9.81 × ${hStr}) and lock the slider inside the narrow AP-C window.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Peak Energy J²/(2m)",
          instruction: `Hit 🚀 SEND IT! Verify peak vertical kinetic energy J²/(2m) = ${takeoffEnergyJ} J equals mgh on Earth and Moon alike.`
        }
      ],
      workedSolution: `1) From W_g = −ΔK: v_y0 = √(2gΔh) = √(2 × 9.81 × ${hStr}) = ${earthSol.requiredVyMs.toFixed(5)} m/s.\n2) Net impulse: J_net = m·v_y0 = ${massKg} × ${earthSol.requiredVyMs.toFixed(5)} = ${earthSol.requiredImpulseNs.toFixed(2)} N·s (${exactStr} N·s).\n3) Total normal impulse over Δt = 0.12 s is J_N = J_net + mgΔt = ${normalImpulseNs} N·s (F_N,avg ≈ ${(totalNormalN / 1000).toFixed(2)} kN). On the Moon (g = 1.62 m/s²), h = J_net²/(2m²g) = ${moonHStr} m.`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Verify ${massKg} × √(${twoGh.toFixed(4)}) = ${exactStr} N·s.`,
      tooHighCoach: `Above tight AP-C tolerance. Re-check J_net = ${massKg} × ${vyStr} N·s.`,
      successCoach: `Exact impulse-momentum solution! ${takeoffEnergyJ} J of vertical takeoff energy verified!`
    }
  };

  return {
    id: "skate-planet-ollie",
    ...slugs,
    sport: "skate",
    tier: "High School",
    title: "Moon vs. Earth Ollie Impulse",
    prompt: `A ${massKg} kg skater needs to clear a ${hStr} m handrail on Earth (g = 9.81 m/s²). Compute the required upward pop impulse J = m·v_y — then toggle to Moon gravity (1.62 m/s²) and watch that same impulse launch ${moonHStr} m high!`,
    variableLabel: "Upward Impulse (J)",
    unit: "N·s",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: "v_y = √(2·g·h),   J = m·v_y",
    mathLibStory: buildSkatePlanetOllieStory(seed, massKg, hStr, moonHStr),
    equationTemplate:
      tier === "elementary"
        ? `${massKg} × ${vy2Str} = ?`
        : isSwappedUnknownSeed(seed)
          ? `? ÷ ${massKg} = ${vyStr}`
          : `${massKg} × ${vyStr} = ?`,
    hints: [
      `Step 1: Solve takeoff vertical velocity from energy conservation: v_y = √(2 × 9.81 × ${hStr}).`,
      `Step 2: v_y ≈ ${vyStr} m/s upward off the tail pop.`,
      `Step 3: Multiply by skater mass: J = ${massKg} kg × ${vyStr} m/s ≈ ${exactStr} N·s.`
    ],
    params: {
      massKg,
      targetHeightM,
      gravityMs2: g,
      requiredVyMs
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "N·s"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "N·s", guidedByTier)
  };
}

function generateDynamicSnowParkSweetSpot(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const slugs = CHALLENGE_CONTRACT_SLUGS["snow-park-sweet-spot"];

  let angleDeg: number;
  let targetRangeM: number;

  if (tier === "elementary") {
    angleDeg = pickOne(rng, [26, 30, 34]);
    targetRangeM = pickOne(rng, [12, 14, 16, 18, 20, 22, 24]);
  } else if (tier === "middle" && masteryScore < 50) {
    angleDeg = pickOne(rng, [26, 28, 30, 32, 34]);
    targetRangeM = randStepped(rng, 14, 22, 1, 1);
  } else {
    angleDeg = randInt(rng, 24, 36);
    targetRangeM = randStepped(rng, 12, 26, 0.5, 1);
  }

  const exactAnswer = roundTo(
    computeSpeedForProjectileRange(targetRangeM, angleDeg, g),
    2
  );
  const twoAngle = angleDeg * 2;
  const angleRad = (angleDeg * Math.PI) / 180;
  const sin2Alpha = Math.sin((twoAngle * Math.PI) / 180);
  const rangeCoeff = sin2Alpha / g;
  const v0Sq = (targetRangeM * g) / sin2Alpha;
  const rangeAt10 = computeProjectileRange(10, angleDeg, g);
  const scaleFrom10 = exactAnswer / 10;
  const flightTime = (2 * exactAnswer * Math.sin(angleRad)) / g;
  const apexM = computeOllieHeight(exactAnswer * Math.sin(angleRad), g);

  const rangeStr = targetRangeM.toFixed(1);
  const exactStr = exactAnswer.toFixed(2);
  const exact1Str = exactAnswer.toFixed(1);
  const sin2Str = sin2Alpha.toFixed(4);
  const coeffStr = rangeCoeff.toFixed(4);
  const v0SqStr = v0Sq.toFixed(1);
  const rgStr = (targetRangeM * g).toFixed(2);
  const liftPct = Math.round(Math.sin(angleRad) * 100);
  const fwdPct = Math.round(Math.cos(angleRad) * 100);

  const tolerance = Math.max(0.28, roundTo(exactAnswer * 0.025, 2));
  const step = 0.01;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    4.0,
    2,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Every park jump has a sweet spot—too slow and you land short on the flat deck (knuckle!), too fast and you overshoot past the landing!",
      prompt: `You're hitting a ${angleDeg}° snow jump to reach a ${rangeStr}-meter tabletop landing. At 10 m/s you fly ~${rangeAt10.toFixed(1)} meters, while ${exact1Str} m/s flies all ${rangeStr} meters! Dial in the sweet-spot speed!`,
      formula: `Sweet-Spot Speed ≈ 10 m/s × ${scaleFrom10.toFixed(2)} ≈ ${exact1Str} m/s`,
      steps: [
        {
          stepNumber: 1,
          title: "Speed Boost Magic",
          instruction:
            "Before adjusting the slider, notice how jump distance grows super fast when you go a little quicker!",
          checkPrompt: `If 10 m/s lands at ~${rangeAt10.toFixed(1)} m on this ${angleDeg}° jump, how does doubling your speed to 20 m/s change your jump distance?`,
          checkChoices: [
            {
              label: `You fly 4× farther (~${(rangeAt10 * 4).toFixed(0)} m) — a little extra speed adds a LOT of distance!`,
              isCorrect: true,
              explanation: `Boom! Extra speed makes you fly faster forward AND stay in the air longer, so ${exact1Str} m/s reaches the full ${rangeStr} m landing!`
            },
            {
              label: `You fly exactly 2× farther (~${(rangeAt10 * 2).toFixed(0)} m).`,
              isCorrect: false,
              explanation:
                "Speed boosts BOTH forward travel AND hang time, so doubling speed multiplies jump distance by 2 × 2 = 4×!"
            },
            {
              label: "Slower speeds float farther on a snow ramp.",
              isCorrect: false,
              explanation:
                "Slower speeds mean less upward lift and shorter distance—you'd land right at the lip!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Dial In the Sweet Spot",
          instruction: `Because distance grows with speed × speed, slide Takeoff Speed right around ${exact1Str} m/s to hit ${rangeStr} m!`
        },
        {
          stepNumber: 3,
          title: "Send the Park Tabletop!",
          instruction: `Hit 🚀 SEND IT! Watch your skier soar over the ${rangeStr} m tabletop and stomp the landing sweet spot!`
        }
      ],
      workedSolution: `1) On this ${angleDeg}° kicker, 10 m/s flies about ${rangeAt10.toFixed(1)} meters.\n2) Because distance grows with speed × speed, scaling to ${exact1Str} m/s lands right at ${rangeStr} meters!\n3) Exact sweet-spot speed: ${exactStr} m/s.`,
      toleranceMult: 2.2,
      tooLowCoach: `Knuckled short on the flat deck! Bump your speed closer to ${exact1Str} m/s.`,
      tooHighCoach: `Overshot the ${rangeStr} m sweet spot! Dial back near ${exact1Str} m/s!`,
      successCoach: `Stomped the sweet spot! Butter-smooth landing on the ${rangeStr} m park jump!`
    },
    middle: {
      tier: "middle",
      conceptHook: `A ${angleDeg}° ramp splits your takeoff speed into upward lift (${liftPct}% of your speed) and forward speed (${fwdPct}% of your speed), creating a smooth parabolic arc.`,
      prompt: `On a ${angleDeg}° snow kicker, jump distance follows R ≈ ${coeffStr} · v₀² on Earth. Solve what lip speed v₀ gives an exact R = ${rangeStr} m tabletop landing!`,
      formula: `v₀² = R ÷ ${coeffStr}   ⇒   v₀ = √(${rangeStr} ÷ ${coeffStr})`,
      steps: [
        {
          stepNumber: 1,
          title: "Why Range Scales with Speed Squared",
          instruction:
            "Think about both the vertical and horizontal effects of speeding up on a ramp.",
          checkPrompt: `On a ${angleDeg}° ramp, why does doubling your takeoff speed v₀ make you jump 4× farther?`,
          checkChoices: [
            {
              label:
                "You move 2× faster forward AND stay in the air 2× longer (2 × 2 = 4×)!",
              isCorrect: true,
              explanation:
                "Yes! Horizontal speed doubles AND vertical pop doubles (doubling hang time), so distance = speed × time quadruples!"
            },
            {
              label: "Gravity becomes 4× weaker when you go fast.",
              isCorrect: false,
              explanation:
                "Gravity stays fixed at 9.81 m/s² no matter how fast you launch."
            },
            {
              label: "Snow friction stops pulling you back in midair.",
              isCorrect: false,
              explanation:
                "True that snow friction ends at the lip, but the 4× jump comes from doubling both speed and air time!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Divide & Take the Square Root",
          instruction: `Compute ${rangeStr} ÷ ${coeffStr} ≈ ${v0SqStr}, then take √${v0SqStr} ≈ ${exactStr} m/s. Dial your slider!`
        },
        {
          stepNumber: 3,
          title: "Send & Inspect Apex + Air Time",
          instruction: `Hit 🚀 SEND IT! Watch your 3D flight across the ${rangeStr} m tabletop and check the live air-time telemetry (${flightTime.toFixed(2)} s).`
        }
      ],
      workedSolution: `1) For a ${angleDeg}° ramp on Earth, R / v₀² = sin(${twoAngle}°) / 9.81 ≈ ${coeffStr} s²/m.\n2) Solve v₀² = ${rangeStr} / ${coeffStr} ≈ ${v0SqStr} m²/s².\n3) Take the square root: √${v0SqStr} = ${exactStr} m/s!`,
      toleranceMult: 1.4,
      tooLowCoach: `Landed short of ${rangeStr} m! Check √(${rangeStr} / ${coeffStr}) ≈ √${v0SqStr} and raise your speed.`,
      tooHighCoach: `Sent it past the sweet spot! Check √${v0SqStr} ≈ ${exactStr} m/s and dial it back.`,
      successCoach: `Clean tabletop stomp! Your square-root speed solver hit ${rangeStr} m right on cue!`
    },
    high: {
      tier: "high",
      conceptHook: `Decomposing takeoff velocity into v_x = v₀cos(${angleDeg}°) and v_y = v₀sin(${angleDeg}°) yields the classic level-ground range formula R = v₀²sin(2α)/g.`,
      prompt: `A park kicker launches at α = ${angleDeg}° toward a level R = ${rangeStr} m landing sweet spot (g = 9.81 m/s², neglecting drag). Solve the exact takeoff speed v₀.`,
      formula: `R = (v₀² · sin(2α)) / g   ⇒   v₀ = √(R·g / sin(${twoAngle}°))`,
      steps: [
        {
          stepNumber: 1,
          title: "Optimal Launch Angle Check",
          instruction:
            "Analyze the trigonometric factor sin(2α) in the projectile range equation.",
          checkPrompt:
            "Which launch angle α maximizes horizontal range R on level ground for a fixed speed v₀ (neglecting drag)?",
          checkChoices: [
            {
              label: "45°, because sin(2α) = sin(90°) = 1 reaches its maximum",
              isCorrect: true,
              explanation: `Exactly! sin(2α) peaks at 2α = 90° (α = 45°), while ${angleDeg}° achieves sin(${twoAngle}°) = ${sin2Str} of the max range.`
            },
            {
              label: `${angleDeg}°, because shallower ramps always fly farthest`,
              isCorrect: false,
              explanation: `At ${angleDeg}°, sin(2α) = sin(${twoAngle}°) ≈ ${sin2Str}, which is less than sin(90°) = 1.`
            },
            {
              label: "60°, because higher arcs always fly farther",
              isCorrect: false,
              explanation:
                "60° has longer flight time, but smaller horizontal speed—giving the exact same level range as 30°!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Invert the Range Formula",
          instruction: `Plug sin(${twoAngle}°) = ${sin2Str} into v₀ = √(${rangeStr} × 9.81 / ${sin2Str}) and set your slider to two decimal places.`
        },
        {
          stepNumber: 3,
          title: "Send & Verify Flight Time",
          instruction: `Hit 🚀 SEND IT! Confirm your 120 Hz trajectory lands at R = ${rangeStr} m with flight time T = 2v₀sin(${angleDeg}°)/g ≈ ${flightTime.toFixed(2)} s.`
        }
      ],
      workedSolution: `1) sin(2α) = sin(${twoAngle}°) = ${sin2Str}.\n2) Rearrange R = v₀²sin(2α)/g ⇒ v₀² = (${rangeStr} × 9.81) / ${sin2Str} = ${v0SqStr} m²/s².\n3) Take the square root: v₀ = √${v0SqStr} = ${exactStr} m/s (flight time ${flightTime.toFixed(2)} s, apex ${apexM.toFixed(2)} m).`,
      toleranceMult: 1.0,
      tooLowCoach: `Short of the ${rangeStr} m sweet spot! Recompute √(${rangeStr} × 9.81 / sin ${twoAngle}°).`,
      tooHighCoach: `Overshot the ${rangeStr} m landing! Remember sin(2α) = sin(${twoAngle}°) = ${sin2Str}, not sin(${angleDeg}°).`,
      successCoach: `Dialed! Your trig projectile solution stomped the ${rangeStr} m tabletop!`
    },
    college: {
      tier: "college",
      conceptHook:
        "Level-ground range R = v₀²sin(2α)/g is symmetric in vacuum, whereas aerodynamic drag breaks parabola symmetry and shifts the optimal launch angle below 45°.",
      prompt: `Solve the exact vacuum takeoff speed v₀ for α = ${angleDeg}°, R = ${rangeStr} m (g = 9.81 m/s²) to AP-C precision, and evaluate how alpine air drag alters the trajectory.`,
      formula: "v₀ = √(R·g / sin(2α)),   F_d = −½ρC_dA|v|v",
      steps: [
        {
          stepNumber: 1,
          title: "Aerodynamic Asymmetry Check",
          instruction:
            "Consider how quadratic drag modifies the symmetric vacuum parabola.",
          checkPrompt: `When quadratic air drag is active on this ${angleDeg}° park jump, how does the trajectory change relative to vacuum?`,
          checkChoices: [
            {
              label: `The descending leg becomes steeper than ${angleDeg}° and range shortens below ${rangeStr} m`,
              isCorrect: true,
              explanation: `Correct! Horizontal velocity decays monotonically under drag, so impact angle |atan(v_y/v_x)| exceeds ${angleDeg}° and range drops ~4–6%.`
            },
            {
              label: "The trajectory stays perfectly symmetric, just scaled smaller",
              isCorrect: false,
              explanation:
                "Drag breaks time-reversal symmetry: ascent is shorter and steeper deceleration on v_x makes descent steeper than ascent."
            },
            {
              label: "Air drag extends range by lifting the skis",
              isCorrect: false,
              explanation:
                "Pure drag opposes velocity and strictly dissipates mechanical energy (W_drag < 0)."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Exact Analytical Inversion",
          instruction: `Compute v₀ = √(${rangeStr} × 9.81 / sin(${twoAngle}°)) to 0.01 m/s and set the slider cleanly inside the tight AP-C band.`
        },
        {
          stepNumber: 3,
          title: "Send & Compare Vacuum vs. Drag",
          instruction:
            "Hit 🚀 SEND IT! Compare the vacuum trajectory curve against the live 120 Hz aerodynamic drag simulation."
        }
      ],
      workedSolution: `1) Exact vacuum inversion: v₀ = √(R·g / sin${twoAngle}°) = √(${rgStr} / ${sin2Alpha.toFixed(6)}) = √${v0Sq.toFixed(3)} = ${exactStr} m/s.\n2) Flight time T = 2v₀sin(${angleDeg}°)/g = ${flightTime.toFixed(3)} s; apex y_max = v₀²sin²(${angleDeg}°)/(2g) = ${apexM.toFixed(3)} m.\n3) With alpine drag (ρ ≈ 1.05–1.225 kg/m³, C_dA ≈ 0.55 m²), non-conservative work reduces range by ~4–6%.`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Check √(${rgStr} / ${sin2Alpha.toFixed(5)}) = ${exactStr} m/s.`,
      tooHighCoach: `Above tight AP-C tolerance. Verify sin(${twoAngle}°) = ${sin2Str} and re-solve to 0.01 m/s.`,
      successCoach:
        "Surgical precision! Exact vacuum takeoff speed locked within AP-C tolerance!"
    }
  };

  return {
    id: "snow-park-sweet-spot",
    ...slugs,
    sport: "snow",
    tier: "High School",
    title: "Stomp the Park Sweet Spot",
    prompt: `You're hitting a ${angleDeg}° park kicker aimed at a ${rangeStr} m level tabletop landing on Earth (g = 9.81 m/s², neglecting drag). Solve the exact lip takeoff speed v₀ required to land right on the sweet spot!`,
    variableLabel: "Takeoff Speed (v₀)",
    unit: "m/s",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: "R = (v₀² · sin(2α)) / g  ⇒  v₀ = √(R·g / sin(2α))",
    mathLibStory: buildSnowParkSweetSpotStory(seed, angleDeg, rangeStr),
    equationTemplate:
      tier === "elementary"
        ? `10 × ${scaleFrom10.toFixed(2)} ≈ ?`
        : tier === "middle"
          ? `√(${rangeStr} ÷ ${coeffStr}) = ?`
          : `√(${rangeStr} × 9.81 ÷ sin ${twoAngle}°) = ?`,
    hints: [
      `Step 1: Compute sin(2α) = sin(${twoAngle}°) ≈ ${sin2Str}.`,
      `Step 2: Rearrange the range formula: v₀² = (${rangeStr} × 9.81) / ${sin2Str} ≈ ${v0SqStr} m²/s².`,
      `Step 3: Take the square root: v₀ = √${v0SqStr} ≈ ${exactStr} m/s.`
    ],
    params: {
      angleDeg,
      targetRangeM,
      gravityMs2: g
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "m/s"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "m/s", guidedByTier)
  };
}

function generateDynamicSnowEnergyDrop(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const slugs = CHALLENGE_CONTRACT_SLUGS["snow-energy-drop"];

  let slopeDeg: number;
  let targetSpeedMs: number;

  if (tier === "elementary") {
    // 30° gives an exact 2-to-1 ramp ratio (sin 30° = 0.5 => d = 2 * h)!
    slopeDeg = 30;
    targetSpeedMs = pickOne(rng, [10, 11, 12, 13, 14, 15, 16, 18]);
  } else if (tier === "middle" && masteryScore < 50) {
    slopeDeg = pickOne(rng, [25, 28, 30, 32, 35]);
    targetSpeedMs = randStepped(rng, 11, 16, 0.5, 1);
  } else {
    slopeDeg = randInt(rng, 22, 36);
    targetSpeedMs = randStepped(rng, 10, 18, 0.5, 1);
  }

  const slopeRad = (slopeDeg * Math.PI) / 180;
  const sinTheta = Math.sin(slopeRad);
  const cosTheta = Math.cos(slopeRad);
  const cotTheta = cosTheta / sinTheta;
  const slopeRatio = 1 / sinTheta;
  const vSq = targetSpeedMs * targetSpeedMs;
  const dropHeightM = vSq / (2 * g);
  const exactAnswer = roundTo(dropHeightM / sinTheta, 2);
  const accelAlongSlope = g * sinTheta;
  const steep45Dist = dropHeightM / Math.sin(Math.PI / 4);

  const muTest = 0.05;
  const frictionFactor = 1 / (1 - muTest * cotTheta);
  const dWithFriction = exactAnswer * frictionFactor;
  const frictionPct = (frictionFactor - 1) * 100;
  const effSin = sinTheta - muTest * cosTheta;

  const vStr = targetSpeedMs.toFixed(1);
  const hStr = dropHeightM.toFixed(2);
  const h1Str = dropHeightM.toFixed(1);
  const sinStr = sinTheta.toFixed(4);
  const ratioStr = slopeDeg === 30 ? "2" : slopeRatio.toFixed(2);
  const exactStr = exactAnswer.toFixed(2);
  const exact1Str = exactAnswer.toFixed(1);

  const tolerance = Math.max(0.4, roundTo(exactAnswer * 0.025, 2));
  const step = 0.1;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    2.5,
    1,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Height is stored speed! Dropping down a ramp turns your starting height into zoom at the bottom—just like a roller coaster!",
      prompt: `To hit ${vStr} m/s at the bottom of a ${slopeDeg}° ski ramp, you need a vertical drop of ${h1Str} meters. On a ${slopeDeg}° ramp, you slide ${ratioStr} meters along the snow for every 1 meter you drop. How far up the ramp should you start?`,
      formula: `Ramp Distance = ${ratioStr} × Vertical Drop   (${ratioStr} × ${h1Str} m)`,
      steps: [
        {
          stepNumber: 1,
          title: "The Gravity Race!",
          instruction:
            "Before moving the start gate, predict who wins a race on super-slick icy snow!",
          checkPrompt:
            "If a big adult skier and a small kid skier start from the same spot on a frictionless ramp, who reaches the bottom faster?",
          checkChoices: [
            {
              label: "They tie! Gravity speeds everyone up at the exact same rate.",
              isCorrect: true,
              explanation:
                "Whoa, cool science fact! Without friction or wind, heavy and light skiers drop at the exact same speed!"
            },
            {
              label: "The heavier skier goes twice as fast.",
              isCorrect: false,
              explanation:
                "Gravity pulls harder on more mass, but more mass is also harder to speed up—so they cancel out to a tie!"
            },
            {
              label: "The lighter skier goes twice as fast.",
              isCorrect: false,
              explanation:
                "Lighter mass has less gravity pull too, so both skiers arrive at the exact same speed!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Scale the Vertical Drop to Ramp Length",
          instruction: `Multiply the ${h1Str} m vertical drop by ${ratioStr} (${ratioStr} × ${h1Str} ≈ ${exact1Str} m) and slide your Ramp Distance right near ${exact1Str} m!`
        },
        {
          stepNumber: 3,
          title: "Drop In & Watch Energy Trade!",
          instruction: `Hit 🚀 SEND IT! Watch the Potential Energy bar empty into the Kinetic Energy bar as your skier accelerates to ${vStr} m/s!`
        }
      ],
      workedSolution: `1) Reaching ${vStr} m/s takes a ${hStr} m vertical drop.\n2) On a ${slopeDeg}° ramp, the slope is ${ratioStr}× as long as its height.\n3) ${hStr} m × ${ratioStr} = ${exactStr} m up the ramp!`,
      toleranceMult: 2.2,
      tooLowCoach: `Too close to the lip—not enough speed! Multiply ${h1Str} m × ${ratioStr} ≈ ${exact1Str} m.`,
      tooHighCoach: `Too high up the mountain—you'll zoom way past ${vStr} m/s! Slide back near ${exact1Str} m.`,
      successCoach: `Perfect drop-in! You turned ${h1Str} m of height into ${vStr} m/s of pure speed!`
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Gravitational potential energy (`mgh`) converts 100% into kinetic energy (`½mv²`) on frictionless snow—and mass cancels out completely!",
      prompt: `A frictionless ${slopeDeg}° snow in-run has sin(${slopeDeg}°) = ${sinStr} (so d = h / ${sinStr}). Find the vertical drop h = v²/(2g) for v = ${vStr} m/s, then solve start-gate distance d!`,
      formula: `h = v² / (2·g),   d = h / sin(${slopeDeg}°)   (sin ${slopeDeg}° = ${sinStr})`,
      steps: [
        {
          stepNumber: 1,
          title: "Where Did Mass Go?",
          instruction:
            "Notice that the prompt never mentions whether the skier weighs 45 kg or 95 kg!",
          checkPrompt:
            "Why didn't the problem give us the skier's mass in kilograms?",
          checkChoices: [
            {
              label: "Mass appears on both sides of m·g·h = ½·m·v², so it cancels out!",
              isCorrect: true,
              explanation:
                "Bingo! Dividing both sides by m leaves g·h = ½·v² — valid for any frictionless skier!"
            },
            {
              label: "Skis make your mass equal to zero on snow.",
              isCorrect: false,
              explanation:
                "Your mass is definitely still there—it just cancels algebraically between PE and KE!"
            },
            {
              label: "Mass only matters when going uphill.",
              isCorrect: false,
              explanation:
                "Mass cancels on frictionless uphill climbs too!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve Height h, Then Convert to Ramp d",
          instruction: `Calculate h = ${vStr}² ÷ 19.62 ≈ ${hStr} m, then divide by sin(${slopeDeg}°) = ${sinStr} and set your slider!`
        },
        {
          stepNumber: 3,
          title: "Drop In & Check Lip Speed",
          instruction: `Hit 🚀 SEND IT! Watch your skier accelerate down the ${slopeDeg}° ramp and hit ${vStr} m/s right at the takeoff lip!`
        }
      ],
      workedSolution: `1) Vertical drop: h = v² / (2g) = ${vSq.toFixed(2)} / 19.62 = ${hStr} m.\n2) Convert height to ramp distance: d = ${hStr} / sin(${slopeDeg}°) = ${hStr} / ${sinStr} = ${exactStr} m.`,
      toleranceMult: 1.4,
      tooLowCoach: `Not enough drop to hit ${vStr} m/s! Divide h ≈ ${hStr} m by sin(${slopeDeg}°) = ${sinStr}.`,
      tooHighCoach: `Too far up the in-run! Check h = ${vSq.toFixed(1)} / 19.62 ≈ ${hStr} m and d = h / ${sinStr} ≈ ${exactStr} m.`,
      successCoach: `Dialed start gate! Potential energy converted straight into ${vStr} m/s at the lip!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Energy conservation on an inclined plane gives m·g·(d·sinθ) = ½mv², yielding identical results to Newton's 2nd law kinematics v² = 2(g·sinθ)d.",
      prompt: `Calculate the start-gate slope distance d along a frictionless ${slopeDeg}° in-run needed to accelerate from rest to v = ${vStr} m/s at the lip (g = 9.81 m/s²).`,
      formula: "m·g·(d·sinθ) = ½·m·v²  ⇒  d = v² / (2·g·sinθ)",
      steps: [
        {
          stepNumber: 1,
          title: "Ramp Angle vs. Energy Drop",
          instruction:
            "Compare how vertical drop h and ramp length d respond if we redesign the in-run steeper.",
          checkPrompt: `If we steepen the frictionless in-run from ${slopeDeg}° to 45° for the same ${vStr} m/s target speed, what happens to h and d?`,
          checkChoices: [
            {
              label: `Vertical drop h stays ${hStr} m, while slope distance d shrinks to ${steep45Dist.toFixed(1)} m`,
              isCorrect: true,
              explanation:
                "Exactly! Conservation of energy depends only on Δy = h = v²/(2g), so a steeper ramp reaches that same drop in a shorter distance d = h/sinθ."
            },
            {
              label: "Both vertical drop h and slope distance d stay unchanged",
              isCorrect: false,
              explanation:
                "h stays constant, but d = h / sin(θ) decreases as sin(θ) increases."
            },
            {
              label: "Vertical drop h increases because the slope is steeper",
              isCorrect: false,
              explanation:
                "Work by gravity depends only on vertical displacement Δy, not ramp angle."
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Evaluate d = v² / (2g sin ${slopeDeg}°)`,
          instruction: `Compute ${vStr}² / (2 × 9.81 × ${sinStr}) and dial the start-gate slider to 0.1 m.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Conservation of Energy",
          instruction:
            "Hit 🚀 SEND IT! Confirm normal force does zero work (F_N ⊥ v) while total mechanical energy stays flat!"
        }
      ],
      workedSolution: `1) Cancel mass from m·g·d·sin(${slopeDeg}°) = ½m·v².\n2) Solve d = v² / (2·g·sin${slopeDeg}°) = ${vSq.toFixed(2)} / (19.62 × ${sinStr}) = ${exactStr} m.\n3) Kinematics check: a = g·sin(${slopeDeg}°) = ${accelAlongSlope.toFixed(3)} m/s², v = √(2·a·d) = ${vStr} m/s.`,
      toleranceMult: 1.0,
      tooLowCoach: `Lip speed came up short! Verify d = ${vStr}² / (2 × 9.81 × sin ${slopeDeg}°).`,
      tooHighCoach: `Too much starting PE! Check ${vSq.toFixed(1)} / (19.62 × ${sinStr}) = ${exactStr} m.`,
      successCoach: `Clean energy drop! ${vStr} m/s achieved right at the jump lip!`
    },
    college: {
      tier: "college",
      conceptHook:
        "By the work-energy theorem ΔK = W_g + W_f, adding kinetic snow friction μ_k extends start-gate distance by the factor 1 / (1 − μ_k cotθ).",
      prompt: `Solve the exact frictionless start-gate distance d for v = ${vStr} m/s on a ${slopeDeg}° plane (g = 9.81 m/s²), then analyze the non-conservative work penalty when wax friction μ_k > 0 is enabled.`,
      formula: "d = v² / [2·g·(sinθ − μ_k·cosθ)]   (μ_k = 0 limit: v² / (2g sinθ))",
      steps: [
        {
          stepNumber: 1,
          title: "Non-Conservative Work Perturbation",
          instruction:
            "Quantify how much extra in-run distance real ski-wax friction demands.",
          checkPrompt: `With waxed snow friction μ_k = 0.05 on this ${slopeDeg}° ramp, by roughly what percentage must you lengthen d to still hit ${vStr} m/s?`,
          checkChoices: [
            {
              label: `About +${frictionPct.toFixed(1)}%, since sin${slopeDeg}° − 0.05·cos${slopeDeg}° = ${effSin.toFixed(4)} vs. ${sinStr}`,
              isCorrect: true,
              explanation: `Spot on! d/d₀ = 1 / (1 − μ_k cot${slopeDeg}°) = ${frictionFactor.toFixed(4)} (+${frictionPct.toFixed(1)}%, or ${dWithFriction.toFixed(2)} m).`
            },
            {
              label: "Exactly +5.0%, equal to μ_k",
              isCorrect: false,
              explanation: `Friction scales with N = mg cosθ while driving gravity scales with mg sinθ, introducing a cot(${slopeDeg}°) = ${cotTheta.toFixed(3)} multiplier!`
            },
            {
              label: "+50%, because friction eats half the potential energy",
              isCorrect: false,
              explanation:
                "μ_k = 0.05 is low-friction waxed snow, dissipating a modest fraction of total gravitational work."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve Exact Frictionless Limit",
          instruction: `Compute d = ${vStr}² / (2 × 9.81 × ${sinStr}) to 0.1 m and place the slider inside the tight AP-C tolerance band.`
        },
        {
          stepNumber: 3,
          title: "Send & Inspect Inclined-Plane FBD",
          instruction: `Hit 🚀 SEND IT! Track F_g, F_N, and E_i + W_friction = E_f live down the ${slopeDeg}° slope.`
        }
      ],
      workedSolution: `1) Frictionless analytical solution: d = v² / (2g sin${slopeDeg}°) = ${vSq.toFixed(2)} / ${(2 * g * sinTheta).toFixed(4)} = ${exactStr} m.\n2) With kinetic friction μ_k: a_∥ = g(sinθ − μ_k cosθ), so d(μ_k) = d₀ / (1 − μ_k cotθ).\n3) At μ_k = 0.05 and θ = ${slopeDeg}° (cot${slopeDeg}° = ${cotTheta.toFixed(3)}), d = ${dWithFriction.toFixed(2)} m (+${frictionPct.toFixed(1)}% longer).`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Check ${vStr}² / (2 × 9.81 × ${sinStr}) = ${exactStr} m.`,
      tooHighCoach: `Above tight AP-C tolerance. Verify d = ${vStr}² / (2 × 9.81 × sin ${slopeDeg}°) = ${exactStr} m.`,
      successCoach:
        "Exact work-energy calibration! Start gate verified to AP-C tolerance!"
    }
  };

  return {
    id: "snow-energy-drop",
    ...slugs,
    sport: "snow",
    tier: "Middle School",
    title: "Start-Gate Energy Drop",
    prompt: `To hit ${vStr} m/s at the jump lip from rest on a frictionless ${slopeDeg}° snow in-run (g = 9.81 m/s²), how far up the ramp (slope distance d) must you place the start gate?`,
    variableLabel: "Ramp Distance (d)",
    unit: "m",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: "m·g·(d·sinθ) = ½·m·v²  ⇒  d = v² / (2·g·sinθ)",
    mathLibStory: buildSnowEnergyDropStory(seed, slopeDeg, vStr),
    equationTemplate:
      tier === "elementary"
        ? `${ratioStr} × ${h1Str} = ?`
        : tier === "middle"
          ? `${hStr} ÷ ${sinStr} = ?`
          : `${vStr}² ÷ (2 × 9.81 × sin ${slopeDeg}°) = ?`,
    hints: [
      `Step 1: Mass cancels! Vertical drop needed is h = v² / (2g) = ${vStr}² / (2 × 9.81) ≈ ${hStr} m.`,
      `Step 2: On a ${slopeDeg}° ramp, vertical height h = d · sin(${slopeDeg}°) = ${sinStr} · d.`,
      `Step 3: Divide height by sin(${slopeDeg}°): d = ${hStr} / ${sinStr} ≈ ${exactStr} m.`
    ],
    params: {
      slopeDeg,
      targetSpeedMs,
      gravityMs2: g
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "m"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "m", guidedByTier)
  };
}

function generateDynamicSurfHollowBarrel(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const targetXi = 1.5;
  const slugs = CHALLENGE_CONTRACT_SLUGS["surf-hollow-barrel"];

  let beachSlope: number;
  let swellHeightM: number;

  if (tier === "elementary") {
    beachSlope = pickOne(rng, [0.1, 0.11, 0.12, 0.13]);
    swellHeightM = pickOne(rng, [1.6, 2.0, 2.4, 2.8]);
  } else if (tier === "middle" && masteryScore < 50) {
    beachSlope = randStepped(rng, 0.09, 0.13, 0.01, 2);
    swellHeightM = randStepped(rng, 1.8, 3.0, 0.2, 1);
  } else {
    beachSlope = randStepped(rng, 0.08, 0.14, 0.005, 3);
    swellHeightM = randStepped(rng, 1.6, 3.4, 0.1, 1);
  }

  const exactT = solvePeriodForIribarren(targetXi, beachSlope, swellHeightM, g);
  const exactAnswer = roundTo(exactT, 1);
  const L0 = (g * exactT * exactT) / (2 * Math.PI);
  const c0 = (g * exactT) / (2 * Math.PI);
  const cg = c0 / 2;
  const xiOverSlope = targetXi / beachSlope;
  const sqrtFactor = Math.sqrt((2 * Math.PI * swellHeightM) / g);
  const tSqShortcut = L0 / 1.56;

  const slopeStr = fmtSlope(beachSlope);
  const heightStr = swellHeightM.toFixed(1);
  const xiStr = targetXi.toFixed(2);
  const exactStr = exactAnswer.toFixed(1);
  const l0Int = Math.round(L0);
  const l0Str = L0.toFixed(1);
  const c0Str = c0.toFixed(1);
  const cgStr = cg.toFixed(1);

  const tolerance = Math.max(0.35, roundTo(exactAnswer * 0.026, 2));
  const step = 0.1;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    5.0,
    1,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Long-period ocean swells carry way more energy and stretch out farther—so when they hit a shallow reef, they pitch forward into a hollow tube you can surf inside!",
      prompt: `A ${heightStr} m ocean swell is rolling onto a reef with slope ${slopeStr}. Short choppy waves just crumble into mush, while a long groundswell around ${exactStr} seconds pitches into a hollow barrel! Dial the wave timer (period)!`,
      formula: `Longer Wait Between Waves (Period T)  ⇒  Hollow ${heightStr} m Barrel at ~${exactStr} s!`,
      steps: [
        {
          stepNumber: 1,
          title: "Wind Chop vs. Groundswell",
          instruction:
            "Oceanographers count the seconds between wave crests—that number is called the Swell Period!",
          checkPrompt: `If ${heightStr} m waves arrive every ${exactStr} seconds instead of every 7 seconds, how does the wave break on this shallow reef?`,
          checkChoices: [
            {
              label: "It pitches out into a hollow, curling barrel!",
              isCorrect: true,
              explanation:
                "Yeww! Long-period groundswells feel the shallow reef early and throw their lip way out front to make a tube!"
            },
            {
              label: "It shrinks into tiny flat ripples.",
              isCorrect: false,
              explanation:
                "Actually the opposite! Longer periods mean faster, more powerful ocean swells!"
            },
            {
              label: "It travels backward out to sea.",
              isCorrect: false,
              explanation:
                "Swells always march toward the beach—longer periods just make them travel faster and pitch harder!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Dial In Groundswell Period",
          instruction: `Slide Swell Period past the choppy wind-wave range right into the hollow barrel sweet spot near ${exactStr} s!`
        },
        {
          stepNumber: 3,
          title: "Send It Into the Barrel!",
          instruction:
            "Hit 🚀 SEND IT! Watch the 3D wave lip pitch overhead into a hollow plunging barrel!"
        }
      ],
      workedSolution: `1) Choppy wind waves (6–9 s) crumble gently.\n2) On this ${slopeStr} reef with ${heightStr} m swell, a groundswell around ${exactStr} s pitches into a clean plunging tube.\n3) Exact magic period for ξ = ${xiStr}: ${exactStr} seconds!`,
      toleranceMult: 2.2,
      tooLowCoach: `Too choppy—the wave is crumbling instead of tubing! Slide Swell Period higher toward ${exactStr} s!`,
      tooHighCoach: `Whoa, super-long period! Dial it back near ${exactStr} s for the cleanest barrel!`,
      successCoach:
        "Pitted! You dialed in a dreamy hollow groundswell barrel!"
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Swell period T controls how long and fast waves travel in deep water (`L₀ ≈ 1.56·T²`), and surfers use the Iribarren number ξ to predict spilling vs. plunging barrels!",
      prompt: `Our shallow reef (slope ${slopeStr}, swell H₀ = ${heightStr} m) needs a deep-water wavelength of L₀ ≈ ${l0Int} m to pitch into a hollow barrel (ξ = ${xiStr}). Using L₀ ≈ 1.56 · T², solve the swell period T in seconds!`,
      formula: `L₀ ≈ 1.56 · T²   ⇒   T ≈ √(${l0Int} ÷ 1.56)`,
      steps: [
        {
          stepNumber: 1,
          title: "Wavelength & Period Shortcut",
          instruction:
            "Check how dramatically swell period stretches the distance between wave crests.",
          checkPrompt:
            "In deep ocean water, if you double swell period T from 8 s to 16 s, what happens to wavelength L₀?",
          checkChoices: [
            {
              label: "It becomes 4× longer (because L₀ grows with T²!)",
              isCorrect: true,
              explanation:
                "Exactly! At 8 s, L₀ ≈ 100 m; at 16 s, L₀ ≈ 400 m — four times the distance between crests!"
            },
            {
              label: "It becomes 2× longer.",
              isCorrect: false,
              explanation:
                "Wave speed doubles (2×), and period doubles (2×), so wavelength = speed × period quadruples (4×)!"
            },
            {
              label: "It stays the same.",
              isCorrect: false,
              explanation:
                "Ocean gravity waves are dispersive—longer periods always mean much longer wavelengths!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Solve T = √(${l0Int} ÷ 1.56)`,
          instruction: `Divide ${l0Int} ÷ 1.56 ≈ ${tSqShortcut.toFixed(1)}, then take the square root to get T ≈ ${exactStr} s. Set your Swell Period slider!`
        },
        {
          stepNumber: 3,
          title: "Send & Watch the Plunging Lip",
          instruction: `Hit 🚀 SEND IT! Confirm your breaker badge reads PLUNGING (ξ ≈ ${xiStr}) as your surfer carves into the barrel!`
        }
      ],
      workedSolution: `1) Required wavelength for ξ = ${xiStr} on slope ${slopeStr} with H₀ = ${heightStr} m: L₀ = ${heightStr} × (${xiStr} / ${slopeStr})² ≈ ${l0Str} m.\n2) Deep-water shortcut: T² = L₀ / 1.56 = ${l0Str} / 1.56 ≈ ${tSqShortcut.toFixed(1)} s².\n3) Take the square root: T = √${tSqShortcut.toFixed(1)} ≈ ${exactStr} s!`,
      toleranceMult: 1.4,
      tooLowCoach: `Period too short for ξ = ${xiStr}! Re-check √(${l0Int} / 1.56) ≈ ${exactStr} s.`,
      tooHighCoach: `Period too long for ξ = ${xiStr}! Check √${tSqShortcut.toFixed(1)} ≈ ${exactStr} s and dial it back.`,
      successCoach: `Clean barrel! Your wavelength shortcut hit the plunging ξ = ${xiStr} sweet spot!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Linear Airy wave dispersion links deep-water wavelength to period via L₀ = gT²/(2π), while the surf-similarity (Iribarren) number ξ = tan(β)/√(H₀/L₀) classifies the breaker shape.",
      prompt: `For a reef of slope tan(β) = ${slopeStr} and deep-water swell height H₀ = ${heightStr} m, invert the Iribarren equation to find the swell period T that hits ξ = ${xiStr} (plunging barrel).`,
      formula: "ξ = tan(β) / √(H₀ / L₀),  L₀ = g·T²/(2π)  ⇒  T = (ξ/tanβ)·√(2πH₀/g)",
      steps: [
        {
          stepNumber: 1,
          title: "Reef Bathymetry Check",
          instruction:
            "See how seabed slope tan(β) shapes the surf-similarity number ξ.",
          checkPrompt:
            "Holding swell height H₀ and period T fixed, what happens to ξ if the swell hits a STEEPER reef (larger tan β)?",
          checkChoices: [
            {
              label: "ξ increases, making the wave pitch harder (more plunging/surging)",
              isCorrect: true,
              explanation:
                "Right! Because ξ = tan(β)/√(H₀/L₀) is directly proportional to tan(β), steeper reefs like Pipeline and Teahupo'o throw heavy hollow lips!"
            },
            {
              label: "ξ decreases, turning the wave into a gentle spilling beach break",
              isCorrect: false,
              explanation:
                "Gentle shallow-slope beaches (small tan β) give low ξ < 0.5 spilling waves, not steep reefs!"
            },
            {
              label: "ξ is independent of seabed slope",
              isCorrect: false,
              explanation:
                "Bathymetry slope tan(β) is right in the numerator of the Iribarren number!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Invert Airy Dispersion & Iribarren",
          instruction: `Compute (${xiStr} / ${slopeStr}) × √(2π × ${heightStr} / 9.81) and set the Swell Period slider to 0.1 s.`
        },
        {
          stepNumber: 3,
          title: "Send & Inspect Live Wave Telemetry",
          instruction: `Hit 🚀 SEND IT! Check deep wavelength L₀ ≈ ${l0Int} m, phase speed c₀ ≈ ${c0Str} m/s, and plunging Iribarren ξ = ${xiStr}!`
        }
      ],
      workedSolution: `1) Rearrange ξ = tan(β)/√(H₀/L₀) for wavelength: L₀ = H₀(ξ/tanβ)² = ${heightStr} × (${xiStr}/${slopeStr})² = ${l0Str} m.\n2) Invert L₀ = gT²/(2π): T = √(2πL₀/g) = ${exactT.toFixed(2)} s (${exactStr} s).\n3) Check: ξ = ${xiStr} sits right in the hollow plunging window (0.5 < ξ < 3.3).`,
      toleranceMult: 1.0,
      tooLowCoach: `ξ came out below ${xiStr}! Re-check T = (${xiStr} / ${slopeStr}) · √(2π·${heightStr} / 9.81).`,
      tooHighCoach: `ξ came out above ${xiStr}! Verify √(2π·${heightStr} / 9.81) ≈ ${sqrtFactor.toFixed(3)} times ${xiOverSlope.toFixed(2)}.`,
      successCoach: `Hollow perfection! Your Airy dispersion + Iribarren solution nailed ξ = ${xiStr}!`
    },
    college: {
      tier: "college",
      conceptHook:
        "Deep-water gravity waves obey the dispersive relation ω² = gk (so group velocity c_g = ½c₀), and shoaling onto slope tanβ triggers plunging instability controlled by ξ₀ = tanβ / √(H₀/L₀).",
      prompt: `Solve the exact deep-water swell period T satisfying ξ₀ = ${xiStr} for H₀ = ${heightStr} m and tan(β) = ${slopeStr} under Airy linear wave theory (g = 9.81 m/s²).`,
      formula: "ω² = g·k·tanh(kh) → L₀ = gT²/(2π),   T = (ξ₀/tanβ)·√(2πH₀/g)",
      steps: [
        {
          stepNumber: 1,
          title: "Dispersive Group Velocity Check",
          instruction:
            "Recall how storm swell energy propagates across an ocean basin in deep water.",
          checkPrompt: `A ${exactStr} s groundswell travels from a storm 3000 km away. At what speed does the wave-energy PACKET arrive?`,
          checkChoices: [
            {
              label: `At group velocity c_g = c₀/2 = gT/(4π) ≈ ${cgStr} m/s (half crest speed!)`,
              isCorrect: true,
              explanation:
                "Exactly! Since ω = √(gk), c_g = dω/dk = ½√(g/k) = c₀/2. Individual crests outrun the swell set and vanish at the front!"
            },
            {
              label: `At phase velocity c₀ = gT/(2π) ≈ ${c0Str} m/s`,
              isCorrect: false,
              explanation: `c₀ = ${c0Str} m/s is the individual crest speed; energy propagates at c_g = dω/dk = c₀/2 in deep water.`
            },
            {
              label: "At shallow-water speed √(gh) throughout the open ocean",
              isCorrect: false,
              explanation:
                "√(gh) is the non-dispersive shallow-water limit (kh ≪ 1), not deep ocean swell (kh ≫ 1)."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Precision Dispersion Inversion",
          instruction: `Evaluate T = (${xiStr} / ${slopeStr}) × √(2π × ${heightStr} / 9.81) to 0.1 s and set the slider inside the tight AP-C tolerance band.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Shoaling Transition",
          instruction: `Hit 🚀 SEND IT! Watch the wave transition from deep-water phase speed c₀ ≈ ${c0Str} m/s down to shallow breaking speed √(g(h + 0.38H₀)).`
        }
      ],
      workedSolution: `1) Deep-water dispersion (kh ≫ 1, tanh(kh) → 1): L₀ = gT²/(2π) ⇒ H₀/L₀ = 2πH₀/(gT²).\n2) Substitute into ξ₀ = tanβ / √(H₀/L₀): T = (${xiStr} / ${slopeStr})·√(2π × ${heightStr} / 9.81) = ${xiOverSlope.toFixed(4)} × ${sqrtFactor.toFixed(4)} = ${exactT.toFixed(3)} s (${exactStr} s).\n3) Deep phase speed c₀ = gT/(2π) = ${c0Str} m/s; group velocity c_g = ${cgStr} m/s; L₀ = ${l0Str} m.`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Check (${xiStr} / ${slopeStr}) × √(2π·${heightStr} / 9.81) = ${exactT.toFixed(2)} s.`,
      tooHighCoach: `Above tight AP-C tolerance. Re-verify deep dispersion inversion T = ${exactStr} s.`,
      successCoach: `Hydrodynamic bullseye! Plunging surf-similarity ξ₀ = ${xiStr} verified!`
    }
  };

  return {
    id: "surf-hollow-barrel",
    ...slugs,
    sport: "surf",
    tier: "AP Physics 1",
    title: "Dial the Hollow Barrel",
    prompt: `A shallow reef has effective seabed slope tan(β) = ${slopeStr} and an incoming H₀ = ${heightStr} m swell. Solve the swell period T needed to hit a plunging Iribarren number ξ = ${xiStr} for a clean hollow barrel!`,
    variableLabel: "Swell Period (T)",
    unit: "s",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay:
      "L₀ = g·T²/(2π),  ξ = tan(β)/√(H₀/L₀)  ⇒  T = (ξ/tanβ)·√(2πH₀/g)",
    mathLibStory: buildSurfHollowBarrelStory(seed, heightStr, slopeStr),
    equationTemplate:
      tier === "elementary"
        ? `Period T = ? s (H₀ = ${heightStr} m, slope ${slopeStr})`
        : tier === "middle"
          ? `√(${l0Int} ÷ 1.56) = ?`
          : `(${xiStr} ÷ ${slopeStr}) × √(2π × ${heightStr} ÷ 9.81) = ?`,
    hints: [
      `Step 1: Solve for required deep-water wavelength: L₀ = H₀ · (ξ / tanβ)² = ${heightStr} × (${xiStr} / ${slopeStr})² ≈ ${l0Str} m.`,
      `Step 2: Invert Airy deep-water dispersion: T² = (2π · L₀) / g ≈ ${(exactT * exactT).toFixed(1)} s².`,
      `Step 3: Take the square root: T ≈ ${exactStr} s.`
    ],
    params: {
      beachSlope,
      swellHeightM,
      targetXi,
      gravityMs2: g
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "s"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "s", guidedByTier)
  };
}

function generateDynamicSurfBuoyancyCatch(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const rho = SEAWATER_DENSITY_KG_M3;
  const slugs = CHALLENGE_CONTRACT_SLUGS["surf-buoyancy-catch"];

  let massKg: number;
  let targetSupportRatio: number;

  if (tier === "elementary") {
    // Multiples of 10 kg × {0.40, 0.50, 0.60} => exact integer displaced seawater kg!
    massKg = pickOne(rng, [50, 60, 70, 80]);
    targetSupportRatio = pickOne(rng, [0.4, 0.5, 0.6]);
  } else if (tier === "middle" && masteryScore < 50) {
    massKg = randStepped(rng, 50, 84, 2, 0);
    targetSupportRatio = pickOne(rng, [0.4, 0.45, 0.5, 0.55, 0.6]);
  } else {
    massKg = randInt(rng, 48, 88);
    targetSupportRatio = randStepped(rng, 0.4, 0.6, 0.02, 2);
  }

  const exactVol = solveMinimumBoardVolumeL(massKg, targetSupportRatio, rho);
  const exactAnswer = roundTo(exactVol, 2);
  const supportPct = Math.round(targetSupportRatio * 100);
  const displacedMassKg = roundTo(massKg * targetSupportRatio, 2);
  const volumeM3 = exactVol / 1000;
  const doubleVolL = roundTo(exactVol * 2, 1);
  const doublePct = supportPct * 2;
  const weightN = roundTo(massKg * g, 1);
  const buoyantN = roundTo(weightN * targetSupportRatio, 1);
  const withBoardMassL = roundTo(exactVol + 3.0 / 1.025, 2);

  const ratioStr = targetSupportRatio.toFixed(2);
  const dispStr =
    Math.abs(displacedMassKg - Math.round(displacedMassKg)) < 1e-6
      ? String(Math.round(displacedMassKg))
      : displacedMassKg.toFixed(1);
  const exactStr = exactAnswer.toFixed(2);
  const exact1Str = exactAnswer.toFixed(1);
  const freshL = displacedMassKg.toFixed(2);

  const tolerance = Math.max(0.55, roundTo(exactAnswer * 0.022, 2));
  const step = 0.05;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    10.0,
    2,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Every 1 Liter of foam inside a surfboard pushes up with about 1 kilogram of floating power—just like pushing a beach ball underwater!",
      prompt: `A ${massKg} kg surfer wants their surfboard to hold up ${supportPct}% of their body weight (${dispStr} kg of float!). Because salty ocean water pushes up slightly harder than freshwater, how many Liters of foam should we shape?`,
      formula: `${supportPct}% of ${massKg} kg = ${dispStr} kg  ⇒  Just under ${dispStr} Liters in salty water!`,
      steps: [
        {
          stepNumber: 1,
          title: "Salty Ocean Super-Float!",
          instruction:
            "Think about floating in the salty ocean compared to a freshwater swimming pool!",
          checkPrompt:
            "Why is it slightly EASIER to float in the salty ocean than in a freshwater swimming pool?",
          checkChoices: [
            {
              label: "Salt makes ocean water heavier (denser), so it pushes up harder!",
              isCorrect: true,
              explanation:
                "You nailed it! Salty water packs extra weight into every Liter (1.025 kg vs. 1.000 kg), giving your board extra upward bounce!"
            },
            {
              label: "Ocean waves hold you up even when the water is flat.",
              isCorrect: false,
              explanation:
                "Even in glassy flat ocean water, you still float higher because of dissolved salt!"
            },
            {
              label: "Surfboards puff up and get bigger in saltwater.",
              isCorrect: false,
              explanation:
                "The board stays the exact same size—it's the denser saltwater that pushes up harder!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Find ${supportPct}% of ${massKg}, Then Adjust for Salt`,
          instruction: `${supportPct}% of ${massKg} kg is ${dispStr} kg! Since salty water floats a tiny bit better, slide Board Volume just under ${dispStr} — right around ${exact1Str} L!`
        },
        {
          stepNumber: 3,
          title: "Paddle Out & Watch Buoyancy!",
          instruction:
            "Hit 🚀 SEND IT! Watch the cyan buoyancy arrow lift your custom-shaped shortboard as you paddle into the wave!"
        }
      ],
      workedSolution: `1) ${supportPct}% of the surfer's ${massKg} kg mass is ${dispStr} kg.\n2) Each Liter of seawater pushes up with 1.025 kg of float!\n3) ${dispStr} ÷ 1.025 = ${exactStr} Liters (just under ${dispStr} L)!`,
      toleranceMult: 2.2,
      tooLowCoach: `Board is sinking too deep! ${supportPct}% of ${massKg} is ${dispStr}, so shape closer to ${exact1Str} Liters!`,
      tooHighCoach: `That's too floaty! ${supportPct}% of ${massKg} is ${dispStr}, so trim volume back near ${exact1Str} Liters!`,
      successCoach: `Master shaper! Your shortboard floats ${supportPct}% of the surfer's weight!`
    },
    middle: {
      tier: "middle",
      conceptHook:
        "Archimedes' principle says buoyant lift equals the weight of seawater your board pushes aside—1 Liter of seawater weighs 1.025 kg!",
      prompt: `A ${massKg} kg surfer needs buoyant support equal to ${supportPct}% of their weight (${dispStr} kg of displaced seawater). Since seawater has density 1.025 kg/L, solve the board volume V in Liters!`,
      formula: `Target Displaced Mass = ${ratioStr} × ${massKg} kg = ${dispStr} kg,   V = ${dispStr} ÷ 1.025`,
      steps: [
        {
          stepNumber: 1,
          title: "Volume & Float Ratio",
          instruction:
            "See how board volume directly scales the percentage of your weight it floats.",
          checkPrompt: `If you shape a ${doubleVolL} L longboard (double the volume) for the same ${massKg} kg surfer, how much buoyant capacity does it provide?`,
          checkChoices: [
            {
              label: `Double the lift (${doublePct}% of body weight capacity) — floating them way higher!`,
              isCorrect: true,
              explanation:
                "Exactly! Double the displaced volume means double the buoyant force—which is why beginner longboards feel super floaty!"
            },
            {
              label: `Still ${supportPct}%, because the surfer's weight didn't change.`,
              isCorrect: false,
              explanation:
                "Buoyant force grows directly with board volume V, so doubling V doubles the buoyant capacity!"
            },
            {
              label: "Half as much, because bigger boards are harder to push.",
              isCorrect: false,
              explanation:
                "Bigger volume displaces more seawater and lifts MORE weight, not less."
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Divide ${dispStr} kg by 1.025 kg/L`,
          instruction: `Calculate ${dispStr} ÷ 1.025 and slide the Board Volume dial to your exact answer in Liters.`
        },
        {
          stepNumber: 3,
          title: "Send & Compare Force Arrows",
          instruction: `Hit 🚀 SEND IT! Watch the upward cyan Buoyancy arrow (F_B) equal ${supportPct}% of the downward red Gravity arrow (F_g)!`
        }
      ],
      workedSolution: `1) Target displaced seawater mass: ${ratioStr} × ${massKg} kg = ${dispStr} kg.\n2) Seawater density: 1025 kg/m³ = 1.025 kg/L.\n3) Volume: V = ${dispStr} / 1.025 = ${exactStr} L!`,
      toleranceMult: 1.4,
      tooLowCoach: `Under ${supportPct}% float! Divide ${dispStr} kg by 1.025 kg/L and add more foam volume.`,
      tooHighCoach: `More than ${supportPct}% float! Remember seawater is 1.025 kg/L, so V = ${dispStr} / 1.025 ≈ ${exactStr} L.`,
      successCoach: `Dialed board shape! Archimedes' principle hit ${supportPct}% buoyant support!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Setting Archimedes' buoyant force F_B = ρVg equal to a target fraction of weight f·mg cancels gravity g—meaning the same board floats the same fraction of you on Earth or Mars!",
      prompt: `Solve the minimum surfboard volume V (in Liters) needed for displaced seawater (ρ = 1025 kg/m³) to supply F_B = ${ratioStr}·F_g for a m = ${massKg} kg surfer.`,
      formula: `ρ·V_m³·g = ${ratioStr}·m·g  ⇒  V(L) = (${ratioStr}·m·1000) / ρ`,
      steps: [
        {
          stepNumber: 1,
          title: "Gravity Cancellation Check",
          instruction: `Look at both sides of ρ·V·g = ${ratioStr}·m·g before plugging in values.`,
          checkPrompt: `If you surfed a seawater ocean on Mars (g = 3.71 m/s²), how would the board volume needed for ${supportPct}% weight support change?`,
          checkChoices: [
            {
              label: `It wouldn't change at all (still ${exactStr} L) because g cancels on both sides!`,
              isCorrect: true,
              explanation:
                "Spot on! Both your weight and the weight of displaced seawater shrink by the exact same factor, so float percentage is gravity-independent!"
            },
            {
              label: "You'd need a 2.6× smaller board because you weigh less on Mars.",
              isCorrect: false,
              explanation:
                "You weigh less, but the displaced seawater weighs less by the exact same ratio!"
            },
            {
              label: "You'd need a 2.6× larger board because buoyancy is weaker.",
              isCorrect: false,
              explanation:
                "Buoyant force shrinks with g, and your body weight shrinks with g in lockstep!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve in m³ & Convert to Liters",
          instruction: `Compute V_m³ = (${ratioStr} × ${massKg}) / 1025, multiply by 1000 L/m³, and set the Board Volume slider.`
        },
        {
          stepNumber: 3,
          title: "Send & Inspect FBD Balance",
          instruction: `Hit 🚀 SEND IT! Verify F_B = ${buoyantN} N upward against F_g = ${weightN} N downward (exact ${supportPct}.0% support)!`
        }
      ],
      workedSolution: `1) Buoyancy equilibrium: ρ·V_m³·g = ${ratioStr}·m·g ⇒ V_m³ = (${ratioStr} × ${massKg}) / 1025 = ${volumeM3.toFixed(6)} m³.\n2) Convert cubic meters to Liters: V = ${volumeM3.toFixed(6)} × 1000 = ${exactStr} L.\n3) Check forces: F_B = 1025 × ${volumeM3.toFixed(5)} × 9.81 = ${buoyantN} N = ${supportPct}% of ${weightN} N.`,
      toleranceMult: 1.0,
      tooLowCoach: `Buoyant support is under ${supportPct}%! Check V = (${ratioStr} × ${massKg} × 1000) / 1025.`,
      tooHighCoach: `Above the ${supportPct}% minimum threshold! Verify (${ratioStr} × ${massKg} × 1000) / 1025 = ${exactStr} L.`,
      successCoach: `Exact Archimedes balance! ${buoyantN} N of buoyant lift verified!`
    },
    college: {
      tier: "college",
      conceptHook:
        "Hydrostatic buoyancy integrates pressure p = ρgz over the wetted hull (∮ −p dA = ρV_sub g k̂), and accounting for board mass m_b gives net payload support (ρV − m_b)g.",
      prompt: `Compute the exact displaced-volume threshold V (in Liters) for ${supportPct}% static buoyant support of a ${massKg} kg surfer in seawater (ρ = 1025 kg/m³), and account for real board-mass overhead.`,
      formula: "F_B = ∮(−p n̂)dA = ρ·V·g = f·m·g   ⇒   V(L) = 1000·f·m / ρ",
      steps: [
        {
          stepNumber: 1,
          title: "Board-Mass Overhead Correction",
          instruction:
            "Analyze how a non-zero surfboard mass modifies net payload buoyancy.",
          checkPrompt: `If the finished fiberglass board itself has mass m_b = 3.0 kg, how much extra volume ΔV is needed to preserve ${dispStr} kg net support for the surfer?`,
          checkChoices: [
            {
              label: `+2.93 L (ΔV = m_b / ρ = 3.0 / 1.025), bringing total volume to ~${withBoardMassL} L`,
              isCorrect: true,
              explanation: `Exactly! Net payload lift is (ρV − m_b)g = ${ratioStr}·m·g ⇒ V = (${ratioStr}·m + m_b)/ρ = ${withBoardMassL} L.`
            },
            {
              label: "+3.00 L in seawater, independent of fluid density",
              isCorrect: false,
              explanation:
                "3.00 L applies to freshwater (1000 kg/m³); denser seawater needs 3.0 / 1.025 = 2.93 L."
            },
            {
              label: "Zero extra volume, because the foam is sealed in fiberglass",
              isCorrect: false,
              explanation:
                "Gravity still pulls down on the board's 3.0 kg mass, consuming 29.4 N of its own buoyant lift."
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve Exact Idealized Threshold",
          instruction: `Evaluate V = (${ratioStr} × ${massKg} × 1000) / 1025 to 0.05 L precision and set the slider inside the narrow AP-C band.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit Hydrostatic + Drag Vectors",
          instruction:
            "Hit 🚀 SEND IT! Inspect live hydrostatic buoyancy, paddle thrust, and quadratic hull drag in SwellLab."
        }
      ],
      workedSolution: `1) By Gauss's divergence theorem on hydrostatic pressure: F_B = ∬(−ρgz)n̂ dA = ρV_sub g k̂.\n2) Idealized ${supportPct}% support: V = 1000 × (${ratioStr} × ${massKg}) / 1025 = ${exactVol.toFixed(4)} L (${exactStr} L).\n3) Freshwater comparison (ρ = 1000 kg/m³) requires ${freshL} L (+2.5%), and a 3.0 kg board adds +2.93 L (${withBoardMassL} L).`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Check (${ratioStr} × ${massKg} × 1000) / 1025 = ${exactStr} L.`,
      tooHighCoach: `Above tight AP-C tolerance. Re-verify V = 1000 · (${ratioStr} · ${massKg}) / 1025 = ${exactStr} L.`,
      successCoach: `Precision hydrostatics! ${exactStr} L exact displacement verified!`
    }
  };

  return {
    id: "surf-buoyancy-catch",
    ...slugs,
    sport: "surf",
    tier: "High School",
    title: "Shaping Room Buoyancy",
    prompt: `A ${massKg} kg surfer wants a shortboard whose displaced seawater (ρ = 1025 kg/m³) provides at least ${supportPct}% of their body weight in buoyant support (F_B = ${ratioStr}·F_g). What minimum board volume (in Liters) must you shape?`,
    variableLabel: "Board Volume (V)",
    unit: "L",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: `F_B = ρ·V·g = ${ratioStr}·m·g  ⇒  V(L) = (${ratioStr}·m·1000) / ρ`,
    mathLibStory: buildSurfBuoyancyCatchStory(seed, massKg, supportPct),
    equationTemplate:
      tier === "elementary" || tier === "middle"
        ? `${dispStr} ÷ 1.025 = ?`
        : `(${ratioStr} × ${massKg} × 1000) ÷ 1025 = ?`,
    hints: [
      `Step 1: Gravity g cancels on both sides of ρ · V_m³ · g = ${ratioStr} · m · g!`,
      `Step 2: Solve volume in cubic meters: V_m³ = (${ratioStr} × ${massKg}) / 1025 ≈ ${volumeM3.toFixed(5)} m³.`,
      `Step 3: Convert to Liters (1 m³ = 1000 L): V ≈ ${exactStr} L.`
    ],
    params: {
      massKg,
      targetSupportRatio,
      seawaterDensityKgM3: rho
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "L"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "L", guidedByTier)
  };
}

function generateDynamicBikeCanyonDrop(
  tier: LearningTier,
  masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const g = STANDARD_GRAVITY_MS2;
  const massKg = 88;
  const slugs = CHALLENGE_CONTRACT_SLUGS["bike-canyon-drop"];

  let dropM: number;
  let gapM: number;
  let catchSlopeDeg: number;

  if (tier === "elementary") {
    // Clean cliff drops with super-friendly air times:
    // 5.0 m => ~1.0 s; 8.0 m => ~1.28 s; 11.0 m => ~1.5 s
    const presets: readonly { dropM: number; gapM: number }[] = [
      { dropM: 5.0, gapM: 7.0 },
      { dropM: 5.0, gapM: 8.0 },
      { dropM: 5.0, gapM: 9.0 },
      { dropM: 5.0, gapM: 10.0 },
      { dropM: 8.0, gapM: 8.0 },
      { dropM: 8.0, gapM: 10.0 },
      { dropM: 8.0, gapM: 12.5 },
      { dropM: 8.0, gapM: 15.0 },
      { dropM: 11.0, gapM: 9.0 },
      { dropM: 11.0, gapM: 10.5 },
      { dropM: 11.0, gapM: 12.0 },
      { dropM: 11.0, gapM: 13.5 },
      { dropM: 11.0, gapM: 15.0 }
    ];
    const picked = pickOne(rng, presets);
    dropM = picked.dropM;
    gapM = picked.gapM;
    catchSlopeDeg = randInt(rng, 32, 38);
  } else if (tier === "middle" && masteryScore < 50) {
    dropM = randStepped(rng, 5.5, 10.5, 0.5, 1);
    const maxSafeGap = Math.min(14.5, roundTo(dropM * 2.1, 1));
    gapM = randStepped(rng, 7.0, Math.max(7.5, maxSafeGap), 0.5, 1);
    catchSlopeDeg = randInt(rng, 32, 38);
  } else {
    dropM = randStepped(rng, 5.0, 12.0, 0.5, 1);
    const maxSafeGap = Math.min(15.5, roundTo(dropM * 2.15, 1));
    gapM = randStepped(rng, 7.0, Math.max(7.5, maxSafeGap), 0.5, 1);
    catchSlopeDeg = randInt(rng, 32, 38);
  }

  const sol = solveBikeCanyonDrop(dropM, gapM, g);
  const exactAnswer = roundTo(sol.minRollOffSpeedMs, 2);
  const fallTime = sol.fallTimeSec;
  const twoDrop = roundTo(2 * dropM, 1);
  const impactVy = sol.impactVerticalSpeedMs;
  const impactSpeed = sol.impactSpeedMs;
  const impactAngleDeg = (Math.atan2(impactVy, sol.minRollOffSpeedMs) * 180) / Math.PI;
  const relAngleDeg = Math.max(1, impactAngleDeg - catchSlopeDeg);
  const vNormal = impactSpeed * Math.sin((relAngleDeg * Math.PI) / 180);
  const vTangent = impactSpeed * Math.cos((relAngleDeg * Math.PI) / 180);
  const deltaPE_kJ = (massKg * g * dropM) / 1000;
  const normalEnergy_kJ = (0.5 * massKg * vNormal * vNormal) / 1000;
  const energyCutPct = Math.round((1 - normalEnergy_kJ / deltaPE_kJ) * 100);
  const slowTestSpeed = Math.max(3, Math.floor(exactAnswer * 0.62));
  const slowTestDist = slowTestSpeed * fallTime;

  const dropStr = dropM.toFixed(1);
  const gapStr = gapM.toFixed(1);
  const t2 = fallTime.toFixed(2);
  const t3 = fallTime.toFixed(3);
  const t4 = fallTime.toFixed(4);
  const exactStr = exactAnswer.toFixed(2);
  const exact1Str = exactAnswer.toFixed(1);
  const vyStr = impactVy.toFixed(2);
  const impStr = impactSpeed.toFixed(2);
  const phiStr = impactAngleDeg.toFixed(1);
  const relStr = relAngleDeg.toFixed(1);
  const vNormStr = vNormal.toFixed(2);
  const peStr = deltaPE_kJ.toFixed(2);
  const normEStr = normalEnergy_kJ.toFixed(2);

  const tolerance = Math.max(0.38, roundTo(exactAnswer * 0.06, 2));
  const step = 0.1;
  const { min, max, defaultGuess } = computeDynamicBoundsAndGuess(
    exactAnswer,
    tolerance,
    step,
    2.0,
    1,
    rng
  );

  const guidedByTier: Readonly<Record<LearningTier, TierCurriculum>> = {
    elementary: {
      tier: "elementary",
      conceptHook:
        "Rolling off a high cliff gives you more hang time in the air—so you just need enough forward speed to sail across the whole canyon before reaching the dirt landing ramp!",
      prompt: `You roll flat off a ${dropStr}-meter desert cliff deck over a ${gapStr}-meter canyon gap! Dropping ${dropStr} meters gives you about ${t2} seconds in the air. How fast must you roll to cover ${gapStr} meters in ~${t2} seconds?`,
      formula: `Speed = Canyon Gap ÷ Air Time   (${gapStr} m ÷ ${t2} s)`,
      steps: [
        {
          stepNumber: 1,
          title: "Predict the Canyon Flight!",
          instruction:
            "Before touching the slider, picture what happens when a mountain biker rolls off the Rampage cliff deck!",
          checkPrompt: `If you roll off the canyon deck TOO SLOWLY (only ${slowTestSpeed} m/s), where does your mountain bike go?`,
          checkChoices: [
            {
              label: `You come up short and crash before reaching the ${gapStr} m landing ramp!`,
              isCorrect: true,
              explanation: `Exactly! At ${slowTestSpeed} m/s for ${t2} seconds you only travel about ${slowTestDist.toFixed(1)} meters — short of the ${gapStr}-meter canyon gap!`
            },
            {
              label: "You float across slowly and land softly on the ramp.",
              isCorrect: false,
              explanation: `Gravity doesn't wait for slow bikes! You still drop ${dropStr} meters in ${t2} seconds.`
            },
            {
              label: "You fly way past the landing slope.",
              isCorrect: false,
              explanation:
                "Rolling too slowly makes you come up short—going too fast makes you overshoot!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Estimate ${gapStr} ÷ ${t2}`,
          instruction: `Divide ${gapStr} meters by ${t2} seconds to get ~${exact1Str} m/s — slide Roll-Off Speed right near ${exact1Str} m/s!`
        },
        {
          stepNumber: 3,
          title: "Send the Rampage Canyon Drop!",
          instruction: `Hit 🚀 SEND IT! Watch your freeride MTB soar across the red-rock canyon and stomp the steep ${catchSlopeDeg}° dirt catch-slope!`
        }
      ],
      workedSolution: `1) Falling ${dropStr} meters takes about ${t2} seconds (exact: ${t3} s).\n2) Divide canyon gap by air time: ${gapStr} ÷ ${t2} ≈ ${exact1Str} m/s.\n3) Exact roll-off speed: ${exactStr} m/s!`,
      toleranceMult: 2.2,
      tooLowCoach: `Cased the canyon gap! Divide ${gapStr} ÷ ${t2} and roll faster near ${exact1Str} m/s!`,
      tooHighCoach: `Whoa, overshot into the canyon floor! Dial speed back near ${exact1Str} m/s (${gapStr} ÷ ${t2}).`,
      successCoach: `Rampage legend! You cleared the ${gapStr}-meter canyon right onto the dirt catch-slope!`
    },
    middle: {
      tier: "middle",
      conceptHook: `Horizontal launch speed never changes fall time—so air time comes purely from the ${dropStr} m cliff height, and gap clearance is simply \`v₀ × t\`!`,
      prompt: `You roll horizontally (0°) off a ${dropStr} m Red Bull Rampage cliff deck over a ${gapStr} m canyon gap (g = 9.81 m/s²). Fall time is t = √(2×${dropStr}/9.81) ≈ ${t3} s. Solve v₀ = Δz / t!`,
      formula: `t = √(2·Δy / g) ≈ ${t3} s,   v₀ = Δz / t`,
      steps: [
        {
          stepNumber: 1,
          title: "Why Steep Catch-Slopes Save Your Suspension",
          instruction:
            "Think about how Rampage trail builders shape the landing ramp across the canyon.",
          checkPrompt: `Why do trail builders shape the landing into a steep ${catchSlopeDeg}° downhill dirt slope instead of flat ground?`,
          checkChoices: [
            {
              label:
                "Matching the bike's downward flight angle softens the suspension impact!",
              isCorrect: true,
              explanation:
                "Spot on! Landing on a slope that matches your downward dive lets your tires roll forward smoothly instead of slamming straight into flat dirt!"
            },
            {
              label: "A steeper landing makes the canyon gap shorter.",
              isCorrect: false,
              explanation: `The canyon gap to the lip is still ${gapStr} m—the slope is all about absorbing impact smoothly!`
            },
            {
              label: "Flat ground makes gravity pull harder.",
              isCorrect: false,
              explanation:
                "Gravity is always 9.81 m/s²—the slope just redirects your momentum along the trail!"
            }
          ]
        },
        {
          stepNumber: 2,
          title: `Calculate v₀ = ${gapStr} ÷ ${t3}`,
          instruction: `Divide the ${gapStr} m canyon gap by the ${t3} s fall time, then slide Roll-Off Speed to your answer.`
        },
        {
          stepNumber: 3,
          title: "Send & Watch Velocity Vectors",
          instruction:
            "Hit 🚀 SEND IT! Watch your mountain bike fly across the canyon and check your downward vs. forward speed at touchdown!"
        }
      ],
      workedSolution: `1) Find air time from the ${dropStr} m drop: t = √(2 × ${dropStr} / 9.81) = √(${(twoDrop / g).toFixed(3)}) = ${t3} s.\n2) Divide gap distance by air time: v₀ = ${gapStr} m / ${t3} s = ${exactStr} m/s.\n3) Check: ${exactStr} m/s × ${t3} s = ${gapStr} m right onto the catch-slope lip!`,
      toleranceMult: 1.4,
      tooLowCoach: `Came up short of the canyon lip! Divide ${gapStr} m by ${t3} s and boost your roll-off speed.`,
      tooHighCoach: `Overshot past the catch-slope sweet spot! Re-check ${gapStr} ÷ ${t3} ≈ ${exactStr} m/s.`,
      successCoach: `Clean canyon clearance! Your v = d / t calculation stomped the ${catchSlopeDeg}° transition!`
    },
    high: {
      tier: "high",
      conceptHook:
        "Rolling horizontally off a cliff (θ₀ = 0°) decouples vertical free-fall Δy = ½gt² from constant horizontal velocity v₀, giving v₀ = Δz√(g / 2Δy) and impact speed √(v₀² + 2gΔy).",
      prompt: `Solve the exact minimum horizontal roll-off speed v₀ (0° lip) to clear a Δz = ${gapStr} m canyon gap from a Δy = ${dropStr} m Rampage cliff deck (g = 9.81 m/s², neglecting drag).`,
      formula: "t = √(2Δy / g),   v₀ = Δz / t = Δz·√(g / 2Δy)",
      steps: [
        {
          stepNumber: 1,
          title: "Vertical Impact Velocity Check",
          instruction: `Compute how fast gravity accelerates you downward during the ${dropStr} m cliff drop.`,
          checkPrompt: `At touchdown after falling ${dropStr} m from a ${exactStr} m/s horizontal roll-off, what is your downward vertical speed v_y?`,
          checkChoices: [
            {
              label: `${vyStr} m/s downward (from v_y = √(2gΔy))!`,
              isCorrect: true,
              explanation: `Exactly! v_y = g·t = √(2 × 9.81 × ${dropStr}) = ${vyStr} m/s, giving a ${phiStr}° downward impact trajectory and ${impStr} m/s total speed!`
            },
            {
              label: `${exactStr} m/s downward, matching the horizontal launch speed`,
              isCorrect: false,
              explanation: `Vertical speed grows purely with gravity (√(2gΔy) = ${vyStr} m/s) regardless of v₀.`
            },
            {
              label: "Zero, because you rolled off horizontally at 0°",
              isCorrect: false,
              explanation: `v_y starts at 0 at the lip, but ${t2} s of free-fall accelerates it to ${vyStr} m/s downward!`
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Solve v₀ = Δz·√(g / 2Δy)",
          instruction: `Compute t = √(${twoDrop.toFixed(1)} / 9.81) = ${t3} s and v₀ = ${gapStr} / ${t3}, then dial your Roll-Off Speed slider.`
        },
        {
          stepNumber: 3,
          title: "Send & Verify Impact Speed",
          instruction: `Hit 🚀 SEND IT! Watch your bike clear ${gapStr} m and verify the live energy transfer (ΔPE = ${peStr} kJ) and ${impStr} m/s touchdown speed!`
        }
      ],
      workedSolution: `1) Free-fall time: t = √(2 × ${dropStr} / 9.81) = √${(twoDrop / g).toFixed(4)} = ${t4} s.\n2) Horizontal clearance speed: v₀ = Δz / t = ${gapStr} / ${t4} = ${exactStr} m/s.\n3) Impact kinematics: v_y = −g·t = −${vyStr} m/s, total impact speed v = √(${exactStr}² + ${vyStr}²) = ${impStr} m/s at ${phiStr}° below horizontal (only ${relStr}° into the ${catchSlopeDeg}° catch-slope!).`,
      toleranceMult: 1.0,
      tooLowCoach: `Short of the ${gapStr} m canyon lip! Recompute t = √(${twoDrop.toFixed(1)} / 9.81) and v₀ = ${gapStr} / t.`,
      tooHighCoach: `Overshot the exact minimum speed! Verify ${gapStr} × √(9.81 / ${twoDrop.toFixed(1)}) = ${exactStr} m/s.`,
      successCoach:
        "Stomped! Exact horizontal projectile solution cleared the Rampage canyon!"
    },
    college: {
      tier: "college",
      conceptHook: `Exact horizontal clearance solves v₀ = Δz√(g/2Δy), while the ${catchSlopeDeg}° catch-slope cuts normal suspension impulse J_⊥ = m·v·sin(φ − θ_slope) dramatically compared to a flat landing.`,
      prompt: `Compute the exact vacuum roll-off speed v₀ for the ${dropStr} m drop / ${gapStr} m canyon gap (g = 9.81 m/s²), and analyze normal suspension impact into the ${catchSlopeDeg}° catch-slope and desert air drag.`,
      formula: `v₀ = Δz·√(g / 2Δy),   v_⊥ = v_imp·sin(atan2(√(2gΔy), v₀) − ${catchSlopeDeg}°)`,
      steps: [
        {
          stepNumber: 1,
          title: "Normal Suspension Impact Decomposition",
          instruction: `Project the touchdown velocity vector onto the normal of the ${catchSlopeDeg}° catch-slope.`,
          checkPrompt: `Your ${massKg} kg bike+rider touches down on the ${catchSlopeDeg}° catch-slope at ${impStr} m/s directed ${phiStr}° below horizontal. What normal velocity v_⊥ must the suspension absorb?`,
          checkChoices: [
            {
              label: `${impStr} × sin(${phiStr}° − ${catchSlopeDeg}°) ≈ ${vNormStr} m/s — cutting normal impact energy by ~${energyCutPct}% vs. flat!`,
              isCorrect: true,
              explanation: `Exactly! The relative angle is only ${relStr}°, shrinking normal impact energy ½mv_⊥² from ${peStr} kJ (flat) down to ${normEStr} kJ!`
            },
            {
              label: `${impStr} × cos(${catchSlopeDeg}°) ≈ ${(impactSpeed * Math.cos((catchSlopeDeg * Math.PI) / 180)).toFixed(2)} m/s`,
              isCorrect: false,
              explanation: `You must take the sine of the angle BETWEEN the velocity vector (${phiStr}°) and the slope tangent (${catchSlopeDeg}°), i.e., sin(${relStr}°).`
            },
            {
              label: `Full ${impStr} m/s, because total speed doesn't depend on landing slope`,
              isCorrect: false,
              explanation: `The tangent component (${vTangent.toFixed(1)} m/s) rolls cleanly down the trail—only the normal component compresses the suspension!`
            }
          ]
        },
        {
          stepNumber: 2,
          title: "Precision Analytical Evaluation",
          instruction: `Compute v₀ = ${gapStr} × √(9.81 / ${twoDrop.toFixed(1)}) to 0.01 m/s and set the slider squarely inside the tight AP-C tolerance band.`
        },
        {
          stepNumber: 3,
          title: "Send & Audit 120 Hz Canyon Dynamics",
          instruction: `Hit 🚀 SEND IT! Inspect full 3D force vectors, energy budget (ΔPE = ${peStr} kJ), and aerodynamic drag loss across the canyon.`
        }
      ],
      workedSolution: `1) Exact vacuum solution: t = √(${twoDrop.toFixed(1)} / 9.81) = ${t4} s ⇒ v₀ = ${gapStr} / ${t4} = ${exactStr} m/s.\n2) Touchdown velocity: v_x = ${exactStr} m/s, v_y = −${vyStr} m/s ⇒ |v| = ${impStr} m/s at φ = ${phiStr}° below horizontal.\n3) Catch-slope normal impact: v_⊥ = ${impStr}·sin(${phiStr}° − ${catchSlopeDeg}°) = ${vNormStr} m/s (cutting normal energy from ${peStr} kJ to ${normEStr} kJ!).`,
      toleranceMult: 0.65,
      tooLowCoach: `Below tight AP-C tolerance. Verify ${gapStr} × √(9.81 / ${twoDrop.toFixed(1)}) = ${exactStr} m/s.`,
      tooHighCoach: `Above tight AP-C tolerance. Re-check v₀ = ${gapStr} / ${t4} = ${exactStr} m/s.`,
      successCoach:
        "Precision canyon drop! Analytical vacuum speed verified within AP-C tolerance!"
    }
  };

  return {
    id: "bike-canyon-drop",
    ...slugs,
    sport: "bike",
    tier: "Middle School",
    title: "Rampage Canyon Drop",
    prompt: `You're rolling horizontally (0°) off a ${dropStr} m Red Bull Rampage wooden cliff deck over a ${gapStr} m desert canyon gap onto a steep ${catchSlopeDeg}° catch-slope (g = 9.81 m/s²). Calculate the minimum horizontal roll-off speed v₀ needed to clear the canyon lip!`,
    variableLabel: "Roll-Off Speed (v₀)",
    unit: "m/s",
    min,
    max,
    step,
    defaultGuess,
    exactAnswer,
    tolerance,
    formulaDisplay: "t = √(2Δy / g),   v₀ = Δz / t",
    mathLibStory: buildBikeCanyonDropStory(seed, dropStr, gapStr, catchSlopeDeg),
    equationTemplate:
      tier === "elementary"
        ? `${gapStr} ÷ ${t2} = ?`
        : isSwappedUnknownSeed(seed)
          ? `${gapStr} = ? × ${t3}`
          : `${gapStr} ÷ ${t3} = ?`,
    hints: [
      `Step 1: Find the free-fall time from the ${dropStr} m cliff deck: t = √(2 × ${dropStr} / 9.81).`,
      `Step 2: Fall time is t ≈ ${t3} s while horizontal speed stays constant.`,
      `Step 3: Divide the ${gapStr} m canyon gap by fall time: v₀ = ${gapStr} / ${t3} ≈ ${exactStr} m/s.`
    ],
    params: {
      dropM,
      gapM,
      massKg,
      catchSlopeDeg,
      gravityMs2: g
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, tolerance, "m/s"),
    evaluateForTier: createTierEvaluator(exactAnswer, tolerance, "m/s", guidedByTier)
  };
}

/**
 * Dynamic parametric generator for `"bike-fraction-bridge"` across all 4 tiers.
 */
function generateDynamicBikeFractionBridge(
  tier: LearningTier,
  _masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const slugs = CHALLENGE_CONTRACT_SLUGS["bike-fraction-bridge"];
  const bridgeLengthM = pickOne(rng, [8.0, 10.0, 12.0, 14.0, 16.0]);

  let denominator: number;
  let existingNum: number;
  let targetNum: number;
  let helperFracANum: number;
  let helperFracADen: number;
  let helperFracBNum: number;
  let helperFracBDen: number;
  let modeCode: number;
  let equationTemplate: string;
  let formulaDisplay: string;
  let prompt: string;
  let hints: readonly string[];

  if (tier === "elementary") {
    modeCode = 0;
    denominator = pickOne(rng, [4, 6, 8]);
    existingNum = randInt(rng, 1, denominator - 1);
    targetNum = denominator;
    helperFracANum = existingNum;
    helperFracADen = denominator;
    helperFracBNum = 0;
    helperFracBDen = denominator;
    const missing = targetNum - existingNum;
    equationTemplate = `${existingNum}/${denominator} + ?/${denominator} = ${denominator}/${denominator}`;
    formulaDisplay = `existing/d + ?/d = target/d   ⇒   ? = ${denominator} − ${existingNum}`;
    prompt = `A ${bridgeLengthM.toFixed(1)} m canyon bike bridge is split into ${denominator} equal plank slots, and ${existingNum}/${denominator} of the bridge is already built. Solve ${equationTemplate} to find how many 1/${denominator} planks finish 1 whole bridge!`;
    hints = [
      `Step 1: One complete canyon bridge divided into ${denominator} equal slots equals ${denominator}/${denominator}.`,
      `Step 2: ${existingNum}/${denominator} of the bridge is already bolted in place.`,
      `Step 3: Subtract numerators: ${denominator} − ${existingNum} = ${missing} missing planks (${missing}/${denominator})!`
    ];
  } else if (tier === "middle") {
    const useEquivalent = ((Math.floor(seed) % 2) + 2) % 2 === 0;
    if (useEquivalent) {
      modeCode = 1;
      const equivPresets: readonly { a: number; b: number; denom: number }[] = [
        { a: 1, b: 2, denom: 8 },
        { a: 1, b: 2, denom: 10 },
        { a: 1, b: 2, denom: 12 },
        { a: 1, b: 3, denom: 6 },
        { a: 2, b: 3, denom: 6 },
        { a: 1, b: 3, denom: 12 },
        { a: 2, b: 3, denom: 12 },
        { a: 1, b: 4, denom: 8 },
        { a: 3, b: 4, denom: 8 },
        { a: 3, b: 4, denom: 12 },
        { a: 1, b: 5, denom: 10 },
        { a: 2, b: 5, denom: 10 },
        { a: 3, b: 5, denom: 10 },
        { a: 4, b: 5, denom: 10 },
        { a: 5, b: 6, denom: 12 }
      ];
      const picked = pickOne(rng, equivPresets);
      denominator = picked.denom;
      existingNum = 0;
      targetNum = Math.round((picked.a * denominator) / picked.b);
      helperFracANum = picked.a;
      helperFracADen = picked.b;
      helperFracBNum = 0;
      helperFracBDen = denominator;
      const mult = Math.round(denominator / picked.b);
      equationTemplate = `${picked.a}/${picked.b} = ?/${denominator}`;
      formulaDisplay = `a/b = ?/d   ⇒   ? = a × (d ÷ b)`;
      prompt = `A glowing guide beam marks ${picked.a}/${picked.b} of a ${bridgeLengthM.toFixed(1)} m canyon bridge. Solve the equivalent fraction ${equationTemplate} to snap in the exact count of 1/${denominator} planks!`;
      hints = [
        `Step 1: Find the scale factor between denominators: ${denominator} ÷ ${picked.b} = ${mult}.`,
        `Step 2: Multiply the numerator by the same factor ${mult}: ${picked.a} × ${mult}.`,
        `Step 3: Exact equivalent fraction: ${targetNum}/${denominator} (${targetNum} planks)!`
      ];
    } else {
      modeCode = 2;
      const unlikePresets: readonly {
        a: number;
        b: number;
        c: number;
        d: number;
        denom: number;
      }[] = [
        { a: 1, b: 2, c: 1, d: 4, denom: 8 },
        { a: 1, b: 4, c: 1, d: 8, denom: 8 },
        { a: 1, b: 2, c: 1, d: 8, denom: 8 },
        { a: 1, b: 4, c: 3, d: 8, denom: 8 },
        { a: 1, b: 2, c: 1, d: 5, denom: 10 },
        { a: 1, b: 5, c: 3, d: 10, denom: 10 },
        { a: 2, b: 5, c: 1, d: 10, denom: 10 },
        { a: 1, b: 3, c: 1, d: 4, denom: 12 },
        { a: 1, b: 2, c: 1, d: 3, denom: 12 },
        { a: 1, b: 2, c: 1, d: 6, denom: 12 },
        { a: 1, b: 4, c: 1, d: 6, denom: 12 },
        { a: 2, b: 3, c: 1, d: 4, denom: 12 },
        { a: 1, b: 3, c: 1, d: 6, denom: 12 }
      ];
      const picked = pickOne(rng, unlikePresets);
      denominator = picked.denom;
      const partA = Math.round((picked.a * denominator) / picked.b);
      const partB = Math.round((picked.c * denominator) / picked.d);
      existingNum = partA + partB;
      targetNum = denominator;
      helperFracANum = picked.a;
      helperFracADen = picked.b;
      helperFracBNum = picked.c;
      helperFracBDen = picked.d;
      const missing = targetNum - existingNum;
      equationTemplate = `${picked.a}/${picked.b} + ${picked.c}/${picked.d} + ?/${denominator} = 1`;
      formulaDisplay = `a/b + c/d + ?/N = 1   ⇒   convert both beams to /${denominator}`;
      prompt = `Two helper beams (${picked.a}/${picked.b} and ${picked.c}/${picked.d}) already span part of a ${bridgeLengthM.toFixed(1)} m canyon bridge. Solve ${equationTemplate} to find how many 1/${denominator} planks complete 1 whole!`;
      hints = [
        `Step 1: Convert both beams to denominator ${denominator}: ${picked.a}/${picked.b} = ${partA}/${denominator} and ${picked.c}/${picked.d} = ${partB}/${denominator}.`,
        `Step 2: Add existing planks: ${partA}/${denominator} + ${partB}/${denominator} = ${existingNum}/${denominator}.`,
        `Step 3: Subtract from 1 whole (${denominator}/${denominator}): ${denominator} − ${existingNum} = ${missing} planks!`
      ];
    }
  } else if (tier === "high") {
    modeCode = 1;
    const slopePresets: readonly { a: number; b: number; denom: number }[] = [
      { a: 3, b: 4, denom: 16 },
      { a: 1, b: 4, denom: 16 },
      { a: 5, b: 8, denom: 16 },
      { a: 7, b: 8, denom: 16 },
      { a: 5, b: 6, denom: 18 },
      { a: 2, b: 3, denom: 18 },
      { a: 1, b: 3, denom: 18 },
      { a: 4, b: 9, denom: 18 },
      { a: 7, b: 9, denom: 18 },
      { a: 3, b: 5, denom: 20 },
      { a: 4, b: 5, denom: 20 },
      { a: 3, b: 4, denom: 20 },
      { a: 7, b: 10, denom: 20 },
      { a: 5, b: 6, denom: 12 },
      { a: 3, b: 4, denom: 12 }
    ];
    const picked = pickOne(rng, slopePresets);
    denominator = picked.denom;
    existingNum = 0;
    targetNum = Math.round((picked.a * denominator) / picked.b);
    helperFracANum = picked.a;
    helperFracADen = picked.b;
    helperFracBNum = 0;
    helperFracBDen = denominator;
    equationTemplate = `${picked.a}/${picked.b} = ?/${denominator}`;
    formulaDisplay = `rise/run = ${picked.a}/${picked.b} = ?/${denominator}   ⇒   ? = (${picked.a}·${denominator}) / ${picked.b}`;
    prompt = `An alpine canyon ramp requires an exact rise/run slope ratio of ${picked.a}/${picked.b} built on a ${denominator}-slot modular frame (${bridgeLengthM.toFixed(1)} m span). Solve ${equationTemplate} for the exact plank count!`;
    hints = [
      `Step 1: Set up the proportion ${picked.a}/${picked.b} = ?/${denominator}.`,
      `Step 2: Cross-multiply: ${picked.b} · ? = ${picked.a} × ${denominator} = ${picked.a * denominator}.`,
      `Step 3: Divide by ${picked.b}: ? = ${targetNum} (${targetNum}/${denominator})!`
    ];
  } else {
    modeCode = 3;
    const compoundPresets: readonly {
      a: number;
      b: number;
      c: number;
      d: number;
      denom: number;
    }[] = [
      { a: 3, b: 4, c: 2, d: 3, denom: 12 },
      { a: 2, b: 3, c: 1, d: 4, denom: 12 },
      { a: 3, b: 4, c: 1, d: 3, denom: 12 },
      { a: 5, b: 6, c: 1, d: 2, denom: 12 },
      { a: 5, b: 6, c: 3, d: 5, denom: 12 },
      { a: 3, b: 4, c: 3, d: 4, denom: 16 },
      { a: 3, b: 4, c: 1, d: 2, denom: 16 },
      { a: 5, b: 8, c: 1, d: 2, denom: 16 },
      { a: 7, b: 8, c: 1, d: 2, denom: 16 },
      { a: 2, b: 3, c: 5, d: 6, denom: 18 },
      { a: 5, b: 6, c: 1, d: 3, denom: 18 },
      { a: 4, b: 5, c: 3, d: 4, denom: 20 },
      { a: 3, b: 5, c: 3, d: 4, denom: 20 },
      { a: 3, b: 4, c: 2, d: 5, denom: 20 },
      { a: 7, b: 10, c: 1, d: 2, denom: 20 }
    ];
    const picked = pickOne(rng, compoundPresets);
    denominator = picked.denom;
    existingNum = 0;
    targetNum = Math.round(
      (picked.a * picked.c * denominator) / (picked.b * picked.d)
    );
    helperFracANum = picked.a;
    helperFracADen = picked.b;
    helperFracBNum = picked.c;
    helperFracBDen = picked.d;
    equationTemplate = `(${picked.a}/${picked.b}) × (${picked.c}/${picked.d}) = ?/${denominator}`;
    formulaDisplay = `(a/b) × (c/d) = (a·c)/(b·d) = ?/${denominator}`;
    prompt = `A two-stage MTB torque hoist applies compound fractional reduction (${picked.a}/${picked.b}) × (${picked.c}/${picked.d}) across a ${denominator}-slot canyon bridge (${bridgeLengthM.toFixed(1)} m). Solve ${equationTemplate}!`;
    hints = [
      `Step 1: Multiply numerators and denominators: (${picked.a}×${picked.c}) / (${picked.b}×${picked.d}) = ${picked.a * picked.c}/${picked.b * picked.d}.`,
      `Step 2: Project onto denominator ${denominator}: (${picked.a * picked.c} × ${denominator}) ÷ ${picked.b * picked.d}.`,
      `Step 3: Exact plank numerator: ${targetNum}/${denominator}!`
    ];
  }

  const sol = solveFractionBridge(denominator, existingNum, targetNum);
  const exactAnswer = sol.missingPlanks;
  const unit = `/ ${denominator}`;

  let defaultGuess = exactAnswer >= 3 ? exactAnswer - 2 : exactAnswer + 2;
  defaultGuess = clamp(defaultGuess, 1, denominator - 1);
  if (defaultGuess === exactAnswer) {
    defaultGuess = exactAnswer > 1 ? exactAnswer - 1 : exactAnswer + 1;
  }

  const guidedByTier = buildFractionBridgeGuided({
    denominator,
    existingNum,
    targetNum,
    exactAnswer,
    bridgeLengthM,
    helperFracANum,
    helperFracADen,
    helperFracBNum,
    helperFracBDen,
    modeCode,
    equationTemplate
  });

  return {
    id: "bike-fraction-bridge",
    ...slugs,
    sport: "bike",
    tier: "Middle School",
    title: "Fraction Canyon Bridge",
    prompt,
    variableLabel: "Missing Planks (Numerator)",
    unit,
    min: 0,
    max: denominator,
    step: 1,
    defaultGuess,
    exactAnswer,
    tolerance: 0,
    formulaDisplay,
    mathLibStory: buildBikeFractionBridgeStory(
      seed,
      modeCode,
      denominator,
      existingNum,
      bridgeLengthM,
      helperFracANum,
      helperFracADen,
      helperFracBNum,
      helperFracBDen
    ),
    answerDenominator: denominator,
    equationTemplate,
    hints,
    params: {
      denominator,
      existingNum,
      targetNum,
      bridgeLengthM,
      helperFracANum,
      helperFracADen,
      helperFracBNum,
      helperFracBDen,
      modeCode
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, 0, unit),
    evaluateForTier: createTierEvaluator(exactAnswer, 0, unit, guidedByTier)
  };
}

/**
 * Dynamic parametric generator for `"snow-algebra-gondola"` across all 4 tiers.
 */
function generateDynamicSnowAlgebraGondola(
  tier: LearningTier,
  _masteryScore: number,
  rng: () => number,
  seed: number
): ChallengeSpec {
  const slugs = CHALLENGE_CONTRACT_SLUGS["snow-algebra-gondola"];

  let leftCoeffA: number;
  let leftConstB: number;
  let rightCoeffC: number;
  let rightConstD: number;
  let exactX: number;
  let equationTemplate: string;
  let algebraEq: string;
  let distributiveNote: string | undefined;

  if (tier === "elementary") {
    leftCoeffA = 1;
    rightCoeffC = 0;
    exactX = randInt(rng, 2, 12);
    leftConstB = randInt(rng, 2, 10);
    rightConstD = exactX + leftConstB;
    equationTemplate = `? + ${leftConstB} = ${rightConstD}`;
    algebraEq = `x + ${leftConstB} = ${rightConstD}`;
  } else if (tier === "middle") {
    leftCoeffA = randInt(rng, 2, 5);
    rightCoeffC = 0;
    exactX = randInt(rng, 2, 12);
    const bCandidates: number[] = [];
    for (let b = -8; b <= 12; b++) {
      if (b !== 0 && leftCoeffA * exactX + b >= 2) {
        bCandidates.push(b);
      }
    }
    leftConstB = pickOne(rng, bCandidates);
    rightConstD = leftCoeffA * exactX + leftConstB;
    equationTemplate = `${formatLinearSide(leftCoeffA, leftConstB, "?")} = ${rightConstD}`;
    algebraEq = `${formatLinearSide(leftCoeffA, leftConstB, "x")} = ${rightConstD}`;
  } else if (tier === "high") {
    rightCoeffC = randInt(rng, 1, 3);
    const diff = randInt(rng, 2, 4);
    leftCoeffA = rightCoeffC + diff;
    exactX = randInt(rng, 2, 14);
    const bPool = [-10, -9, -8, -7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    leftConstB = pickOne(rng, bPool);
    rightConstD = (leftCoeffA - rightCoeffC) * exactX + leftConstB;
    equationTemplate = `${formatLinearSide(leftCoeffA, leftConstB, "?")} = ${formatLinearSide(rightCoeffC, rightConstD, "?")}`;
    algebraEq = `${formatLinearSide(leftCoeffA, leftConstB, "x")} = ${formatLinearSide(rightCoeffC, rightConstD, "x")}`;
  } else {
    const useDistributive = ((Math.floor(seed) % 2) + 2) % 2 === 0;
    if (useDistributive) {
      const outer = pickOne(rng, [2, 3, 4]);
      const innerA = pickOne(rng, [2, 3, 4]);
      const innerB = pickOne(rng, [-6, -5, -4, -3, -2, 2, 3, 4, 5]);
      leftCoeffA = outer * innerA;
      leftConstB = outer * innerB;
      rightCoeffC = randInt(rng, 1, Math.min(5, leftCoeffA - 2));
      exactX = randInt(rng, 3, 14);
      rightConstD = (leftCoeffA - rightCoeffC) * exactX + leftConstB;
      equationTemplate = `${outer}(${formatLinearSide(innerA, innerB, "?")}) = ${formatLinearSide(rightCoeffC, rightConstD, "?")}`;
      algebraEq = `${outer}(${formatLinearSide(innerA, innerB, "x")}) = ${formatLinearSide(rightCoeffC, rightConstD, "x")}`;
      distributiveNote = `${outer}(${formatLinearSide(innerA, innerB, "x")}) = ${formatLinearSide(leftCoeffA, leftConstB, "x")}`;
    } else {
      rightCoeffC = randInt(rng, 2, 5);
      const diff = randInt(rng, 3, 6);
      leftCoeffA = rightCoeffC + diff;
      exactX = randInt(rng, 3, 15);
      leftConstB = pickOne(rng, [-18, -15, -12, -9, -7, -5, 6, 9, 12]);
      rightConstD = (leftCoeffA - rightCoeffC) * exactX + leftConstB;
      equationTemplate = `${formatLinearSide(leftCoeffA, leftConstB, "?")} = ${formatLinearSide(rightCoeffC, rightConstD, "?")}`;
      algebraEq = `${formatLinearSide(leftCoeffA, leftConstB, "x")} = ${formatLinearSide(rightCoeffC, rightConstD, "x")}`;
    }
  }

  const sol = solveLinearAlgebraBalance(
    leftCoeffA,
    leftConstB,
    rightCoeffC,
    rightConstD
  );
  const exactAnswer = Math.round(sol.exactX);
  const min = 0;
  const max = Math.max(20, exactAnswer + 8);
  let defaultGuess = exactAnswer >= 5 ? exactAnswer - 3 : exactAnswer + 3;
  defaultGuess = clamp(defaultGuess, 1, max - 1);
  if (defaultGuess === exactAnswer) {
    defaultGuess = exactAnswer > 1 ? exactAnswer - 1 : exactAnswer + 1;
  }

  const guidedByTier = buildAlgebraGondolaGuided({
    leftCoeffA,
    leftConstB,
    rightCoeffC,
    rightConstD,
    exactX: exactAnswer,
    equationTemplate,
    algebraEq,
    distributiveNote
  });

  const netCoeff = leftCoeffA - rightCoeffC;
  const netConst = rightConstD - leftConstB;

  return {
    id: "snow-algebra-gondola",
    ...slugs,
    sport: "snow",
    tier: "Middle School",
    title: "Alpine Balance Algebra",
    prompt: `The Ski Patrol gondola balance scale reads ${algebraEq}. Solve for the exact integer weight x (kg) of each mystery gear crate so both pans hang level!`,
    variableLabel: "Mystery Crate Weight (x)",
    unit: "kg",
    min,
    max,
    step: 1,
    defaultGuess,
    exactAnswer,
    tolerance: 0,
    formulaDisplay: "a·x + b = c·x + d   ⇒   x = (d − b) / (a − c)",
    mathLibStory: buildSnowAlgebraGondolaStory(seed, algebraEq),
    equationTemplate,
    hints: [
      `Step 1: Keep both pans balanced by collecting x terms on one side: (${leftCoeffA} − ${rightCoeffC})x = ${netCoeff}x.`,
      `Step 2: Collect constants on the opposite side: ${rightConstD} − (${leftConstB}) = ${netConst}.`,
      `Step 3: Divide both sides by ${netCoeff}: x = ${netConst} ÷ ${netCoeff} = ${exactAnswer} kg!`
    ],
    params: {
      leftCoeffA,
      leftConstB,
      rightCoeffC,
      rightConstD,
      exactX: exactAnswer
    },
    guidedByTier,
    evaluateAnswer: createEvaluator(exactAnswer, 0, "kg"),
    evaluateForTier: createTierEvaluator(exactAnswer, 0, "kg", guidedByTier)
  };
}

/**
 * Deterministic parametric problem generator for all 9 Adventure Lab challenges.
 *
 * Uses `mulberry32(seed)` so identical `(id, tier, masteryScore, seed)` tuples
 * always produce the exact same `ChallengeSpec` — with freshly solved exact
 * answers, slider bounds, evaluators, rotating `mathLibStory` templates,
 * symbolic `equationTemplate` with `?`, and fully interpolated 4-tier guided
 * curricula.
 */
export function generateDynamicChallenge(
  id: ChallengeId,
  tier: LearningTier,
  masteryScore: number,
  seed: number
): ChallengeSpec {
  const clampedMastery = clamp(masteryScore, 0, 100);
  const rng = mulberry32(seed);

  switch (id) {
    case "skate-10-stair-gap":
      return generateDynamicSkate10Stair(tier, clampedMastery, rng, seed);
    case "skate-planet-ollie":
      return generateDynamicSkatePlanetOllie(tier, clampedMastery, rng, seed);
    case "snow-park-sweet-spot":
      return generateDynamicSnowParkSweetSpot(tier, clampedMastery, rng, seed);
    case "snow-energy-drop":
      return generateDynamicSnowEnergyDrop(tier, clampedMastery, rng, seed);
    case "snow-algebra-gondola":
      return generateDynamicSnowAlgebraGondola(tier, clampedMastery, rng, seed);
    case "surf-hollow-barrel":
      return generateDynamicSurfHollowBarrel(tier, clampedMastery, rng, seed);
    case "surf-buoyancy-catch":
      return generateDynamicSurfBuoyancyCatch(tier, clampedMastery, rng, seed);
    case "bike-canyon-drop":
      return generateDynamicBikeCanyonDrop(tier, clampedMastery, rng, seed);
    case "bike-fraction-bridge":
      return generateDynamicBikeFractionBridge(tier, clampedMastery, rng, seed);
  }
}
