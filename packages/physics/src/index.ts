/**
 * @adventure-lab/physics
 *
 * Pure-TypeScript, zero-GC, zero-dependency analytical educational physics core
 * shared across SwellLab, SnowLab, Skate Lab, and future Adventure Lab sports.
 */

export {
  FIXED_STEP_DT,
  MAX_FRAME_DT,
  FixedStepAccumulator,
  stepFixed120Hz,
  clamp,
  smoothstep,
  expDamp,
  lerp,
  wrapAngle,
  lerpAngle,
  mulberry32,
  vec3,
  vec3Set,
  vec3Len,
  vec3LenSq,
  vec3Dot,
  vec3Cross,
  vec3Normalize,
  vec3Add,
  vec3Sub,
  vec3Scale
} from "./integrator.js";
export type { Vec3 } from "./integrator.js";

export {
  STANDARD_GRAVITY_MS2,
  STANDARD_AIR_DENSITY_KG_M3,
  PLANET_PRESETS,
  PLANET_LIST,
  DEFAULT_FIDELITY,
  getPlanetPreset
} from "./fidelity.js";
export type { PhysicsFidelity, PlanetId, PlanetPreset } from "./fidelity.js";

export { FORCE_STYLE_META, ForceRegistry } from "./forces.js";
export type {
  ForceKind,
  ForceStyleMeta,
  ForceEntry,
  AddForceInput
} from "./forces.js";

export { EnergyTracker } from "./energy.js";
export type {
  EnergySnapshot,
  EnergyUpdateParams,
  NonConservativeWorkKind
} from "./energy.js";

export {
  stepBallisticBody,
  predictTrajectory,
  computeOllieVelocity,
  computeOllieHeight,
  computeHorizontalGapMinSpeed,
  computeProjectileRange,
  computeSpeedForProjectileRange,
  createAngularMomentumState,
  stepAngularMomentum
} from "./kinematics.js";
export type {
  BallisticBody,
  BallisticStepWorkOut,
  PredictTrajectoryOptions,
  TrajectoryPrediction,
  AngularMomentumState
} from "./kinematics.js";

export {
  sampleHeightfieldNormal,
  computeTangentLaunchVy,
  computeInclinedPlaneForces,
  computeAiryWavePhysics,
  solvePeriodForIribarren,
  SEAWATER_DENSITY_KG_M3,
  computeSurfboardBuoyancy,
  solveMinimumBoardVolumeL,
  samplePolylineAtT,
  findNearestOnPolyline,
  stepInvertedPendulum
} from "./surface.js";
export type {
  SurfaceSample,
  InclinedPlaneForcesResult,
  BreakerType,
  AiryWavePhysics,
  SurfboardBuoyancy,
  PolylinePoint,
  PolylineSample,
  PolylineNearestSample,
  InvertedPendulumState,
  InvertedPendulumParams
} from "./surface.js";

export { ReplayBuffer } from "./replay.js";
export type {
  ReplayFrame,
  ReplayBufferOptions,
  PoseInterpolator
} from "./replay.js";

export {
  CONTRACT_SLUG_REGEX,
  LEARNING_TIERS,
  getLearningTierMeta,
  CHALLENGES,
  CHALLENGE_LIST,
  getChallengeById,
  getChallengesBySport,
  generateDynamicChallenge,
  solveSkate10StairGap,
  solvePlanetOllie,
  solveBikeCanyonDrop,
  solveFractionBridge,
  solveLinearAlgebraBalance
} from "./challenges.js";
export type {
  LearningTier,
  LearningTierMeta,
  GuidedStep,
  TierCurriculum,
  ChallengeSport,
  ChallengeTier,
  ChallengeId,
  ChallengeEvaluation,
  ChallengeSpec,
  PlanetOllieSolution,
  BikeCanyonDropSolution,
  FractionBridgeSolution,
  LinearAlgebraBalanceSolution
} from "./challenges.js";
