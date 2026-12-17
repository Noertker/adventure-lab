import React, {
  Component,
  useEffect,
  useMemo,
  useRef,
  useSyncExternalStore
} from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Canvas } from "@threegpu/fiber";
import * as THREE from "three/webgpu";
import {
  CHALLENGES,
  EnergyTracker,
  ForceRegistry,
  PLANET_PRESETS,
  ReplayBuffer,
  SEAWATER_DENSITY_KG_M3,
  clamp,
  computeAiryWavePhysics,
  computeInclinedPlaneForces,
  computeOllieHeight,
  computeSurfboardBuoyancy,
  expDamp,
  lerp,
  predictTrajectory,
  solvePlanetOllie,
  stepBallisticBody,
  stepFixed120Hz,
  type BallisticBody,
  type ChallengeEvaluation,
  type ChallengeId,
  type ChallengeSpec,
  type EnergySnapshot,
  type ForceEntry,
  type LearningTier,
  type PhysicsFidelity,
  type PlanetId,
  type TierCurriculum,
  type Vec3
} from "@adventure-lab/physics";
import { ForceVectorOverlay } from "../components/ForceVectorOverlay";
import type { LabRunOutcome } from "../components/SolveThenSendPanel";

export interface LabPose {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  pitch: number;
  yaw: number;
  roll: number;
  wheelSpin: number;
  wavePhase: number;
  airborne: boolean;
  beamTiltRad?: number;
}

export interface LabTelemetry {
  simTime: number;
  status: "ready" | "running" | "finished";
  forces: ForceEntry[];
  energy: EnergySnapshot;
  pose: LabPose;
  replayCount: number;
  replayDuration: number;
  replayNormalized: number;
  outcome: LabRunOutcome | null;
  liveMetrics: { label: string; value: string }[];
  massKg: number;
}

export interface LabSceneProps {
  challenge: ChallengeSpec;
  challengeId?: ChallengeId;
  learningTier: LearningTier;
  userValue: number;
  planetId: PlanetId;
  fidelity: PhysicsFidelity;
  vectorsVisible: boolean;
  frozen: boolean;
  selectedForceId: string | null;
  sendNonce: number;
  resetNonce: number;
  scrubNonce: number;
  scrubNormalized: number;
  onTelemetry: (telemetry: LabTelemetry) => void;
  onSelectForce: (forceId: string | null) => void;
}

interface BridgeConfig {
  challenge: ChallengeSpec;
  challengeId: ChallengeId;
  learningTier: LearningTier;
  userValue: number;
  planetId: PlanetId;
  fidelity: PhysicsFidelity;
  vectorsVisible: boolean;
  frozen: boolean;
  selectedForceId: string | null;
  sendNonce: number;
  resetNonce: number;
  scrubNonce: number;
  scrubNormalized: number;
}

interface OrbitState {
  yaw: number;
  pitch: number;
  distance: number;
  dragging: boolean;
  lastX: number;
  lastY: number;
  target: THREE.Vector3;
}

const DEFAULT_ENERGY: EnergySnapshot = {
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

const DEFAULT_POSE: LabPose = {
  x: 0,
  y: 1.8,
  z: 3.2,
  vx: 0,
  vy: 0,
  vz: 0,
  pitch: 0,
  yaw: 0,
  roll: 0,
  wheelSpin: 0,
  wavePhase: 0,
  airborne: false
};

// External store bridging React props into the memoized StaticWebGPUCanvas
// without ever re-rendering or remounting the WebGPU <Canvas>.
class LabBridgeStore {
  private config: BridgeConfig = {
    challenge: CHALLENGES["skate-10-stair-gap"],
    challengeId: "skate-10-stair-gap",
    learningTier: "middle",
    userValue: CHALLENGES["skate-10-stair-gap"].defaultGuess,
    planetId: "earth",
    fidelity: "textbook",
    vectorsVisible: true,
    frozen: false,
    selectedForceId: null,
    sendNonce: 0,
    resetNonce: 0,
    scrubNonce: 0,
    scrubNormalized: 1
  };

  private listeners = new Set<() => void>();
  public onTelemetry: ((t: LabTelemetry) => void) | null = null;
  public onSelectForce: ((id: string | null) => void) | null = null;

  public orbit: OrbitState = {
    yaw: 0.72,
    pitch: 0.34,
    distance: 11.5,
    dragging: false,
    lastX: 0,
    lastY: 0,
    target: new THREE.Vector3(0, 1.2, -1.8)
  };

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  public getSnapshot = (): BridgeConfig => this.config;

  public update(next: BridgeConfig): void {
    const prev = this.config;
    if (
      prev.challenge === next.challenge &&
      prev.challengeId === next.challengeId &&
      prev.learningTier === next.learningTier &&
      prev.userValue === next.userValue &&
      prev.planetId === next.planetId &&
      prev.fidelity === next.fidelity &&
      prev.vectorsVisible === next.vectorsVisible &&
      prev.frozen === next.frozen &&
      prev.selectedForceId === next.selectedForceId &&
      prev.sendNonce === next.sendNonce &&
      prev.resetNonce === next.resetNonce &&
      prev.scrubNonce === next.scrubNonce &&
      prev.scrubNormalized === next.scrubNormalized
    ) {
      return;
    }
    this.config = next;
    this.listeners.forEach((fn) => fn());
  }

  public resetCameraForChallenge(id: ChallengeId): void {
    switch (id) {
      case "skate-10-stair-gap":
        this.orbit.yaw = 1.08;
        this.orbit.pitch = 0.25;
        this.orbit.distance = 13.6;
        this.orbit.target.set(0, 0.95, -2.0);
        break;
      case "skate-planet-ollie":
        this.orbit.yaw = 0.92;
        this.orbit.pitch = 0.22;
        this.orbit.distance = 8.4;
        this.orbit.target.set(0, 1.2, -0.2);
        break;
      case "snow-park-sweet-spot":
        this.orbit.yaw = 0.98;
        this.orbit.pitch = 0.28;
        this.orbit.distance = 24.0;
        this.orbit.target.set(0, 3.6, -8.5);
        break;
      case "snow-energy-drop":
        this.orbit.yaw = 0.96;
        this.orbit.pitch = 0.3;
        this.orbit.distance = 27.0;
        this.orbit.target.set(0, 5.2, 8.5);
        break;
      case "surf-hollow-barrel":
        this.orbit.yaw = 0.62;
        this.orbit.pitch = 0.25;
        this.orbit.distance = 12.2;
        this.orbit.target.set(0, 1.4, -0.8);
        break;
      case "surf-buoyancy-catch":
        this.orbit.yaw = 0.78;
        this.orbit.pitch = 0.2;
        this.orbit.distance = 7.4;
        this.orbit.target.set(0, 0.35, -0.3);
        break;
      case "bike-canyon-drop":
        this.orbit.yaw = 1.02;
        this.orbit.pitch = 0.24;
        this.orbit.distance = 25.5;
        this.orbit.target.set(0, 8.8, -5.0);
        break;
      case "bike-fraction-bridge":
        this.orbit.yaw = 0.94;
        this.orbit.pitch = 0.29;
        this.orbit.distance = 17.5;
        this.orbit.target.set(0, 0.2, -4.8);
        break;
      case "snow-algebra-gondola":
        this.orbit.yaw = 0.22;
        this.orbit.pitch = 0.16;
        this.orbit.distance = 16.5;
        this.orbit.target.set(0, 2.8, -0.8);
        break;
    }
  }
}

const labStore = new LabBridgeStore();

// Helper geometry/physics functions (dynamically parameterized from challenge.params!)
function stairSurfaceY(
  z: number,
  dropM = 1.8,
  gapM = 4.2,
  stairCount = 10
): number {
  const safeCount = Math.max(4, Math.round(stairCount));
  if (z >= 0) return dropM;
  if (z <= -gapM) return 0;
  const tread = gapM / safeCount;
  const riser = dropM / safeCount;
  const stepIdx = Math.ceil(-z / tread);
  return Math.max(0, dropM - stepIdx * riser);
}

const SNOW_KICKER_LIP_Y = 2.4;
const BIKE_CATCH_RUN = 8.0; // catch-slope horizontal run beyond canyon lip

interface BikeCanyonMetrics {
  dropM: number;
  gapM: number;
  catchSlopeDeg: number;
  slopeRad: number;
  sinS: number;
  cosS: number;
  tanS: number;
  catchRun: number;
  catchLipY: number;
  cliffY: number;
}

function getBikeCanyonMetrics(
  dropM = 8.0,
  gapM = 10.0,
  catchSlopeDeg = 35
): BikeCanyonMetrics {
  const slopeRad = (catchSlopeDeg * Math.PI) / 180;
  const sinS = Math.sin(slopeRad);
  const cosS = Math.cos(slopeRad);
  const tanS = Math.tan(slopeRad);
  const catchRun = BIKE_CATCH_RUN;
  const catchLipY = catchRun * tanS;
  const cliffY = catchLipY + dropM;
  return {
    dropM,
    gapM,
    catchSlopeDeg,
    slopeRad,
    sinS,
    cosS,
    tanS,
    catchRun,
    catchLipY,
    cliffY
  };
}

function canyonSurfaceY(
  z: number,
  dropM = 8.0,
  gapM = 10.0,
  catchSlopeDeg = 35
): number {
  const { catchRun, catchLipY, cliffY, tanS } = getBikeCanyonMetrics(
    dropM,
    gapM,
    catchSlopeDeg
  );
  if (z >= 0) return cliffY;
  if (z > -gapM) return 0;
  if (z >= -(gapM + catchRun)) {
    return Math.max(0, catchLipY - (-z - gapM) * tanS);
  }
  return 0;
}

function interpolatePose(a: LabPose, b: LabPose, alpha: number): LabPose {
  return {
    x: lerp(a.x, b.x, alpha),
    y: lerp(a.y, b.y, alpha),
    z: lerp(a.z, b.z, alpha),
    vx: lerp(a.vx, b.vx, alpha),
    vy: lerp(a.vy, b.vy, alpha),
    vz: lerp(a.vz, b.vz, alpha),
    pitch: lerp(a.pitch, b.pitch, alpha),
    yaw: lerp(a.yaw, b.yaw, alpha),
    roll: lerp(a.roll, b.roll, alpha),
    wheelSpin: lerp(a.wheelSpin, b.wheelSpin, alpha),
    wavePhase: lerp(a.wavePhase, b.wavePhase, alpha),
    airborne: alpha < 0.5 ? a.airborne : b.airborne,
    beamTiltRad: lerp(a.beamTiltRad ?? 0, b.beamTiltRad ?? 0, alpha)
  };
}

function getMassForChallenge(challenge: ChallengeSpec): number {
  return challenge.params.massKg ?? (challenge.sport === "skate" ? 60 : 70);
}

function buildDynamicEvaluation(
  userValue: number,
  exactAnswer: number,
  tolerance: number,
  unit: string,
  tierSpec?: TierCurriculum
): ChallengeEvaluation {
  const errorAbs = Math.abs(userValue - exactAnswer);
  const errorPct =
    Math.abs(exactAnswer) > 1e-9 ? (errorAbs / Math.abs(exactAnswer)) * 100 : 0;
  const passed = errorAbs <= tolerance;
  let direction: "exact" | "too_low" | "too_high" = "exact";
  if (errorAbs > tolerance * 0.15) {
    direction = userValue < exactAnswer ? "too_low" : "too_high";
  }
  let stars: 0 | 1 | 2 | 3;
  if (errorAbs <= tolerance * 0.5 || errorPct <= 1.0) stars = 3;
  else if (passed) stars = 2;
  else if (errorAbs <= tolerance * 2) stars = 1;
  else stars = 0;

  let feedback: string;
  if (tierSpec) {
    if (stars >= 2) {
      feedback = `${tierSpec.successCoach} (${userValue.toFixed(2)} ${unit} hits the target zone; exact ${exactAnswer.toFixed(2)} ${unit}.)`;
    } else if (direction === "too_low") {
      feedback = `${tierSpec.tooLowCoach} (Short by ${errorAbs.toFixed(2)} ${unit}, ${errorPct.toFixed(1)}%.)`;
    } else {
      feedback = `${tierSpec.tooHighCoach} (Over by ${errorAbs.toFixed(2)} ${unit}, ${errorPct.toFixed(1)}%.)`;
    }
  } else {
    feedback =
      stars >= 2
        ? `Dialed in! ${userValue.toFixed(2)} ${unit} hits the target window (exact ${exactAnswer.toFixed(2)} ${unit}).`
        : direction === "too_low"
          ? `Too low by ${errorAbs.toFixed(2)} ${unit} — try raising your value.`
          : `Too high by ${errorAbs.toFixed(2)} ${unit} — dial it down slightly.`;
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
}

function getSkyColor(challengeId: ChallengeId, planetId: PlanetId): string {
  if (planetId === "moon") return "#1e293b";
  if (planetId === "mars") return "#d9916b";
  if (planetId === "jupiter") return "#c78b4b";
  const sport = CHALLENGES[challengeId].sport;
  if (sport === "snow") return "#9bd4ff";
  if (sport === "surf") return "#7cd8f7";
  if (sport === "bike") return "#82caf9";
  return "#8ecdf8";
}

// ============================================================================
// Stylized 3D Riders
// ============================================================================

const SkaterRider: React.FC<{ pose: LabPose }> = ({ pose }) => {
  return (
    <group
      position={[pose.x, pose.y, pose.z]}
      rotation={[pose.pitch, pose.yaw, pose.roll]}
    >
      {/* Skateboard deck */}
      <mesh position={[0, 0.11, 0]} castShadow>
        <boxGeometry args={[0.25, 0.03, 0.86]} />
        <meshStandardMaterial color="#f97316" roughness={0.45} />
      </mesh>
      <mesh position={[0, 0.128, 0]}>
        <boxGeometry args={[0.23, 0.008, 0.82]} />
        <meshStandardMaterial color="#1e293b" roughness={0.9} />
      </mesh>

      {/* Trucks & 4 wheels */}
      {[-0.26, 0.26].map((zOff, i) => (
        <group key={i} position={[0, 0.06, zOff]}>
          <mesh>
            <boxGeometry args={[0.22, 0.035, 0.05]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.75} roughness={0.25} />
          </mesh>
          {[-0.125, 0.125].map((xOff, j) => (
            <mesh
              key={j}
              position={[xOff, -0.015, 0]}
              rotation={[pose.wheelSpin, 0, Math.PI / 2]}
            >
              <cylinderGeometry args={[0.042, 0.042, 0.036, 12]} />
              <meshStandardMaterial color="#fde047" roughness={0.35} />
            </mesh>
          ))}
        </group>
      ))}

      {/* Legs */}
      <mesh position={[-0.08, 0.44, 0.12]} rotation={[0.14, 0, 0]}>
        <capsuleGeometry args={[0.068, 0.44, 6, 10]} />
        <meshStandardMaterial color="#1d4ed8" roughness={0.75} />
      </mesh>
      <mesh position={[0.08, 0.44, -0.12]} rotation={[-0.14, 0, 0]}>
        <capsuleGeometry args={[0.068, 0.44, 6, 10]} />
        <meshStandardMaterial color="#1d4ed8" roughness={0.75} />
      </mesh>

      {/* Hoodie Torso */}
      <mesh position={[0, 0.94, 0]} castShadow>
        <capsuleGeometry args={[0.16, 0.36, 8, 12]} />
        <meshStandardMaterial color="#0ea5e9" roughness={0.55} />
      </mesh>

      {/* Arms out for balance */}
      <mesh position={[-0.28, 1.02, 0]} rotation={[0, 0, 0.95]}>
        <capsuleGeometry args={[0.048, 0.34, 6, 10]} />
        <meshStandardMaterial color="#38bdf8" roughness={0.55} />
      </mesh>
      <mesh position={[0.28, 1.02, 0]} rotation={[0, 0, -0.95]}>
        <capsuleGeometry args={[0.048, 0.34, 6, 10]} />
        <meshStandardMaterial color="#38bdf8" roughness={0.55} />
      </mesh>

      {/* Head + Skate Helmet */}
      <mesh position={[0, 1.38, 0]}>
        <sphereGeometry args={[0.14, 16, 16]} />
        <meshStandardMaterial color="#fed7aa" roughness={0.6} />
      </mesh>
      <mesh position={[0, 1.43, 0.01]}>
        <sphereGeometry args={[0.155, 16, 16, 0, Math.PI * 2, 0, Math.PI * 0.58]} />
        <meshStandardMaterial color="#ef4444" roughness={0.3} metalness={0.15} />
      </mesh>
    </group>
  );
};

const SkierRider: React.FC<{ pose: LabPose }> = ({ pose }) => {
  return (
    <group
      position={[pose.x, pose.y, pose.z]}
      rotation={[pose.pitch, pose.yaw, pose.roll]}
    >
      {/* Twin-tip skis */}
      {[-0.14, 0.14].map((xOff, i) => (
        <mesh key={i} position={[xOff, 0.03, 0]}>
          <boxGeometry args={[0.11, 0.025, 1.75]} />
          <meshStandardMaterial color="#facc15" roughness={0.35} metalness={0.2} />
        </mesh>
      ))}

      {/* Ski boots & legs */}
      {[-0.13, 0.13].map((xOff, i) => (
        <mesh key={i} position={[xOff, 0.42, 0.04]} rotation={[0.24, 0, 0]}>
          <capsuleGeometry args={[0.075, 0.48, 6, 10]} />
          <meshStandardMaterial color="#0f172a" roughness={0.65} />
        </mesh>
      ))}

      {/* Alpine jacket */}
      <mesh position={[0, 0.96, -0.02]} rotation={[0.18, 0, 0]}>
        <capsuleGeometry args={[0.18, 0.4, 8, 12]} />
        <meshStandardMaterial color="#10b981" roughness={0.45} />
      </mesh>

      {/* Arms + Ski poles */}
      {[-0.25, 0.25].map((xOff, i) => (
        <group key={i} position={[xOff, 0.92, -0.08]}>
          <mesh rotation={[0.6, 0, xOff < 0 ? 0.35 : -0.35]}>
            <capsuleGeometry args={[0.052, 0.34, 6, 10]} />
            <meshStandardMaterial color="#34d399" roughness={0.45} />
          </mesh>
          <mesh position={[0, -0.22, 0.25]} rotation={[-0.85, 0, 0]}>
            <cylinderGeometry args={[0.012, 0.012, 1.15, 8]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.7} roughness={0.25} />
          </mesh>
        </group>
      ))}

      {/* Helmet + Goggles */}
      <mesh position={[0, 1.4, -0.07]}>
        <sphereGeometry args={[0.155, 16, 16]} />
        <meshStandardMaterial color="#f8fafc" roughness={0.25} />
      </mesh>
      <mesh position={[0, 1.4, -0.2]}>
        <boxGeometry args={[0.18, 0.075, 0.05]} />
        <meshStandardMaterial
          color="#f97316"
          emissive="#fb923c"
          emissiveIntensity={0.45}
          metalness={0.5}
          roughness={0.2}
        />
      </mesh>
    </group>
  );
};

const SurferRider: React.FC<{
  pose: LabPose;
  volumeL?: number;
  paddling?: boolean;
}> = ({ pose, volumeL = 34, paddling = false }) => {
  // Visibly scale board width & thickness with Volume (18L -> 60L)
  const scaleFactor = clamp((volumeL - 18) / (60 - 18), 0, 1);
  const boardWidth = lerp(0.42, 0.66, scaleFactor);
  const boardThick = lerp(0.055, 0.13, scaleFactor);
  const boardLen = lerp(1.75, 2.25, scaleFactor);

  return (
    <group
      position={[pose.x, pose.y, pose.z]}
      rotation={[pose.pitch, pose.yaw, pose.roll]}
    >
      {/* Shaped Surfboard */}
      <mesh position={[0, 0.04, 0]}>
        <boxGeometry args={[boardWidth, boardThick, boardLen]} />
        <meshStandardMaterial color="#fef08a" roughness={0.25} metalness={0.05} />
      </mesh>
      {/* Racing stripe */}
      <mesh position={[0, 0.04 + boardThick * 0.52, 0]}>
        <boxGeometry args={[0.07, 0.008, boardLen * 0.94]} />
        <meshStandardMaterial color="#0ea5e9" roughness={0.3} />
      </mesh>
      {/* Thruster Fin */}
      <mesh position={[0, -0.06, boardLen * 0.36]}>
        <boxGeometry args={[0.02, 0.14, 0.18]} />
        <meshStandardMaterial color="#0f172a" roughness={0.3} />
      </mesh>

      {paddling ? (
        /* Prone paddling surfer for Buoyancy Challenge */
        <group position={[0, 0.16 + boardThick * 0.5, 0.08]}>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <capsuleGeometry args={[0.14, 0.62, 8, 12]} />
            <meshStandardMaterial color="#0f172a" roughness={0.6} />
          </mesh>
          <mesh position={[0, 0.04, -0.18]} rotation={[Math.PI / 2, 0, 0]}>
            <capsuleGeometry args={[0.145, 0.3, 8, 12]} />
            <meshStandardMaterial color="#f43f5e" roughness={0.45} />
          </mesh>
          <mesh position={[0, 0.16, -0.52]}>
            <sphereGeometry args={[0.135, 16, 16]} />
            <meshStandardMaterial color="#fed7aa" roughness={0.6} />
          </mesh>
        </group>
      ) : (
        /* Carving stand-up surfer for Hollow Barrel Challenge */
        <group position={[0, 0.08, 0]}>
          <mesh position={[-0.08, 0.38, 0.2]} rotation={[0.25, 0, 0]}>
            <capsuleGeometry args={[0.07, 0.42, 6, 10]} />
            <meshStandardMaterial color="#0f172a" roughness={0.65} />
          </mesh>
          <mesh position={[0.08, 0.38, -0.18]} rotation={[-0.25, 0, 0]}>
            <capsuleGeometry args={[0.07, 0.42, 6, 10]} />
            <meshStandardMaterial color="#0f172a" roughness={0.65} />
          </mesh>
          <mesh position={[0, 0.84, 0]}>
            <capsuleGeometry args={[0.16, 0.36, 8, 12]} />
            <meshStandardMaterial color="#f43f5e" roughness={0.45} />
          </mesh>
          <mesh position={[-0.3, 0.9, 0]} rotation={[0, 0, 1.15]}>
            <capsuleGeometry args={[0.048, 0.35, 6, 10]} />
            <meshStandardMaterial color="#fb7185" roughness={0.5} />
          </mesh>
          <mesh position={[0.3, 0.9, 0]} rotation={[0, 0, -1.15]}>
            <capsuleGeometry args={[0.048, 0.35, 6, 10]} />
            <meshStandardMaterial color="#fb7185" roughness={0.5} />
          </mesh>
          <mesh position={[0, 1.24, 0]}>
            <sphereGeometry args={[0.135, 16, 16]} />
            <meshStandardMaterial color="#fed7aa" roughness={0.6} />
          </mesh>
        </group>
      )}
    </group>
  );
};

const BikeRider: React.FC<{ pose: LabPose }> = ({ pose }) => {
  return (
    <group
      position={[pose.x, pose.y, pose.z]}
      rotation={[pose.pitch, pose.yaw, pose.roll]}
    >
      {/* Front & Rear Downhill MTB Wheels with Spinning Cross-Spokes */}
      {[-0.6, 0.6].map((zOff, idx) => (
        <group
          key={idx}
          position={[0, 0.34, zOff]}
          rotation={[pose.wheelSpin, 0, 0]}
        >
          {/* Thick Knobby Tire */}
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <torusGeometry args={[0.29, 0.056, 10, 20]} />
            <meshStandardMaterial color="#1e293b" roughness={0.9} />
          </mesh>
          {/* Alloy Rim */}
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <torusGeometry args={[0.24, 0.018, 8, 18]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.75} roughness={0.28} />
          </mesh>
          {/* Glowing Anodized Orange Hub */}
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.045, 0.045, 0.11, 10]} />
            <meshStandardMaterial color="#f97316" metalness={0.5} roughness={0.3} />
          </mesh>
          {/* Cross-Spokes (visibly rotate with wheelSpin!) */}
          <mesh>
            <boxGeometry args={[0.014, 0.48, 0.02]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <boxGeometry args={[0.014, 0.48, 0.02]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh rotation={[Math.PI / 4, 0, 0]}>
            <boxGeometry args={[0.012, 0.48, 0.018]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh rotation={[-Math.PI / 4, 0, 0]}>
            <boxGeometry args={[0.012, 0.48, 0.018]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
          </mesh>
        </group>
      ))}

      {/* Downhill MTB Frame: Top Tube, Down Tube, Seat Tube & Rear Triangle */}
      {/* Down tube */}
      <mesh position={[0, 0.56, -0.22]} rotation={[0.78, 0, 0]}>
        <cylinderGeometry args={[0.032, 0.036, 0.72, 10]} />
        <meshStandardMaterial color="#ea580c" metalness={0.35} roughness={0.35} />
      </mesh>
      {/* Top tube */}
      <mesh position={[0, 0.78, -0.04]} rotation={[1.38, 0, 0]}>
        <cylinderGeometry args={[0.026, 0.028, 0.66, 10]} />
        <meshStandardMaterial color="#f97316" metalness={0.35} roughness={0.35} />
      </mesh>
      {/* Seat tube */}
      <mesh position={[0, 0.62, 0.16]} rotation={[-0.28, 0, 0]}>
        <cylinderGeometry args={[0.025, 0.028, 0.54, 10]} />
        <meshStandardMaterial color="#ea580c" metalness={0.35} roughness={0.35} />
      </mesh>
      {/* Rear chainstays & seatstays */}
      {[-0.06, 0.06].map((xOff, i) => (
        <group key={i}>
          <mesh position={[xOff, 0.37, 0.34]} rotation={[1.52, 0, 0]}>
            <cylinderGeometry args={[0.016, 0.016, 0.54, 8]} />
            <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.35} />
          </mesh>
          <mesh position={[xOff, 0.54, 0.4]} rotation={[-0.75, 0, 0]}>
            <cylinderGeometry args={[0.015, 0.015, 0.56, 8]} />
            <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.35} />
          </mesh>
        </group>
      ))}
      {/* Rear Coil Shock */}
      <mesh position={[0, 0.58, 0.02]} rotation={[0.6, 0, 0]}>
        <cylinderGeometry args={[0.032, 0.032, 0.28, 10]} />
        <meshStandardMaterial color="#facc15" metalness={0.45} roughness={0.3} />
      </mesh>

      {/* Dual-Crown Downhill Suspension Fork */}
      {[-0.075, 0.075].map((xOff, i) => (
        <mesh key={i} position={[xOff, 0.64, -0.47]} rotation={[-0.44, 0, 0]}>
          <cylinderGeometry args={[0.022, 0.02, 0.78, 10]} />
          <meshStandardMaterial color="#0f172a" metalness={0.65} roughness={0.3} />
        </mesh>
      ))}

      {/* Wide Riser Handlebars + Grips */}
      <mesh position={[0, 0.96, -0.34]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.018, 0.018, 0.78, 10]} />
        <meshStandardMaterial color="#e2e8f0" metalness={0.75} roughness={0.25} />
      </mesh>
      {[-0.34, 0.34].map((xOff, i) => (
        <mesh key={i} position={[xOff, 0.96, -0.34]} rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.024, 0.024, 0.14, 10]} />
          <meshStandardMaterial color="#f97316" roughness={0.75} />
        </mesh>
      ))}

      {/* Saddle */}
      <mesh position={[0, 0.87, 0.24]}>
        <boxGeometry args={[0.13, 0.05, 0.26]} />
        <meshStandardMaterial color="#0f172a" roughness={0.75} />
      </mesh>

      {/* Downhill Rider in Attack Stance */}
      {/* Legs standing on pedals */}
      <mesh position={[-0.12, 0.68, 0.08]} rotation={[0.35, 0, 0]}>
        <capsuleGeometry args={[0.068, 0.42, 6, 10]} />
        <meshStandardMaterial color="#1e293b" roughness={0.75} />
      </mesh>
      <mesh position={[0.12, 0.68, 0.02]} rotation={[0.25, 0, 0]}>
        <capsuleGeometry args={[0.068, 0.42, 6, 10]} />
        <meshStandardMaterial color="#1e293b" roughness={0.75} />
      </mesh>

      {/* Freeride Jersey Torso leaning forward into the drop */}
      <mesh position={[0, 1.12, -0.02]} rotation={[0.42, 0, 0]} castShadow>
        <capsuleGeometry args={[0.165, 0.38, 8, 12]} />
        <meshStandardMaterial color="#f97316" roughness={0.5} />
      </mesh>
      {/* Jersey chest racing stripe */}
      <mesh position={[0, 1.15, -0.15]} rotation={[0.42, 0, 0]}>
        <boxGeometry args={[0.22, 0.12, 0.06]} />
        <meshStandardMaterial color="#fef08a" roughness={0.4} />
      </mesh>

      {/* Arms gripping handlebars */}
      {[-0.24, 0.24].map((xOff, i) => (
        <mesh
          key={i}
          position={[xOff, 1.07, -0.19]}
          rotation={[0.98, 0, xOff < 0 ? -0.22 : 0.22]}
        >
          <capsuleGeometry args={[0.048, 0.36, 6, 10]} />
          <meshStandardMaterial color="#fb923c" roughness={0.55} />
        </mesh>
      ))}

      {/* Full-Face Red Bull Rampage Helmet + Visor + Goggles */}
      <group position={[0, 1.48, -0.16]}>
        <mesh>
          <sphereGeometry args={[0.16, 16, 16]} />
          <meshStandardMaterial color="#dc2626" roughness={0.28} metalness={0.2} />
        </mesh>
        {/* Helmet peak visor */}
        <mesh position={[0, 0.09, -0.16]} rotation={[0.28, 0, 0]}>
          <boxGeometry args={[0.2, 0.025, 0.15]} />
          <meshStandardMaterial color="#0f172a" roughness={0.4} />
        </mesh>
        {/* Chin guard */}
        <mesh position={[0, -0.08, -0.11]}>
          <boxGeometry args={[0.19, 0.09, 0.12]} />
          <meshStandardMaterial color="#991b1b" roughness={0.35} />
        </mesh>
        {/* Mirror Goggles */}
        <mesh position={[0, 0.01, -0.14]}>
          <boxGeometry args={[0.21, 0.075, 0.05]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.4}
            metalness={0.65}
            roughness={0.2}
          />
        </mesh>
      </group>
    </group>
  );
};

// ============================================================================
// Tailored 3D Sport Arenas
// ============================================================================

const SkateStairsArena: React.FC<{
  dropM: number;
  gapM: number;
  stairCount: number;
}> = ({ dropM, gapM, stairCount }) => {
  const safeCount = Math.max(4, Math.round(stairCount));
  const tread = gapM / safeCount;
  const riser = dropM / safeCount;
  const railLen = Math.hypot(gapM, dropM);
  const railAngle = Math.atan2(gapM, dropM);

  const steps = useMemo(() => {
    const arr: { idx: number; y: number; z: number; h: number }[] = [];
    for (let i = 0; i < safeCount; i++) {
      const h = dropM - (i + 1) * riser;
      if (h > 0.01) {
        arr.push({
          idx: i,
          y: h * 0.5,
          z: -i * tread - tread * 0.5,
          h
        });
      }
    }
    return arr;
  }, [dropM, riser, safeCount, tread]);

  return (
    <group name="skate-10-stair-arena">
      {/* Ground Plaza */}
      <mesh position={[0, -0.1, -Math.max(3.0, gapM * 0.7)]} receiveShadow>
        <boxGeometry args={[28, 0.2, Math.max(30, gapM + 24)]} />
        <meshStandardMaterial color="#cbd5e1" roughness={0.85} />
      </mesh>

      {/* Upper Concrete Deck (y = dropM, z = 0..+6) */}
      <mesh position={[0, dropM * 0.5, 3.0]} receiveShadow>
        <boxGeometry args={[6.4, dropM, 6.0]} />
        <meshStandardMaterial color="#94a3b8" roughness={0.78} />
      </mesh>
      {/* Crisp lip coping bar at z = 0 */}
      <mesh position={[0, dropM + 0.01, 0]}>
        <boxGeometry args={[6.42, 0.06, 0.08]} />
        <meshStandardMaterial
          color="#facc15"
          emissive="#f59e0b"
          emissiveIntensity={0.45}
          roughness={0.35}
        />
      </mesh>

      {/* Dynamic Concrete Steps spanning gapM & dropM */}
      {steps.map((s) => (
        <group key={s.idx}>
          <mesh position={[0, s.y, s.z]}>
            <boxGeometry args={[5.8, s.h, tread]} />
            <meshStandardMaterial
              color={s.idx % 2 === 0 ? "#aebbc9" : "#9aa8b8"}
              roughness={0.8}
            />
          </mesh>
          {/* Step edge highlight strip */}
          <mesh position={[0, s.h, s.z - tread * 0.45]}>
            <boxGeometry args={[5.82, 0.025, 0.04]} />
            <meshStandardMaterial color="#e2e8f0" roughness={0.5} />
          </mesh>
        </group>
      ))}

      {/* Side Steel Handrail descending beside stairs */}
      <group position={[2.65, 0, 0]}>
        <mesh
          position={[0, dropM * 0.5 + 0.54, -gapM * 0.5]}
          rotation={[railAngle, 0, 0]}
        >
          <cylinderGeometry args={[0.04, 0.04, railLen, 12]} />
          <meshStandardMaterial color="#38bdf8" metalness={0.7} roughness={0.25} />
        </mesh>
        <mesh position={[0, dropM + 0.27, -0.05]}>
          <cylinderGeometry args={[0.032, 0.032, 0.54, 10]} />
          <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.3} />
        </mesh>
        <mesh position={[0, 0.27, -gapM + 0.05]}>
          <cylinderGeometry args={[0.032, 0.032, 0.54, 10]} />
          <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.3} />
        </mesh>
      </group>

      {/* Glowing Green Landing Target Pad at z <= -gapM */}
      <mesh position={[0, 0.015, -gapM - 1.25]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[5.8, 2.5]} />
        <meshStandardMaterial
          color="#10b981"
          emissive="#10b981"
          emissiveIntensity={0.45}
          transparent
          opacity={0.72}
        />
      </mesh>
      {/* Exact clearance threshold bar at z = -gapM */}
      <mesh position={[0, 0.03, -gapM]}>
        <boxGeometry args={[6.0, 0.04, 0.1]} />
        <meshStandardMaterial
          color="#22c55e"
          emissive="#22c55e"
          emissiveIntensity={1.0}
        />
      </mesh>

      {/* Measurement Guide Pillars: DROP & GAP */}
      <group position={[-3.35, 0, 0]}>
        {/* Vertical Drop Bar */}
        <mesh position={[0, dropM * 0.5, 0]}>
          <cylinderGeometry args={[0.035, 0.035, dropM, 10]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={0.75}
          />
        </mesh>
        {/* Horizontal Gap Bar */}
        <mesh position={[0, 0.06, -gapM * 0.5]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.035, 0.035, gapM, 10]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.85}
          />
        </mesh>
      </group>
    </group>
  );
};

const SkatePlanetOllieArena: React.FC<{
  planetId: PlanetId;
  targetHeightM: number;
}> = ({ planetId, targetHeightM }) => {
  const groundColor =
    planetId === "moon"
      ? "#64748b"
      : planetId === "mars"
        ? "#b45309"
        : planetId === "jupiter"
          ? "#a16207"
          : "#cbd5e1";

  const railH = Math.max(0.25, targetHeightM);
  const moonPeakM = clamp(railH * (9.81 / 1.62), 1.6, 5.2);
  const poleH = Math.max(4.0, moonPeakM + 0.55);

  return (
    <group name="skate-planet-ollie-arena">
      {/* Plaza Floor */}
      <mesh position={[0, -0.1, -1.0]} receiveShadow>
        <boxGeometry args={[26, 0.2, 26]} />
        <meshStandardMaterial color={groundColor} roughness={0.88} />
      </mesh>

      {/* Dynamic Flatbar Handrail (targetHeightM at z = 0) */}
      <group position={[0, 0, 0]}>
        <mesh position={[0, railH, 0]} rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.038, 0.038, 3.8, 14]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0284c7"
            emissiveIntensity={0.45}
            metalness={0.7}
            roughness={0.2}
          />
        </mesh>
        {[-1.5, 1.5].map((xPos, idx) => (
          <mesh key={idx} position={[xPos, railH * 0.5, 0]}>
            <cylinderGeometry args={[0.03, 0.03, railH, 10]} />
            <meshStandardMaterial color="#334155" metalness={0.75} roughness={0.3} />
          </mesh>
        ))}
      </group>

      {/* Height Calibration Pole (dynamic rail height mark + 1.5 m + Moon peak mark!) */}
      <group position={[-2.4, 0, 0]}>
        <mesh position={[0, poleH * 0.5, 0]}>
          <cylinderGeometry args={[0.03, 0.03, poleH, 10]} />
          <meshStandardMaterial color="#e2e8f0" roughness={0.4} />
        </mesh>
        {/* Target Earth Rail Marker */}
        <mesh position={[0.25, railH, 0]}>
          <boxGeometry args={[0.5, 0.04, 0.04]} />
          <meshStandardMaterial
            color="#10b981"
            emissive="#10b981"
            emissiveIntensity={0.95}
          />
        </mesh>
        {/* 1.50 m Mid Marker */}
        <mesh position={[0.2, 1.5, 0]}>
          <boxGeometry args={[0.4, 0.035, 0.035]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={0.75}
          />
        </mesh>
        {/* Moon Ollie Marker */}
        <mesh position={[0.3, moonPeakM, 0]}>
          <boxGeometry args={[0.6, 0.045, 0.045]} />
          <meshStandardMaterial
            color="#a855f7"
            emissive="#a855f7"
            emissiveIntensity={1.1}
          />
        </mesh>
      </group>

      {/* Pop Takeoff Zone Marker */}
      <mesh position={[0, 0.015, 0.95]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[2.4, 0.85]} />
        <meshStandardMaterial
          color="#facc15"
          emissive="#f59e0b"
          emissiveIntensity={0.45}
          transparent
          opacity={0.68}
        />
      </mesh>
    </group>
  );
};

const AlpinePineTree: React.FC<{ position: [number, number, number]; scale?: number }> = ({
  position,
  scale = 1
}) => (
  <group position={position} scale={scale}>
    <mesh position={[0, 0.55, 0]}>
      <cylinderGeometry args={[0.16, 0.22, 1.1, 8]} />
      <meshStandardMaterial color="#78350f" roughness={0.9} />
    </mesh>
    <mesh position={[0, 1.7, 0]}>
      <coneGeometry args={[1.05, 1.9, 8]} />
      <meshStandardMaterial color="#166534" roughness={0.8} />
    </mesh>
    <mesh position={[0, 2.75, 0]}>
      <coneGeometry args={[0.8, 1.5, 8]} />
      <meshStandardMaterial color="#15803d" roughness={0.8} />
    </mesh>
    <mesh position={[0, 3.55, 0]}>
      <coneGeometry args={[0.5, 1.1, 8]} />
      <meshStandardMaterial color="#f8fafc" roughness={0.6} />
    </mesh>
  </group>
);

const SnowSweetSpotArena: React.FC<{
  angleDeg: number;
  targetRangeM: number;
}> = ({ angleDeg, targetRangeM }) => {
  const angleRad = (clamp(angleDeg, 15, 48) * Math.PI) / 180;
  const kickerRunZ = SNOW_KICKER_LIP_Y / Math.tan(angleRad);
  const deckLen = Math.max(24, targetRangeM + 8.0);
  const floorLen = Math.max(60, deckLen + 36);

  const kickerGeo = useMemo(() => {
    const shape = new THREE.Shape();
    // 2D cross section in (z, y): ramp climbs from z=+kickerRunZ,y=0 to z=0,y=SNOW_KICKER_LIP_Y
    shape.moveTo(0, 0);
    shape.lineTo(kickerRunZ, 0);
    shape.lineTo(0, SNOW_KICKER_LIP_Y);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 6.4,
      bevelEnabled: false
    });
    // Map shape X -> world Z, shape Y -> world Y, extrude Z -> world X centered
    geo.translate(0, 0, -3.2);
    geo.rotateY(-Math.PI / 2);
    return geo;
  }, [kickerRunZ]);

  useEffect(() => {
    return () => {
      kickerGeo.dispose();
    };
  }, [kickerGeo]);

  const mark1 = -targetRangeM / 3;
  const mark2 = -(2 * targetRangeM) / 3;

  return (
    <group name="snow-sweet-spot-arena">
      {/* Expansive snowy valley floor */}
      <mesh position={[0, -0.15, -deckLen * 0.4]} receiveShadow>
        <boxGeometry args={[66, 0.3, floorLen]} />
        <meshStandardMaterial color="#eef6ff" roughness={0.82} />
      </mesh>

      {/* Dynamic Snow Kicker Ramp rising to lip (z = 0, y = 2.4 m) */}
      <mesh geometry={kickerGeo} position={[0, 0, 0]}>
        <meshStandardMaterial color="#ffffff" roughness={0.68} />
      </mesh>
      {/* Glowing lip stripe */}
      <mesh position={[0, SNOW_KICKER_LIP_Y + 0.02, 0]}>
        <boxGeometry args={[6.4, 0.06, 0.14]} />
        <meshStandardMaterial
          color="#38bdf8"
          emissive="#0ea5e9"
          emissiveIntensity={0.8}
        />
      </mesh>

      {/* Dynamic Level Tabletop Deck (y = 2.40 m, z = 0 to -deckLen) */}
      <mesh position={[0, SNOW_KICKER_LIP_Y * 0.5, -deckLen * 0.5]}>
        <boxGeometry args={[6.4, SNOW_KICKER_LIP_Y, deckLen]} />
        <meshStandardMaterial color="#f1f5f9" roughness={0.78} />
      </mesh>

      {/* Distance markers at 1/3 and 2/3 of targetRangeM */}
      {[mark1, mark2].map((zMark, idx) => (
        <mesh key={idx} position={[0, SNOW_KICKER_LIP_Y + 0.02, zMark]}>
          <boxGeometry args={[6.2, 0.02, 0.1]} />
          <meshStandardMaterial color="#94a3b8" roughness={0.5} />
        </mesh>
      ))}

      {/* Glowing Emerald SWEET SPOT Landing Zone centered at z = -targetRangeM */}
      <mesh
        position={[0, SNOW_KICKER_LIP_Y + 0.025, -targetRangeM]}
        rotation={[-Math.PI / 2, 0, 0]}
      >
        <planeGeometry args={[6.2, 2.6]} />
        <meshStandardMaterial
          color="#10b981"
          emissive="#10b981"
          emissiveIntensity={0.65}
          transparent
          opacity={0.78}
        />
      </mesh>
      {/* Checkered Sweet Spot Flags */}
      {[-3.15, 3.15].map((xFlag, i) => (
        <group key={i} position={[xFlag, SNOW_KICKER_LIP_Y, -targetRangeM]}>
          <mesh position={[0, 1.1, 0]}>
            <cylinderGeometry args={[0.04, 0.04, 2.2, 8]} />
            <meshStandardMaterial color="#0f172a" />
          </mesh>
          <mesh position={[xFlag < 0 ? 0.35 : -0.35, 1.9, 0]}>
            <boxGeometry args={[0.7, 0.42, 0.04]} />
            <meshStandardMaterial
              color="#10b981"
              emissive="#10b981"
              emissiveIntensity={0.6}
            />
          </mesh>
        </group>
      ))}

      {/* Flanking Alpine Pine Trees */}
      <AlpinePineTree position={[-7.2, 0, -4]} scale={1.25} />
      <AlpinePineTree position={[-8.5, 0, -targetRangeM * 0.78]} scale={1.45} />
      <AlpinePineTree position={[7.4, 0, -targetRangeM * 0.45]} scale={1.3} />
      <AlpinePineTree position={[8.6, 0, -targetRangeM - 1.5]} scale={1.5} />
      <AlpinePineTree position={[-6.8, 0, 3]} scale={1.15} />
    </group>
  );
};

const SnowEnergyDropArena: React.FC<{
  startDistanceM: number;
  slopeDeg: number;
  maxRampD: number;
}> = ({ startDistanceM, slopeDeg, maxRampD }) => {
  const slopeRad = (clamp(slopeDeg, 15, 45) * Math.PI) / 180;
  const sinS = Math.sin(slopeRad);
  const cosS = Math.cos(slopeRad);
  const safeMaxD = Math.max(42, maxRampD);

  const rampGeo = useMemo(() => {
    const baseZ = safeMaxD * cosS;
    const topY = safeMaxD * sinS;
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.lineTo(baseZ, 0);
    shape.lineTo(baseZ, topY);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 7.0,
      bevelEnabled: false
    });
    geo.translate(0, 0, -3.5);
    geo.rotateY(-Math.PI / 2);
    return geo;
  }, [cosS, safeMaxD, sinS]);

  useEffect(() => {
    return () => {
      rampGeo.dispose();
    };
  }, [rampGeo]);

  const gateD = clamp(startDistanceM, 2, safeMaxD - 1);
  const gateZ = gateD * cosS;
  const gateY = gateD * sinS;

  const markers = useMemo(() => {
    const arr: number[] = [];
    for (let d = 10; d < safeMaxD - 4; d += 10) {
      arr.push(d);
    }
    return arr;
  }, [safeMaxD]);

  return (
    <group name="snow-energy-drop-arena">
      {/* Snowy Alpine Floor */}
      <mesh position={[0, -0.15, safeMaxD * 0.25]} receiveShadow>
        <boxGeometry args={[76, 0.3, Math.max(88, safeMaxD * 2 + 24)]} />
        <meshStandardMaterial color="#eef6ff" roughness={0.85} />
      </mesh>

      {/* Dynamic Snow In-Run Ramp */}
      <mesh geometry={rampGeo}>
        <meshStandardMaterial color="#ffffff" roughness={0.65} />
      </mesh>

      {/* Distance markers every 10 m along dynamic slope */}
      {markers.map((dMark) => (
        <mesh
          key={dMark}
          position={[0, dMark * sinS + 0.04, dMark * cosS]}
          rotation={[-slopeRad, 0, 0]}
        >
          <boxGeometry args={[6.8, 0.04, 0.16]} />
          <meshStandardMaterial
            color={dMark === 20 ? "#10b981" : "#94a3b8"}
            emissive={dMark === 20 ? "#10b981" : "#000000"}
            emissiveIntensity={dMark === 20 ? 0.65 : 0}
          />
        </mesh>
      ))}

      {/* Movable Glowing START GATE ARCH positioned dynamically at user's `d` */}
      <group position={[0, gateY, gateZ]}>
        <mesh position={[-2.6, 1.3, 0]}>
          <cylinderGeometry args={[0.09, 0.09, 2.6, 12]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.85}
          />
        </mesh>
        <mesh position={[2.6, 1.3, 0]}>
          <cylinderGeometry args={[0.09, 0.09, 2.6, 12]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.85}
          />
        </mesh>
        <mesh position={[0, 2.55, 0]}>
          <boxGeometry args={[5.5, 0.38, 0.2]} />
          <meshStandardMaterial
            color="#0ea5e9"
            emissive="#38bdf8"
            emissiveIntensity={0.8}
          />
        </mesh>
      </group>

      {/* Speed Radar Lip Gate at z = 0, y = 0 */}
      <group position={[0, 0, 0]}>
        <mesh position={[0, 0.03, 0]}>
          <boxGeometry args={[7.2, 0.06, 0.25]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={0.95}
          />
        </mesh>
        {[-3.4, 3.4].map((xP, idx) => (
          <mesh key={idx} position={[xP, 1.35, 0]}>
            <cylinderGeometry args={[0.08, 0.08, 2.7, 10]} />
            <meshStandardMaterial
              color="#f59e0b"
              emissive="#d97706"
              emissiveIntensity={0.5}
            />
          </mesh>
        ))}
        <mesh position={[0, 2.65, 0]}>
          <boxGeometry args={[7.0, 0.32, 0.18]} />
          <meshStandardMaterial
            color="#10b981"
            emissive="#10b981"
            emissiveIntensity={0.65}
          />
        </mesh>
      </group>

      {/* Flanking Pines */}
      <AlpinePineTree position={[-8.0, 0, 4]} scale={1.35} />
      <AlpinePineTree position={[-9.2, 0, 16]} scale={1.55} />
      <AlpinePineTree position={[8.2, 0, 6]} scale={1.4} />
      <AlpinePineTree position={[9.5, 0, 18]} scale={1.6} />
      <AlpinePineTree position={[-7.5, 0, -6]} scale={1.2} />
    </group>
  );
};

const SurfBarrelArena: React.FC<{
  periodSec: number;
  gravity: number;
  wavePhase: number;
  beachSlope: number;
  swellHeightM: number;
  targetXi: number;
}> = ({ periodSec, gravity, wavePhase, beachSlope, swellHeightM, targetXi }) => {
  const wave = useMemo(
    () =>
      computeAiryWavePhysics(
        swellHeightM,
        periodSec,
        Math.max(1.5, swellHeightM),
        beachSlope,
        gravity
      ),
    [swellHeightM, periodSec, beachSlope, gravity]
  );

  // Allocate wave PlaneGeometry once and deform vertices in-place (zero GPU buffer churn!)
  const { waveGeo, baseXZ } = useMemo(() => {
    const segX = 28;
    const segZ = 34;
    const geo = new THREE.PlaneGeometry(16, 14, segX, segZ);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const coords = new Float32Array(pos.count * 2);
    for (let i = 0; i < pos.count; i++) {
      coords[i * 2] = pos.getX(i);
      coords[i * 2 + 1] = pos.getZ(i);
    }
    return { waveGeo: geo, baseXZ: coords };
  }, []);

  const heightScale = clamp(swellHeightM / 2.0, 0.72, 1.48);

  useEffect(() => {
    const pos = waveGeo.attributes.position as THREE.BufferAttribute;
    const xi = wave.iribarrenNumber;
    // Hollowness scales smoothly with Iribarren number relative to targetXi
    const hollowness = clamp((xi - 0.55) / Math.max(0.6, targetXi - 0.4), 0, 1.35);
    const waveHeight = clamp((1.35 + hollowness * 1.45) * heightScale, 1.0, 3.9);

    for (let i = 0; i < pos.count; i++) {
      const x = baseXZ[i * 2];
      const z = baseXZ[i * 2 + 1];
      const u = (z + 0.8) / 3.8;
      let y = 0;
      let zShift = 0;

      if (u < 0) {
        const face = Math.exp(-u * u * 1.35);
        y = waveHeight * face;
      } else {
        const back = Math.exp(-u * u * 0.72);
        y = waveHeight * back;
      }

      const crestBand = Math.exp(-Math.pow((z + 0.8) / 1.35, 2));
      zShift -= crestBand * hollowness * 1.25;

      const ripple =
        Math.sin(x * 0.45 + wavePhase * 2.2) * 0.08 +
        Math.cos(z * 0.7 - wavePhase * 1.6) * 0.05;

      pos.setXYZ(i, x, Math.max(0.02, y + ripple), z + zShift);
    }

    pos.needsUpdate = true;
    waveGeo.computeVertexNormals();
  }, [waveGeo, baseXZ, wave.iribarrenNumber, wavePhase, heightScale, targetXi]);

  useEffect(() => {
    return () => {
      waveGeo.dispose();
    };
  }, [waveGeo]);

  // Arching barrel lip cylinder when peeling/plunging
  const curlAmount = clamp(
    (wave.iribarrenNumber - 0.65) / Math.max(0.65, targetXi - 0.5),
    0,
    1.25
  );
  const barrelRadius = clamp((0.85 + curlAmount * 0.8) * heightScale, 0.7, 2.2);
  const arcAngle = clamp(curlAmount * Math.PI * 0.82, 0.08, Math.PI * 0.92);
  const reefTiltRad = Math.atan(beachSlope);

  return (
    <group name="surf-hollow-barrel-arena">
      {/* Shallow Reef Seabed Floor pitched by beachSlope tan(β) */}
      <mesh
        position={[0, -0.55, 0]}
        rotation={[-Math.PI / 2 - reefTiltRad, 0, 0]}
      >
        <planeGeometry args={[36, 36]} />
        <meshStandardMaterial color="#f5d08a" roughness={0.92} />
      </mesh>

      {/* Open Ocean Surrounding Plane */}
      <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[42, 42]} />
        <meshStandardMaterial
          color="#0284c7"
          roughness={0.22}
          metalness={0.1}
          transparent
          opacity={0.86}
        />
      </mesh>

      {/* Dynamic Airy Wave Face */}
      <mesh geometry={waveGeo}>
        <meshStandardMaterial
          color="#06b6d4"
          emissive="#0891b2"
          emissiveIntensity={0.18}
          roughness={0.18}
          metalness={0.12}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Curling Hollow Barrel Lip Hood */}
      {curlAmount > 0.12 && (
        <group position={[0, (1.35 + curlAmount * 0.35) * heightScale, -1.65]}>
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry
              args={[
                barrelRadius,
                barrelRadius * 0.92,
                14.5,
                20,
                1,
                true,
                Math.PI * 0.12,
                arcAngle
              ]}
            />
            <meshStandardMaterial
              color="#22d3ee"
              emissive="#06b6d4"
              emissiveIntensity={0.28}
              roughness={0.15}
              transparent
              opacity={0.78}
              side={THREE.DoubleSide}
            />
          </mesh>
        </group>
      )}

      {/* Whitewater Foam Crest */}
      <mesh
        position={[
          0,
          (1.45 + curlAmount * 1.15) * heightScale,
          -1.6 - curlAmount * 0.95
        ]}
        rotation={[0, 0, Math.PI / 2]}
      >
        <capsuleGeometry args={[0.24 + curlAmount * 0.08, 14.5, 6, 12]} />
        <meshStandardMaterial
          color="#f8fafc"
          emissive="#e0f2fe"
          emissiveIntensity={0.35}
          roughness={0.5}
        />
      </mesh>
    </group>
  );
};

const SurfBuoyancyArena: React.FC = () => {
  return (
    <group name="surf-buoyancy-arena">
      {/* Sandy Lagoon Floor below */}
      <mesh position={[0, -2.2, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[32, 32]} />
        <meshStandardMaterial color="#f5d08a" roughness={0.9} />
      </mesh>

      {/* Translucent Crystal-Clear Water Surface at y = 0 */}
      <mesh position={[0, 0, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[34, 34]} />
        <meshStandardMaterial
          color="#06b6d4"
          emissive="#0284c7"
          emissiveIntensity={0.18}
          transparent
          opacity={0.62}
          roughness={0.14}
          metalness={0.1}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Underwater Depth Calibration Frame */}
      <group position={[-1.9, 0, 0]}>
        <mesh position={[0, -0.1, 0]}>
          <cylinderGeometry args={[0.035, 0.035, 2.2, 10]} />
          <meshStandardMaterial color="#e2e8f0" roughness={0.35} />
        </mesh>
        {/* Glowing 50% Support Equilibrium Waterline Ring at y = 0 */}
        <mesh position={[0.35, 0.02, 0]}>
          <boxGeometry args={[0.75, 0.045, 0.045]} />
          <meshStandardMaterial
            color="#10b981"
            emissive="#10b981"
            emissiveIntensity={1.1}
          />
        </mesh>
        {/* Sinking warning mark at y = -0.35 m */}
        <mesh position={[0.25, -0.35, 0]}>
          <boxGeometry args={[0.5, 0.035, 0.035]} />
          <meshStandardMaterial
            color="#ef4444"
            emissive="#ef4444"
            emissiveIntensity={0.85}
          />
        </mesh>
      </group>

      {/* Floating Calibration Buoy */}
      <group position={[2.2, 0.05, -0.6]}>
        <mesh position={[0, 0.18, 0]}>
          <cylinderGeometry args={[0.26, 0.3, 0.42, 16]} />
          <meshStandardMaterial color="#f97316" roughness={0.35} />
        </mesh>
        <mesh position={[0, 0.48, 0]}>
          <sphereGeometry args={[0.14, 14, 14]} />
          <meshStandardMaterial
            color="#fef08a"
            emissive="#facc15"
            emissiveIntensity={0.75}
          />
        </mesh>
      </group>
    </group>
  );
};

const BikeCanyonDropStage: React.FC<{
  dropM: number;
  gapM: number;
  catchSlopeDeg: number;
}> = ({ dropM, gapM, catchSlopeDeg }) => {
  const { slopeRad, cosS, tanS, catchRun, catchLipY, cliffY } =
    getBikeCanyonMetrics(dropM, gapM, catchSlopeDeg);

  // Dynamic steep red-clay catch-slope geometry: rises at z = -gapM to y = catchLipY
  // and slopes down at catchSlopeDeg to y = 0 at z = -(gapM + catchRun)!
  const catchSlopeGeo = useMemo(() => {
    const shape = new THREE.Shape();
    // Shape X maps to world +Z after rotateY(-Math.PI/2)
    shape.moveTo(-(gapM + catchRun), 0);
    shape.lineTo(-gapM, 0);
    shape.lineTo(-gapM, catchLipY);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 7.4,
      bevelEnabled: false
    });
    geo.translate(0, 0, -3.7);
    geo.rotateY(-Math.PI / 2);
    return geo;
  }, [gapM, catchRun, catchLipY]);

  useEffect(() => {
    return () => {
      catchSlopeGeo.dispose();
    };
  }, [catchSlopeGeo]);

  // Sweet-spot highlight overlay along the upper 4.6 m of the catch-slope
  const sweetRunZ = 4.6;
  const sweetLen = sweetRunZ / cosS;
  const sweetMidZ = -gapM - sweetRunZ * 0.5;
  const sweetMidY = catchLipY - sweetRunZ * 0.5 * tanS;

  return (
    <group name="bike-canyon-drop-stage">
      {/* Expansive Utah Red-Rock Desert Floor (y = 0) */}
      <mesh position={[0, -0.2, -gapM * 0.6]} receiveShadow>
        <boxGeometry args={[95, 0.4, Math.max(95, gapM + 80)]} />
        <meshStandardMaterial color="#c96f44" roughness={0.92} />
      </mesh>

      {/* Layered Terracotta Red-Rock Mesa Cliff (z = +0.4 .. +12.4, top y = cliffY) */}
      <group name="red-rock-mesa-cliff">
        {/* Base sandstone layer */}
        <mesh position={[0, cliffY * 0.25, 6.4]} receiveShadow>
          <boxGeometry args={[12.8, cliffY * 0.5, 12.0]} />
          <meshStandardMaterial color="#9e3e22" roughness={0.92} />
        </mesh>
        {/* Mid terracotta strata */}
        <mesh position={[0, cliffY * 0.65, 6.5]} receiveShadow>
          <boxGeometry args={[11.8, cliffY * 0.3, 11.6]} />
          <meshStandardMaterial color="#c2512c" roughness={0.88} />
        </mesh>
        {/* Upper sandstone caprock */}
        <mesh position={[0, cliffY * 0.89, 6.6]} receiveShadow>
          <boxGeometry args={[11.0, cliffY * 0.22, 11.2]} />
          <meshStandardMaterial color="#d46a3e" roughness={0.85} />
        </mesh>
      </group>

      {/* Sturdy Timber Wooden Rampage Sender Deck overhanging cliff lip (y = cliffY, z = 0..+6.2) */}
      <group name="wooden-rampage-deck">
        {/* Main cedar plank deck */}
        <mesh position={[0, cliffY - 0.14, 3.1]} receiveShadow>
          <boxGeometry args={[4.6, 0.28, 6.2]} />
          <meshStandardMaterial color="#92542b" roughness={0.82} />
        </mesh>
        {/* Individual deck plank accents */}
        {[0.5, 1.3, 2.1, 2.9, 3.7, 4.5, 5.3].map((zPlank) => (
          <mesh key={zPlank} position={[0, cliffY - 0.005, zPlank]}>
            <boxGeometry args={[4.55, 0.025, 0.1]} />
            <meshStandardMaterial color="#6b3a1c" roughness={0.9} />
          </mesh>
        ))}
        {/* Side timber edge curbs */}
        {[-2.22, 2.22].map((xCurb, i) => (
          <mesh key={i} position={[xCurb, cliffY + 0.09, 3.1]}>
            <boxGeometry args={[0.16, 0.18, 6.2]} />
            <meshStandardMaterial color="#78350f" roughness={0.85} />
          </mesh>
        ))}
        {/* Diagonal overhanging timber support struts anchored into cliff wall */}
        {[-1.7, 0, 1.7].map((xPost, i) => (
          <group key={i}>
            <mesh
              position={[xPost, cliffY - 1.35, 0.7]}
              rotation={[-0.52, 0, 0]}
            >
              <boxGeometry args={[0.24, 2.9, 0.24]} />
              <meshStandardMaterial color="#78350f" roughness={0.88} />
            </mesh>
            <mesh position={[xPost, cliffY - 0.35, 0.2]}>
              <boxGeometry args={[0.26, 0.26, 1.6]} />
              <meshStandardMaterial color="#713f12" roughness={0.88} />
            </mesh>
          </group>
        ))}
        {/* Glowing Amber Lip Marker at exact z = 0 takeoff edge */}
        <mesh position={[0, cliffY + 0.02, 0.04]}>
          <boxGeometry args={[4.64, 0.06, 0.14]} />
          <meshStandardMaterial
            color="#facc15"
            emissive="#f59e0b"
            emissiveIntensity={0.85}
            roughness={0.3}
          />
        </mesh>
      </group>

      {/* Open Dynamic Red-Rock Canyon Gap (z = 0..-gapM) with Desert Boulders */}
      {[
        {
          pos: [-2.6, 0.55, -gapM * 0.28] as [number, number, number],
          s: [1.5, 1.1, 1.3] as [number, number, number]
        },
        {
          pos: [2.9, 0.7, -gapM * 0.52] as [number, number, number],
          s: [1.9, 1.4, 1.6] as [number, number, number]
        },
        {
          pos: [-1.2, 0.45, -gapM * 0.71] as [number, number, number],
          s: [1.3, 0.9, 1.2] as [number, number, number]
        },
        {
          pos: [1.8, 0.5, -gapM * 0.85] as [number, number, number],
          s: [1.4, 1.0, 1.1] as [number, number, number]
        }
      ].map((b, idx) => (
        <mesh key={idx} position={b.pos} rotation={[0.2 * idx, 0.6 * idx, 0.15]}>
          <dodecahedronGeometry args={[0.85, 0]} />
          <meshStandardMaterial color="#a84626" roughness={0.95} />
        </mesh>
      ))}

      {/* Steep Red-Clay Catch-Slope Landing Ramp (z = -gapM..-(gapM+catchRun), lip y = catchLipY) */}
      <mesh geometry={catchSlopeGeo} receiveShadow>
        <meshStandardMaterial color="#b94b2b" roughness={0.86} />
      </mesh>

      {/* Canyon Escarpment Red-Rock Buttress flanking the catch-slope lip */}
      {[-4.3, 4.3].map((xWall, i) => (
        <mesh key={i} position={[xWall, catchLipY * 0.46, -gapM - 2.6]}>
          <boxGeometry args={[1.4, catchLipY * 0.92, 5.6]} />
          <meshStandardMaterial color="#9c3c20" roughness={0.92} />
        </mesh>
      ))}

      {/* Bright Green Sweet-Spot Target Zone Flush on the Dynamic Catch-Slope */}
      <mesh
        position={[0, sweetMidY + 0.04, sweetMidZ]}
        rotation={[-Math.PI / 2 - slopeRad, 0, 0]}
      >
        <planeGeometry args={[6.2, sweetLen]} />
        <meshStandardMaterial
          color="#10b981"
          emissive="#10b981"
          emissiveIntensity={0.62}
          transparent
          opacity={0.78}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Glowing Green Lip Clearance Threshold Bar at z = -gapM */}
      <mesh position={[0, catchLipY + 0.04, -gapM - 0.02]}>
        <boxGeometry args={[7.4, 0.09, 0.16]} />
        <meshStandardMaterial
          color="#22c55e"
          emissive="#22c55e"
          emissiveIntensity={1.05}
        />
      </mesh>

      {/* Twin Green Sweet-Spot Rampage Target Flags */}
      {[-3.45, 3.45].map((xFlag, i) => (
        <group key={i} position={[xFlag, catchLipY, -gapM - 0.1]}>
          <mesh position={[0, 1.35, 0]}>
            <cylinderGeometry args={[0.045, 0.045, 2.7, 8]} />
            <meshStandardMaterial color="#0f172a" />
          </mesh>
          <mesh position={[xFlag < 0 ? 0.42 : -0.42, 2.35, 0]}>
            <boxGeometry args={[0.82, 0.46, 0.05]} />
            <meshStandardMaterial
              color="#22c55e"
              emissive="#10b981"
              emissiveIntensity={0.7}
            />
          </mesh>
        </group>
      ))}

      {/* Measurement Guide Bars: DROP (amber) & CANYON GAP (sky blue) */}
      <group position={[-4.4, 0, 0]}>
        {/* Vertical Drop Bar (from catch lip y=catchLipY to cliff deck y=cliffY) */}
        <mesh position={[0, catchLipY + dropM * 0.5, 0]}>
          <cylinderGeometry args={[0.055, 0.055, dropM, 10]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={0.85}
          />
        </mesh>
        {/* Horizontal Canyon Gap Bar (at catch lip height y=catchLipY, z = 0..-gapM) */}
        <mesh position={[0, catchLipY, -gapM * 0.5]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.055, 0.055, gapM, 10]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.9}
          />
        </mesh>
      </group>

      {/* Background Utah Red-Rock Buttes for Epic Desert Scale */}
      <mesh position={[-22, 6.5, -gapM - 8]}>
        <boxGeometry args={[12, 13, 14]} />
        <meshStandardMaterial color="#b85332" roughness={0.94} />
      </mesh>
      <mesh position={[-22, 14.5, -gapM - 8]}>
        <boxGeometry args={[8.5, 3.2, 9.5]} />
        <meshStandardMaterial color="#d4724a" roughness={0.9} />
      </mesh>
      <mesh position={[24, 5.5, -gapM - 4]}>
        <boxGeometry args={[14, 11, 16]} />
        <meshStandardMaterial color="#a94729" roughness={0.94} />
      </mesh>
      <mesh position={[24, 12.2, -gapM - 4]}>
        <boxGeometry args={[9.5, 2.8, 10.5]} />
        <meshStandardMaterial color="#cc643b" roughness={0.9} />
      </mesh>
    </group>
  );
};

// ============================================================================
// 8. Bike Lab — Fraction Canyon Bridge Stage (`bike-fraction-bridge`)
// ============================================================================

const FractionBridgeStage: React.FC<{
  denominator: number;
  existingNum: number;
  targetNum: number;
  bridgeLengthM: number;
  helperFracANum: number;
  helperFracADen: number;
  helperFracBNum: number;
  helperFracBDen: number;
  modeCode: number;
  userPlanks: number;
  wavePhase: number;
}> = ({
  denominator,
  existingNum,
  targetNum,
  bridgeLengthM,
  helperFracANum,
  helperFracADen,
  helperFracBNum,
  helperFracBDen,
  modeCode,
  userPlanks,
  wavePhase
}) => {
  const safeDenom = Math.max(1, Math.round(denominator));
  const safeExisting = clamp(Math.round(existingNum), 0, safeDenom);
  const safeTarget = clamp(Math.round(targetNum), 1, safeDenom);
  const safeUser = Math.max(0, Math.round(userPlanks));
  const totalBuilt = safeExisting + safeUser;
  const isExact = totalBuilt === safeTarget;
  const overflowCount = Math.max(0, totalBuilt - safeTarget);
  const slotLen = bridgeLengthM / safeDenom;
  const targetBoundaryZ = -(safeTarget / safeDenom) * bridgeLengthM;

  // Build slot descriptors once per parameter change
  const slots = useMemo(() => {
    const arr: { idx: number; zCenter: number; kind: "existing" | "student" | "gap" | "catwalk" }[] = [];
    const filledTargetEnd = Math.min(safeTarget, totalBuilt);
    for (let i = 0; i < safeDenom; i++) {
      const zCenter = -(i + 0.5) * slotLen;
      let kind: "existing" | "student" | "gap" | "catwalk";
      if (i < safeExisting) {
        kind = "existing";
      } else if (i < filledTargetEnd) {
        kind = "student";
      } else if (i < safeTarget) {
        kind = "gap";
      } else {
        kind = "catwalk";
      }
      arr.push({ idx: i, zCenter, kind });
    }
    return arr;
  }, [safeDenom, safeExisting, safeTarget, totalBuilt, slotLen]);

  const dividerBoundaries = useMemo(() => {
    const arr: number[] = [];
    for (let k = 0; k <= safeDenom; k++) {
      arr.push(-k * slotLen);
    }
    return arr;
  }, [safeDenom, slotLen]);

  const overflowPlanks = useMemo(() => {
    const count = Math.min(12, overflowCount);
    const arr: { idx: number; y: number; rotY: number; rotZ: number; xOff: number }[] = [];
    for (let k = 0; k < count; k++) {
      arr.push({
        idx: k,
        y: 0.14 + k * 0.21,
        rotY: ((k % 2 === 0 ? 1 : -1) * (0.08 + (k % 3) * 0.05)),
        rotZ: ((k % 2 === 0 ? -1 : 1) * 0.04),
        xOff: (k % 2 === 0 ? -0.06 : 0.06)
      });
    }
    return arr;
  }, [overflowCount]);

  // Helper guide beam lengths for modeCode 1 (equivalent), 2 (unlike sum), 3 (compound product)
  const helperALen =
    helperFracADen > 0 ? clamp(helperFracANum / helperFracADen, 0, 1) * bridgeLengthM : 0;
  const helperBLen =
    helperFracBDen > 0 ? clamp(helperFracBNum / helperFracBDen, 0, 1) * bridgeLengthM : 0;
  const compoundProdLen =
    helperFracADen > 0 && helperFracBDen > 0
      ? clamp((helperFracANum * helperFracBNum) / (helperFracADen * helperFracBDen), 0, 1) *
        bridgeLengthM
      : 0;

  const waterShimmer = Math.sin(wavePhase * 2.4) * 0.06;

  return (
    <group name="bike-fraction-bridge-stage">
      {/* Canyon Floor Sandstone Bed under Creek */}
      <mesh position={[0, -6.15, -bridgeLengthM * 0.5]} receiveShadow>
        <boxGeometry args={[48, 0.5, bridgeLengthM + 26]} />
        <meshStandardMaterial color="#8c3b20" roughness={0.95} />
      </mesh>

      {/* Sparkling Turquoise Creek Water flowing at y = -5.5 */}
      <mesh
        position={[0, -5.5 + waterShimmer * 0.5, -bridgeLengthM * 0.5]}
        rotation={[-Math.PI / 2, 0, 0]}
      >
        <planeGeometry args={[44, bridgeLengthM + 6]} />
        <meshStandardMaterial
          color="#06b6d4"
          emissive="#0891b2"
          emissiveIntensity={0.32 + Math.sin(wavePhase * 3.1) * 0.08}
          roughness={0.14}
          metalness={0.18}
          transparent
          opacity={0.86}
        />
      </mesh>
      {/* Creek whitewater foam streaks */}
      {[-5.5, -2.2, 1.8, 5.2].map((xFoam, idx) => (
        <mesh
          key={idx}
          position={[
            xFoam + Math.sin(wavePhase * 1.6 + idx) * 0.45,
            -5.44,
            -bridgeLengthM * (0.25 + idx * 0.16)
          ]}
          rotation={[-Math.PI / 2, 0, 0]}
        >
          <planeGeometry args={[2.6, 0.24]} />
          <meshStandardMaterial
            color="#e0f2fe"
            emissive="#bae6fd"
            emissiveIntensity={0.4}
            transparent
            opacity={0.62}
          />
        </mesh>
      ))}

      {/* Start Utah Terracotta Red-Rock Cliff (z = 0 .. +10, top y = 0) */}
      <group name="fraction-start-cliff">
        <mesh position={[0, -4.4, 5.1]} receiveShadow>
          <boxGeometry args={[15.0, 3.2, 10.2]} />
          <meshStandardMaterial color="#9e3e22" roughness={0.92} />
        </mesh>
        <mesh position={[0, -2.0, 5.05]} receiveShadow>
          <boxGeometry args={[14.2, 2.0, 10.1]} />
          <meshStandardMaterial color="#c2512c" roughness={0.88} />
        </mesh>
        <mesh position={[0, -0.5, 5.0]} receiveShadow>
          <boxGeometry args={[13.4, 1.0, 10.0]} />
          <meshStandardMaterial color="#d46a3e" roughness={0.85} />
        </mesh>
        {/* Warm desert approach trail */}
        <mesh position={[0, 0.015, 4.2]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[3.4, 8.2]} />
          <meshStandardMaterial color="#b45309" roughness={0.92} />
        </mesh>
      </group>

      {/* Far Utah Terracotta Red-Rock Cliff (z = -bridgeLengthM .. -bridgeLengthM - 10, top y = 0) */}
      <group name="fraction-far-cliff">
        <mesh position={[0, -4.4, -bridgeLengthM - 5.1]} receiveShadow>
          <boxGeometry args={[15.0, 3.2, 10.2]} />
          <meshStandardMaterial color="#9e3e22" roughness={0.92} />
        </mesh>
        <mesh position={[0, -2.0, -bridgeLengthM - 5.05]} receiveShadow>
          <boxGeometry args={[14.2, 2.0, 10.1]} />
          <meshStandardMaterial color="#c2512c" roughness={0.88} />
        </mesh>
        <mesh position={[0, -0.5, -bridgeLengthM - 5.0]} receiveShadow>
          <boxGeometry args={[13.4, 1.0, 10.0]} />
          <meshStandardMaterial color="#d46a3e" roughness={0.85} />
        </mesh>
        {/* Far trail & celebratory finish pad */}
        <mesh
          position={[0, 0.02, -bridgeLengthM - 2.6]}
          rotation={[-Math.PI / 2, 0, 0]}
        >
          <planeGeometry args={[3.8, 4.8]} />
          <meshStandardMaterial
            color={isExact ? "#10b981" : "#92400e"}
            emissive={isExact ? "#10b981" : "#000000"}
            emissiveIntensity={isExact ? 0.55 : 0}
            roughness={0.8}
          />
        </mesh>
        {/* Finish Trail Flags */}
        {[-2.05, 2.05].map((xFlag, i) => (
          <group key={i} position={[xFlag, 0, -bridgeLengthM - 1.2]}>
            <mesh position={[0, 1.15, 0]}>
              <cylinderGeometry args={[0.04, 0.04, 2.3, 8]} />
              <meshStandardMaterial color="#1e293b" />
            </mesh>
            <mesh position={[xFlag < 0 ? 0.38 : -0.38, 1.98, 0]}>
              <boxGeometry args={[0.72, 0.42, 0.05]} />
              <meshStandardMaterial
                color={isExact ? "#22c55e" : "#f59e0b"}
                emissive={isExact ? "#10b981" : "#d97706"}
                emissiveIntensity={isExact ? 0.8 : 0.35}
              />
            </mesh>
          </group>
        ))}
      </group>

      {/* Desert Boulders flanking cliffs & creek banks */}
      {[
        { pos: [-5.2, 0.45, 2.4] as [number, number, number], r: 0.78 },
        { pos: [5.4, 0.52, 3.6] as [number, number, number], r: 0.92 },
        { pos: [-4.8, 0.42, -bridgeLengthM - 2.4] as [number, number, number], r: 0.85 },
        { pos: [5.1, 0.48, -bridgeLengthM - 3.2] as [number, number, number], r: 0.8 },
        { pos: [-6.4, -5.2, -bridgeLengthM * 0.35] as [number, number, number], r: 1.15 },
        { pos: [6.8, -5.1, -bridgeLengthM * 0.68] as [number, number, number], r: 1.25 }
      ].map((b, idx) => (
        <mesh key={idx} position={b.pos} rotation={[0.3 * idx, 0.7 * idx, 0.2]}>
          <dodecahedronGeometry args={[b.r, 0]} />
          <meshStandardMaterial color="#a84626" roughness={0.94} />
        </mesh>
      ))}

      {/* Distant Red-Rock Canyon Buttes */}
      <mesh position={[-20, 1.5, -bridgeLengthM * 0.55]}>
        <boxGeometry args={[10, 15, 14]} />
        <meshStandardMaterial color="#b85332" roughness={0.94} />
      </mesh>
      <mesh position={[22, 0.8, -bridgeLengthM * 0.45]}>
        <boxGeometry args={[12, 13.5, 15]} />
        <meshStandardMaterial color="#a94729" roughness={0.94} />
      </mesh>

      {/* Bridge Side Stringer Beams, Timber Abutment Towers & Suspension Cable Rails */}
      {[-1.58, 1.58].map((xSide, sideIdx) => (
        <group key={sideIdx}>
          {/* Longitudinal Steel-Timber Stringer */}
          <mesh position={[xSide, -0.14, -bridgeLengthM * 0.5]}>
            <boxGeometry args={[0.16, 0.2, bridgeLengthM + 0.4]} />
            <meshStandardMaterial color="#78350f" roughness={0.85} />
          </mesh>
          {/* Start & Far Timber Abutment Posts */}
          {[0.1, -bridgeLengthM - 0.1].map((zPost, pIdx) => (
            <mesh key={pIdx} position={[xSide * 1.04, 0.78, zPost]}>
              <boxGeometry args={[0.2, 1.7, 0.2]} />
              <meshStandardMaterial color="#7c2d12" roughness={0.88} />
            </mesh>
          ))}
          {/* Upper Suspension Cable Rail */}
          <mesh
            position={[xSide * 1.04, 1.02, -bridgeLengthM * 0.5]}
            rotation={[Math.PI / 2, 0, 0]}
          >
            <cylinderGeometry args={[0.024, 0.024, bridgeLengthM + 0.2, 8]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.75} roughness={0.28} />
          </mesh>
          {/* Mid Guard Cable */}
          <mesh
            position={[xSide * 1.04, 0.52, -bridgeLengthM * 0.5]}
            rotation={[Math.PI / 2, 0, 0]}
          >
            <cylinderGeometry args={[0.016, 0.016, bridgeLengthM + 0.2, 8]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.32} />
          </mesh>
        </group>
      ))}

      {/* Dark Wooden Divider Ribs marking EVERY 1/denominator Boundary! */}
      {dividerBoundaries.map((zRib, idx) => {
        const isTargetMark = idx === safeTarget;
        return (
          <group key={idx} position={[0, 0, zRib]}>
            <mesh position={[0, -0.02, 0]}>
              <boxGeometry args={[3.24, 0.16, isTargetMark ? 0.11 : 0.065]} />
              <meshStandardMaterial
                color={isTargetMark ? (isExact ? "#10b981" : "#facc15") : "#451a03"}
                emissive={isTargetMark ? (isExact ? "#10b981" : "#f59e0b") : "#000000"}
                emissiveIntensity={isTargetMark ? 0.9 : 0}
                roughness={0.6}
              />
            </mesh>
            {/* Side cable vertical dropper stanchions at every slot rib */}
            {[-1.64, 1.64].map((xDrop, dIdx) => (
              <mesh key={dIdx} position={[xDrop, 0.5, 0]}>
                <cylinderGeometry args={[0.014, 0.014, 1.04, 6]} />
                <meshStandardMaterial
                  color={isTargetMark ? "#fde047" : "#64748b"}
                  metalness={0.65}
                  roughness={0.35}
                />
              </mesh>
            ))}
          </group>
        );
      })}

      {/* 3D Fraction Grid Slots: Existing Oak, Glowing Student Planks, Red Gap Markers, or Post-Target Catwalk */}
      {slots.map((slot) => {
        const plankLen = Math.max(0.18, slotLen - 0.1);
        if (slot.kind === "existing") {
          return (
            <mesh key={slot.idx} position={[0, -0.04, slot.zCenter]} receiveShadow>
              <boxGeometry args={[2.86, 0.12, plankLen]} />
              <meshStandardMaterial color="#b45309" roughness={0.78} />
            </mesh>
          );
        }
        if (slot.kind === "student") {
          return (
            <group key={slot.idx} position={[0, -0.03, slot.zCenter]}>
              <mesh receiveShadow>
                <boxGeometry args={[2.88, 0.13, plankLen]} />
                <meshStandardMaterial
                  color={isExact ? "#10b981" : "#0ea5e9"}
                  emissive={isExact ? "#059669" : "#0284c7"}
                  emissiveIntensity={isExact ? 0.55 : 0.42}
                  roughness={0.38}
                />
              </mesh>
              {/* Crisp top timber highlight edge */}
              <mesh position={[0, 0.072, 0]}>
                <boxGeometry args={[2.76, 0.014, plankLen * 0.86]} />
                <meshStandardMaterial
                  color={isExact ? "#6ee7b7" : "#7dd3fc"}
                  emissive={isExact ? "#34d399" : "#38bdf8"}
                  emissiveIntensity={0.5}
                />
              </mesh>
            </group>
          );
        }
        if (slot.kind === "gap") {
          // Subtle translucent red dashed outline over open canyon water!
          return (
            <group key={slot.idx} position={[0, 0.01, slot.zCenter]}>
              <mesh rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[2.68, plankLen * 0.88]} />
                <meshStandardMaterial
                  color="#ef4444"
                  emissive="#dc2626"
                  emissiveIntensity={0.45}
                  transparent
                  opacity={0.18}
                  side={THREE.DoubleSide}
                />
              </mesh>
              {/* Dashed side & center warning bars */}
              {[-1.25, 0, 1.25].map((xBar, bIdx) => (
                <mesh key={bIdx} position={[xBar, 0.02, 0]}>
                  <boxGeometry args={[0.08, 0.035, plankLen * 0.55]} />
                  <meshStandardMaterial
                    color="#f87171"
                    emissive="#ef4444"
                    emissiveIntensity={0.85}
                    transparent
                    opacity={0.78}
                  />
                </mesh>
              ))}
            </group>
          );
        }
        // Post-target steel catwalk when targetNum < denominator (equivalent/compound modes)
        return (
          <mesh key={slot.idx} position={[0, -0.05, slot.zCenter]} receiveShadow>
            <boxGeometry args={[2.82, 0.1, plankLen]} />
            <meshStandardMaterial
              color="#64748b"
              metalness={0.35}
              roughness={0.7}
              transparent
              opacity={0.78}
            />
          </mesh>
        );
      })}

      {/* Overflow Planks visibly stacked upward into a bright orange-red pile at target boundary! */}
      {overflowPlanks.length > 0 && (
        <group position={[0, 0, targetBoundaryZ + 0.35]}>
          {overflowPlanks.map((ov) => (
            <mesh
              key={ov.idx}
              position={[ov.xOff, ov.y, 0]}
              rotation={[0, ov.rotY, ov.rotZ]}
            >
              <boxGeometry args={[2.72, 0.16, Math.min(1.15, Math.max(0.45, slotLen * 0.85))]} />
              <meshStandardMaterial
                color={ov.idx % 2 === 0 ? "#f97316" : "#ef4444"}
                emissive={ov.idx % 2 === 0 ? "#ea580c" : "#dc2626"}
                emissiveIntensity={0.62}
                roughness={0.4}
              />
            </mesh>
          ))}
        </group>
      )}

      {/* Sleek Glowing Translucent Equivalent / Helper Guide Beams at x = -2.2, y = 0.65 */}
      {modeCode === 1 && helperALen > 0.05 && (
        <group name="fraction-equivalent-guide-beam">
          {/* Reference rail spanning whole bridge */}
          <mesh position={[-2.25, 0.65, -bridgeLengthM * 0.5]}>
            <boxGeometry args={[0.12, 0.08, bridgeLengthM]} />
            <meshStandardMaterial
              color="#94a3b8"
              transparent
              opacity={0.32}
            />
          </mesh>
          {/* Glowing Golden Guide Beam matching helperFracANum / helperFracADen */}
          <mesh position={[-2.25, 0.65, -helperALen * 0.5]}>
            <boxGeometry args={[0.32, 0.24, helperALen]} />
            <meshStandardMaterial
              color="#fbbf24"
              emissive="#f59e0b"
              emissiveIntensity={0.85}
              transparent
              opacity={0.82}
            />
          </mesh>
          {/* End-cap alignment laser bar connecting guide beam to bridge target line */}
          <mesh position={[-1.12, 0.55, -helperALen]}>
            <boxGeometry args={[2.45, 0.05, 0.05]} />
            <meshStandardMaterial
              color="#fde047"
              emissive="#facc15"
              emissiveIntensity={1.1}
              transparent
              opacity={0.85}
            />
          </mesh>
        </group>
      )}

      {modeCode === 2 && (helperALen > 0.05 || helperBLen > 0.05) && (
        <group name="fraction-unlike-sum-guide-beams">
          {/* Helper Beam A (gold) */}
          {helperALen > 0.05 && (
            <mesh position={[-2.25, 0.65, -helperALen * 0.5]}>
              <boxGeometry args={[0.3, 0.22, Math.max(0.1, helperALen - 0.06)]} />
              <meshStandardMaterial
                color="#fbbf24"
                emissive="#f59e0b"
                emissiveIntensity={0.8}
                transparent
                opacity={0.82}
              />
            </mesh>
          )}
          {/* Helper Beam B (violet) stacked immediately after A */}
          {helperBLen > 0.05 && (
            <mesh position={[-2.25, 0.65, -helperALen - helperBLen * 0.5]}>
              <boxGeometry args={[0.3, 0.22, Math.max(0.1, helperBLen - 0.06)]} />
              <meshStandardMaterial
                color="#a855f7"
                emissive="#9333ea"
                emissiveIntensity={0.8}
                transparent
                opacity={0.82}
              />
            </mesh>
          )}
          {/* Remaining gap highlight rail */}
          <mesh
            position={[
              -2.25,
              0.65,
              -(helperALen + helperBLen) -
                Math.max(0.05, bridgeLengthM - helperALen - helperBLen) * 0.5
            ]}
          >
            <boxGeometry
              args={[
                0.16,
                0.12,
                Math.max(0.1, bridgeLengthM - helperALen - helperBLen)
              ]}
            />
            <meshStandardMaterial
              color="#38bdf8"
              emissive="#0ea5e9"
              emissiveIntensity={0.55}
              transparent
              opacity={0.48}
            />
          </mesh>
        </group>
      )}

      {modeCode === 3 && compoundProdLen > 0.05 && (
        <group name="fraction-compound-product-guide-beams">
          {/* Outer Fraction A Beam (soft gold, slightly above) */}
          {helperALen > 0.05 && (
            <mesh position={[-2.35, 1.02, -helperALen * 0.5]}>
              <boxGeometry args={[0.22, 0.16, helperALen]} />
              <meshStandardMaterial
                color="#fbbf24"
                emissive="#f59e0b"
                emissiveIntensity={0.55}
                transparent
                opacity={0.5}
              />
            </mesh>
          )}
          {/* Inner Compound Product Beam A × B (bright cyan-emerald) */}
          <mesh position={[-2.2, 0.65, -compoundProdLen * 0.5]}>
            <boxGeometry args={[0.34, 0.24, compoundProdLen]} />
            <meshStandardMaterial
              color="#22d3ee"
              emissive="#06b6d4"
              emissiveIntensity={0.9}
              transparent
              opacity={0.85}
            />
          </mesh>
          <mesh position={[-1.1, 0.55, -compoundProdLen]}>
            <boxGeometry args={[2.4, 0.05, 0.05]} />
            <meshStandardMaterial
              color="#67e8f9"
              emissive="#06b6d4"
              emissiveIntensity={1.1}
              transparent
              opacity={0.85}
            />
          </mesh>
        </group>
      )}
    </group>
  );
};

// ============================================================================
// 9. SnowLab — Alpine Balance Algebra Gondola Stage (`snow-algebra-gondola`)
// ============================================================================

const MysteryXCrate: React.FC<{ position: [number, number, number] }> = ({
  position
}) => (
  <group position={position}>
    {/* Glowing Cyan Core Crate */}
    <mesh castShadow>
      <boxGeometry args={[0.46, 0.46, 0.46]} />
      <meshStandardMaterial
        color="#06b6d4"
        emissive="#0891b2"
        emissiveIntensity={0.48}
        roughness={0.28}
        metalness={0.18}
      />
    </mesh>
    {/* Glowing Gold Edge Frame Trim (top, bottom, and X-cross front bar!) */}
    <mesh position={[0, 0.22, 0]}>
      <boxGeometry args={[0.5, 0.05, 0.5]} />
      <meshStandardMaterial
        color="#facc15"
        emissive="#eab308"
        emissiveIntensity={0.65}
        metalness={0.5}
        roughness={0.25}
      />
    </mesh>
    <mesh position={[0, -0.22, 0]}>
      <boxGeometry args={[0.5, 0.05, 0.5]} />
      <meshStandardMaterial
        color="#facc15"
        emissive="#eab308"
        emissiveIntensity={0.5}
        metalness={0.5}
        roughness={0.25}
      />
    </mesh>
    {/* Glowing Gold "X" emblem on front face */}
    <mesh position={[0, 0, 0.24]} rotation={[0, 0, Math.PI / 4]}>
      <boxGeometry args={[0.34, 0.055, 0.03]} />
      <meshStandardMaterial
        color="#fef08a"
        emissive="#facc15"
        emissiveIntensity={0.95}
      />
    </mesh>
    <mesh position={[0, 0, 0.24]} rotation={[0, 0, -Math.PI / 4]}>
      <boxGeometry args={[0.34, 0.055, 0.03]} />
      <meshStandardMaterial
        color="#fef08a"
        emissive="#facc15"
        emissiveIntensity={0.95}
      />
    </mesh>
  </group>
);

const BalancePanContents: React.FC<{
  xCount: number;
  constWeight: number;
  wavePhase: number;
}> = ({ xCount, constWeight, wavePhase }) => {
  const safeCrates = Math.min(8, Math.max(0, Math.round(Math.abs(xCount))));
  const cratePositions = useMemo(() => {
    const arr: [number, number, number][] = [];
    for (let i = 0; i < safeCrates; i++) {
      const col = i % 2;
      const layer = Math.floor(i / 2) % 2;
      const depthIdx = Math.floor(i / 4);
      const x = -0.68 + col * 0.54;
      const y = 0.29 + layer * 0.49;
      const z = depthIdx === 0 ? 0.26 : -0.28;
      arr.push([x, y, z]);
    }
    return arr;
  }, [safeCrates]);

  // Represent positive known constant weight using neatly stacked amber slabs (5 kg slabs + 1 kg blocks)
  const weightBlocks = useMemo(() => {
    if (constWeight <= 0) return [];
    const total = Math.round(constWeight);
    const fives = Math.min(8, Math.floor(total / 5));
    const ones = Math.min(8, total - fives * 5);
    const blocks: { pos: [number, number, number]; size: [number, number, number]; heavy: boolean }[] = [];
    for (let i = 0; i < fives; i++) {
      const col = i % 2;
      const stack = Math.floor(i / 2);
      blocks.push({
        pos: [0.46 + col * 0.44, 0.14 + stack * 0.22, 0.14],
        size: [0.38, 0.19, 0.52],
        heavy: true
      });
    }
    for (let i = 0; i < ones; i++) {
      const col = i % 2;
      const stack = Math.floor(i / 2);
      blocks.push({
        pos: [0.48 + col * 0.34, 0.11 + stack * 0.17, -0.36],
        size: [0.26, 0.14, 0.26],
        heavy: false
      });
    }
    return blocks;
  }, [constWeight]);

  // Represent negative constant weight using cute floating sky-blue lift balloons tugging upward!
  const balloons = useMemo(() => {
    if (constWeight >= 0) return [];
    const count = clamp(Math.ceil(Math.abs(constWeight) / 3), 1, 6);
    const arr: { x: number; z: number; h: number; phase: number }[] = [];
    for (let i = 0; i < count; i++) {
      const angle = (i / Math.max(1, count)) * Math.PI * 1.4 - 0.7;
      arr.push({
        x: 0.45 + Math.cos(angle) * 0.38,
        z: Math.sin(angle) * 0.38,
        h: 1.55 + (i % 3) * 0.28,
        phase: i * 1.15
      });
    }
    return arr;
  }, [constWeight]);

  return (
    <group>
      {/* Mystery x Crates */}
      {cratePositions.map((pos, idx) => (
        <MysteryXCrate key={`x-${idx}`} position={pos} />
      ))}

      {/* Positive Known Weight Blocks (Amber) */}
      {weightBlocks.map((blk, idx) => (
        <mesh key={`w-${idx}`} position={blk.pos} castShadow>
          <boxGeometry args={blk.size} />
          <meshStandardMaterial
            color={blk.heavy ? "#d97706" : "#f59e0b"}
            emissive={blk.heavy ? "#b45309" : "#d97706"}
            emissiveIntensity={0.22}
            roughness={0.35}
            metalness={0.25}
          />
        </mesh>
      ))}

      {/* Negative Constant Lift Balloons (Sky-Blue) */}
      {balloons.map((b, idx) => {
        const bob = Math.sin(wavePhase * 3.0 + b.phase) * 0.08;
        return (
          <group key={`b-${idx}`} position={[b.x, 0, b.z]}>
            {/* Taut Balloon String */}
            <mesh position={[0, (b.h + bob) * 0.5, 0]}>
              <cylinderGeometry args={[0.01, 0.01, b.h + bob, 6]} />
              <meshStandardMaterial color="#e2e8f0" />
            </mesh>
            {/* Glossy Sky-Blue Lift Balloon */}
            <mesh position={[0, b.h + bob + 0.22, 0]} scale={[1, 1.18, 1]}>
              <sphereGeometry args={[0.24, 16, 16]} />
              <meshStandardMaterial
                color="#38bdf8"
                emissive="#0284c7"
                emissiveIntensity={0.42}
                roughness={0.18}
                metalness={0.1}
              />
            </mesh>
          </group>
        );
      })}
    </group>
  );
};

const AlgebraGondolaStage: React.FC<{
  leftCoeffA: number;
  leftConstB: number;
  rightCoeffC: number;
  rightConstD: number;
  beamTiltRad: number;
  gondolaX: number;
  isBalanced: boolean;
  imbalanceAbs: number;
  wavePhase: number;
}> = ({
  leftCoeffA,
  leftConstB,
  rightCoeffC,
  rightConstD,
  beamTiltRad,
  gondolaX,
  isBalanced,
  imbalanceAbs,
  wavePhase
}) => {
  const lampColor = isBalanced
    ? "#10b981"
    : imbalanceAbs <= 4
      ? "#f59e0b"
      : "#ef4444";

  return (
    <group name="snow-algebra-gondola-stage">
      {/* Expansive Snowy Alpine Summit Plateau */}
      <mesh position={[0, -0.2, -3.5]} receiveShadow>
        <boxGeometry args={[74, 0.4, 56]} />
        <meshStandardMaterial color="#eef6ff" roughness={0.84} />
      </mesh>

      {/* Distant Snow-Capped Alpine Peaks */}
      {[
        { pos: [-16, 6.2, -21] as [number, number, number], r: 10, h: 13 },
        { pos: [2, 8.2, -25] as [number, number, number], r: 13, h: 17 },
        { pos: [19, 6.8, -22] as [number, number, number], r: 11, h: 14 }
      ].map((m, idx) => (
        <group key={idx} position={m.pos}>
          <mesh>
            <coneGeometry args={[m.r, m.h, 6]} />
            <meshStandardMaterial color="#94a3b8" roughness={0.88} />
          </mesh>
          <mesh position={[0, m.h * 0.28, 0]}>
            <coneGeometry args={[m.r * 0.46, m.h * 0.46, 6]} />
            <meshStandardMaterial color="#f8fafc" roughness={0.65} />
          </mesh>
        </group>
      ))}

      {/* Crisp Alpine Pine Trees */}
      <AlpinePineTree position={[-9.2, 0, -1.6]} scale={1.25} />
      <AlpinePineTree position={[9.4, 0, -2.0]} scale={1.3} />
      <AlpinePineTree position={[-12.2, 0, -7.8]} scale={1.45} />
      <AlpinePineTree position={[12.0, 0, -8.2]} scale={1.4} />
      <AlpinePineTree position={[-7.8, 0, 3.8]} scale={1.05} />
      <AlpinePineTree position={[8.0, 0, 3.6]} scale={1.1} />

      {/* Central Steel Fulcrum A-Frame Tower & Concrete Pedestal */}
      <group name="algebra-fulcrum-tower" position={[0, 0, 0]}>
        {/* Pedestal Deck */}
        <mesh position={[0, 0.2, 0]} receiveShadow>
          <boxGeometry args={[4.4, 0.4, 2.8]} />
          <meshStandardMaterial color="#475569" roughness={0.78} />
        </mesh>
        {/* Twin Steel A-Frame Legs */}
        {[-0.85, 0.85].map((xBase, i) => (
          <group key={i}>
            <mesh
              position={[xBase * 0.55, 1.65, 0.52]}
              rotation={[0.16, 0, xBase < 0 ? -0.26 : 0.26]}
            >
              <boxGeometry args={[0.24, 3.0, 0.22]} />
              <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.32} />
            </mesh>
            <mesh
              position={[xBase * 0.55, 1.65, -0.52]}
              rotation={[-0.16, 0, xBase < 0 ? -0.26 : 0.26]}
            >
              <boxGeometry args={[0.24, 3.0, 0.22]} />
              <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.32} />
            </mesh>
          </group>
        ))}
        {/* Horizontal Cross Brace */}
        <mesh position={[0, 1.55, 0]}>
          <boxGeometry args={[1.35, 0.16, 1.15]} />
          <meshStandardMaterial color="#64748b" metalness={0.6} roughness={0.35} />
        </mesh>
        {/* Fulcrum Pivot Axle Hub */}
        <mesh position={[0, 3.1, 0]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.34, 0.34, 1.35, 20]} />
          <meshStandardMaterial color="#cbd5e1" metalness={0.8} roughness={0.22} />
        </mesh>

        {/* Center Level Indicator Lamp (Emerald when level, Amber/Red when tilted!) */}
        <group position={[0, 3.78, 0]}>
          <mesh position={[0, -0.26, 0]}>
            <cylinderGeometry args={[0.09, 0.14, 0.36, 12]} />
            <meshStandardMaterial color="#1e293b" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh>
            <sphereGeometry args={[0.26, 18, 18]} />
            <meshStandardMaterial
              color={lampColor}
              emissive={lampColor}
              emissiveIntensity={isBalanced ? 1.35 : 0.85}
              roughness={0.2}
            />
          </mesh>
          {/* Glowing Level Ring */}
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <torusGeometry args={[0.38, 0.04, 10, 24]} />
            <meshStandardMaterial
              color={lampColor}
              emissive={lampColor}
              emissiveIntensity={isBalanced ? 1.1 : 0.45}
            />
          </mesh>
        </group>
      </group>

      {/* Giant 3D Pivoting Balance Beam (length = 10 m) */}
      <group
        name="algebra-balance-beam"
        position={[0, 3.1, 0]}
        rotation={[0, 0, beamTiltRad]}
      >
        {/* Main Brushed-Steel I-Beam */}
        <mesh castShadow>
          <boxGeometry args={[10.0, 0.28, 0.56]} />
          <meshStandardMaterial color="#e2e8f0" metalness={0.72} roughness={0.26} />
        </mesh>
        {/* Glowing Top Alignment Strip */}
        <mesh position={[0, 0.16, 0]}>
          <boxGeometry args={[9.8, 0.05, 0.24]} />
          <meshStandardMaterial
            color={isBalanced ? "#10b981" : "#38bdf8"}
            emissive={isBalanced ? "#10b981" : "#0ea5e9"}
            emissiveIntensity={isBalanced ? 0.95 : 0.45}
          />
        </mesh>
        {/* Vertical Spirit-Level Pointer Needle */}
        <mesh position={[0, 0.38, 0.31]}>
          <coneGeometry args={[0.1, 0.34, 8]} />
          <meshStandardMaterial
            color={lampColor}
            emissive={lampColor}
            emissiveIntensity={0.85}
          />
        </mesh>

        {/* Left Pan Anchor & Counter-Rotated Hanging Pan (x = -4.2) */}
        <group position={[-4.2, -0.1, 0]} rotation={[0, 0, -beamTiltRad]}>
          {/* Twin Suspension Steel Cables */}
          {[-0.9, 0.9].map((xC, i) => (
            <mesh
              key={i}
              position={[xC * 0.5, -0.72, 0]}
              rotation={[0, 0, xC < 0 ? -0.32 : 0.32]}
            >
              <cylinderGeometry args={[0.025, 0.025, 1.56, 8]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.75} roughness={0.25} />
            </mesh>
          ))}
          {/* Wide Metallic Left Tray */}
          <group position={[0, -1.45, 0]}>
            <mesh receiveShadow>
              <boxGeometry args={[2.55, 0.14, 1.65]} />
              <meshStandardMaterial color="#334155" metalness={0.55} roughness={0.38} />
            </mesh>
            {/* Glowing Left Pan Rim */}
            <mesh position={[0, 0.08, 0.8]}>
              <boxGeometry args={[2.55, 0.06, 0.06]} />
              <meshStandardMaterial
                color="#38bdf8"
                emissive="#0ea5e9"
                emissiveIntensity={0.65}
              />
            </mesh>
            <BalancePanContents
              xCount={leftCoeffA}
              constWeight={leftConstB}
              wavePhase={wavePhase}
            />
          </group>
        </group>

        {/* Right Pan Anchor & Counter-Rotated Hanging Pan (x = +4.2) */}
        <group position={[4.2, -0.1, 0]} rotation={[0, 0, -beamTiltRad]}>
          {[-0.9, 0.9].map((xC, i) => (
            <mesh
              key={i}
              position={[xC * 0.5, -0.72, 0]}
              rotation={[0, 0, xC < 0 ? -0.32 : 0.32]}
            >
              <cylinderGeometry args={[0.025, 0.025, 1.56, 8]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.75} roughness={0.25} />
            </mesh>
          ))}
          {/* Wide Metallic Right Tray */}
          <group position={[0, -1.45, 0]}>
            <mesh receiveShadow>
              <boxGeometry args={[2.55, 0.14, 1.65]} />
              <meshStandardMaterial color="#334155" metalness={0.55} roughness={0.38} />
            </mesh>
            {/* Glowing Right Pan Rim */}
            <mesh position={[0, 0.08, 0.8]}>
              <boxGeometry args={[2.55, 0.06, 0.06]} />
              <meshStandardMaterial
                color="#f59e0b"
                emissive="#d97706"
                emissiveIntensity={0.65}
              />
            </mesh>
            <BalancePanContents
              xCount={rightCoeffC}
              constWeight={rightConstD}
              wavePhase={wavePhase}
            />
          </group>
        </group>
      </group>

      {/* Alpine Gondola Cable & Panoramic Cabin stretching behind the scale (z = -4.5) */}
      <group name="alpine-gondola-system" position={[0, 0, -4.5]}>
        {/* Left & Right Gondola Lift Towers */}
        {[-10.5, 10.5].map((xTower, idx) => (
          <group key={idx} position={[xTower, 0, 0]}>
            <mesh position={[0, 3.45, 0]}>
              <cylinderGeometry args={[0.22, 0.36, 6.9, 12]} />
              <meshStandardMaterial color="#475569" metalness={0.65} roughness={0.35} />
            </mesh>
            {/* Crossarm & Sheave Pulley */}
            <mesh position={[0, 6.7, 0]}>
              <boxGeometry args={[1.4, 0.24, 0.55]} />
              <meshStandardMaterial color="#dc2626" roughness={0.4} />
            </mesh>
            <mesh position={[0, 6.7, 0.32]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.38, 0.38, 0.14, 16]} />
              <meshStandardMaterial color="#facc15" metalness={0.5} roughness={0.3} />
            </mesh>
          </group>
        ))}

        {/* Taut Overhead Steel Haul Cable */}
        <mesh position={[0, 6.72, 0]} rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.045, 0.045, 22.0, 10]} />
          <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
        </mesh>

        {/* Moving Alpine Gondola Cabin (glides x: -7 -> +7 when balanced!) */}
        <group position={[gondolaX, 0, 0]}>
          {/* Cable Grip & Hanger Arm */}
          <mesh position={[0, 6.72, 0]}>
            <boxGeometry args={[0.52, 0.22, 0.26]} />
            <meshStandardMaterial color="#facc15" metalness={0.55} roughness={0.3} />
          </mesh>
          <mesh position={[0, 6.22, 0]}>
            <cylinderGeometry args={[0.055, 0.055, 1.0, 10]} />
            <meshStandardMaterial color="#334155" metalness={0.75} roughness={0.28} />
          </mesh>
          {/* Cabin Roof */}
          <mesh position={[0, 5.72, 0]}>
            <boxGeometry args={[2.05, 0.14, 1.45]} />
            <meshStandardMaterial
              color={isBalanced ? "#10b981" : "#dc2626"}
              emissive={isBalanced ? "#059669" : "#991b1b"}
              emissiveIntensity={isBalanced ? 0.38 : 0.15}
              roughness={0.32}
            />
          </mesh>
          {/* Cabin Lower Hull */}
          <mesh position={[0, 4.18, 0]}>
            <boxGeometry args={[2.05, 0.72, 1.45]} />
            <meshStandardMaterial color="#dc2626" roughness={0.35} />
          </mesh>
          {/* Crisp White Racing Stripe */}
          <mesh position={[0, 4.42, 0.74]}>
            <boxGeometry args={[2.06, 0.14, 0.03]} />
            <meshStandardMaterial color="#f8fafc" roughness={0.3} />
          </mesh>
          {/* Corner Window Pillars (open panoramic glass so SkierRider is clearly visible inside!) */}
          {[
            [-0.96, 0.66],
            [0.96, 0.66],
            [-0.96, -0.66],
            [0.96, -0.66]
          ].map(([px, pz], idx) => (
            <mesh key={idx} position={[px, 5.1, pz]}>
              <boxGeometry args={[0.09, 1.15, 0.09]} />
              <meshStandardMaterial color="#1e293b" metalness={0.65} roughness={0.3} />
            </mesh>
          ))}
          {/* Translucent Glass Back Wall */}
          <mesh position={[0, 5.1, -0.68]}>
            <boxGeometry args={[1.88, 1.1, 0.04]} />
            <meshStandardMaterial
              color="#bae6fd"
              transparent
              opacity={0.38}
              roughness={0.12}
            />
          </mesh>
        </group>
      </group>
    </group>
  );
};

// ============================================================================
// Core 120 Hz Physics Simulation + R3F Scene Content
// ============================================================================

interface SimRuntime {
  status: "ready" | "running" | "finished";
  simTime: number;
  phase: "approach" | "pop" | "airborne" | "landed" | "carve" | "float";
  phaseTimer: number;
  body: BallisticBody;
  pose: LabPose;
  apexY: number;
  lipSpeedMs: number;
  landingZ: number;
  dropCrossZ: number | null;
  wavePhase: number;
  beamTiltRad: number;
  gondolaX: number;
  predictedPoints: Vec3[];
  actualTrail: Vec3[];
  trailAccum: number;
  forces: ForceEntry[];
  energy: EnergySnapshot;
  outcome: LabRunOutcome | null;
  liveMetrics: { label: string; value: string }[];
  replayNormalized: number;
  isScrubbing: boolean;
  lastChallenge: ChallengeSpec;
  lastChallengeId: ChallengeId;
  lastSendNonce: number;
  lastResetNonce: number;
  lastScrubNonce: number;
  hudEmitAccum: number;
}

const LabSceneContent: React.FC = () => {
  const cfg = useSyncExternalStore(labStore.subscribe, labStore.getSnapshot);
  const { camera } = useThree();

  const registryRef = useRef<ForceRegistry>(new ForceRegistry(60));
  const energyRef = useRef<EnergyTracker>(new EnergyTracker(0));
  const replayRef = useRef<ReplayBuffer<LabPose>>(
    new ReplayBuffer<LabPose>({ sampleHz: 30, maxDurationSec: 20 })
  );

  const simRef = useRef<SimRuntime>({
    status: "ready",
    simTime: 0,
    phase: "approach",
    phaseTimer: 0,
    body: {
      x: 0,
      y: 1.8,
      z: 3.2,
      vx: 0,
      vy: 0,
      vz: 0,
      massKg: 60,
      dragAreaCdA: 0.35,
      airDensity: 1.225
    },
    pose: { ...DEFAULT_POSE },
    apexY: 0,
    lipSpeedMs: 0,
    landingZ: 0,
    dropCrossZ: null,
    wavePhase: 0,
    beamTiltRad: 0,
    gondolaX: -7.0,
    predictedPoints: [],
    actualTrail: [],
    trailAccum: 0,
    forces: [],
    energy: { ...DEFAULT_ENERGY },
    outcome: null,
    liveMetrics: [],
    replayNormalized: 0,
    isScrubbing: false,
    lastChallenge: cfg.challenge,
    lastChallengeId: cfg.challengeId,
    lastSendNonce: cfg.sendNonce,
    lastResetNonce: cfg.resetNonce,
    lastScrubNonce: cfg.scrubNonce,
    hudEmitAccum: 0
  });

  // React render snapshot for overlay / rider / props updated at ~30 Hz (never remounts Canvas!)
  const [renderFrame, setRenderFrame] = React.useState<{
    pose: LabPose;
    forces: ForceEntry[];
    predictedPoints: Vec3[];
    actualTrail: Vec3[];
    massKg: number;
  }>({
    pose: { ...DEFAULT_POSE },
    forces: [],
    predictedPoints: [],
    actualTrail: [],
    massKg: 60
  });

  const pushTelemetryToReact = React.useCallback(
    (forceImmediate = false) => {
      const sim = simRef.current;
      const replay = replayRef.current;
      const massKg = sim.body.massKg;

      setRenderFrame({
        pose: { ...sim.pose },
        forces: sim.forces,
        predictedPoints: sim.predictedPoints,
        actualTrail: sim.actualTrail,
        massKg
      });

      if (forceImmediate || labStore.onTelemetry) {
        labStore.onTelemetry?.({
          simTime: sim.simTime,
          status: sim.status,
          forces: sim.forces,
          energy: { ...sim.energy },
          pose: { ...sim.pose },
          replayCount: replay.length,
          replayDuration: replay.duration,
          replayNormalized: sim.replayNormalized,
          outcome: sim.outcome,
          liveMetrics: sim.liveMetrics,
          massKg
        });
      }
    },
    []
  );

  // Initialize / Reset scene state for the active challenge
  const resetSimulation = React.useCallback(
    (nextCfg: BridgeConfig, resetCam = false) => {
      const sim = simRef.current;
      const reg = registryRef.current;
      const energy = energyRef.current;
      const replay = replayRef.current;
      const planet = PLANET_PRESETS[nextCfg.planetId];
      const g = planet.gravityMs2;
      const ch = nextCfg.challenge;
      const p = ch.params;
      const massKg = getMassForChallenge(ch);

      replay.clear();
      reg.clear(massKg);
      sim.status = "ready";
      sim.simTime = 0;
      sim.phase = "approach";
      sim.phaseTimer = 0;
      sim.apexY = 0;
      sim.lipSpeedMs = 0;
      sim.landingZ = 0;
      sim.dropCrossZ = null;
      sim.predictedPoints = [];
      sim.actualTrail = [];
      sim.trailAccum = 0;

      // Compute live Predicted Flight Arc immediately so kids see the dotted trajectory & landing ring while sliding!
      const previewDrag = nextCfg.fidelity === "arcade";
      const previewVal = nextCfg.userValue;
      switch (nextCfg.challengeId) {
        case "skate-10-stair-gap": {
          const dropM = p.dropM ?? 1.8;
          const gapM = p.gapM ?? 4.2;
          const stairCount = Math.max(4, Math.round(p.stairCount ?? 10));
          const pred = predictTrajectory(
            { x: 0, y: dropM, z: 0 },
            { x: 0, y: 0, z: -previewVal },
            g,
            {
              surfaceHeightFn: (_x, z) =>
                stairSurfaceY(z, dropM, gapM, stairCount),
              massKg,
              dragAreaCdA: 0.35,
              airDensity: planet.rhoKgM3,
              dragEnabled: previewDrag
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }
        case "skate-planet-ollie": {
          const launchVy = previewVal / massKg;
          const pred = predictTrajectory(
            { x: 0, y: 0, z: 0.95 },
            { x: 0, y: launchVy, z: -3.4 },
            g,
            {
              surfaceHeightFn: () => 0,
              massKg,
              dragAreaCdA: 0.35,
              airDensity: planet.rhoKgM3,
              dragEnabled: previewDrag
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }
        case "snow-park-sweet-spot": {
          const angleDeg = p.angleDeg ?? 30;
          const angleRad = (angleDeg * Math.PI) / 180;
          const sinA = Math.sin(angleRad);
          const cosA = Math.cos(angleRad);
          const pred = predictTrajectory(
            { x: 0, y: SNOW_KICKER_LIP_Y, z: 0 },
            { x: 0, y: previewVal * sinA, z: -previewVal * cosA },
            g,
            {
              surfaceHeightFn: () => SNOW_KICKER_LIP_Y,
              massKg,
              dragAreaCdA: 0.42,
              airDensity: planet.rhoKgM3,
              dragEnabled: previewDrag
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }
        case "snow-energy-drop": {
          const slopeDeg = p.slopeDeg ?? 30;
          const slopeRad = (slopeDeg * Math.PI) / 180;
          const sinS = Math.sin(slopeRad);
          const cosS = Math.cos(slopeRad);
          const maxRampD = Math.max(42, Math.ceil(ch.max + 4));
          const d = clamp(previewVal, 2, maxRampD - 1);
          const pts: Vec3[] = [];
          for (let i = 0; i <= 24; i++) {
            const frac = i / 24;
            const distRem = d * (1 - frac);
            pts.push({ x: 0, y: distRem * sinS, z: distRem * cosS });
          }
          sim.predictedPoints = pts;
          break;
        }
        case "bike-canyon-drop": {
          const dropM = p.dropM ?? 8.0;
          const gapM = p.gapM ?? 10.0;
          const catchSlopeDeg = p.catchSlopeDeg ?? 35;
          const { cliffY } = getBikeCanyonMetrics(dropM, gapM, catchSlopeDeg);
          const pred = predictTrajectory(
            { x: 0, y: cliffY, z: 0 },
            { x: 0, y: 0, z: -previewVal },
            g,
            {
              surfaceHeightFn: (_x, z) =>
                canyonSurfaceY(z, dropM, gapM, catchSlopeDeg),
              massKg,
              dragAreaCdA: 0.55,
              airDensity: planet.rhoKgM3,
              dragEnabled: previewDrag
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }
      }
      sim.outcome = null;
      sim.replayNormalized = 0;
      sim.isScrubbing = false;

      sim.body.massKg = massKg;
      sim.body.airDensity = planet.rhoKgM3;
      const activeSport = ch.sport;
      sim.body.dragAreaCdA =
        activeSport === "bike" ? 0.55 : activeSport === "snow" ? 0.42 : 0.35;
      sim.body.vx = 0;
      sim.body.vy = 0;
      sim.body.vz = 0;

      let refY = 0;
      let startX = 0;
      let startY = 0;
      let startZ = 0;
      let pitch = 0;

      switch (nextCfg.challengeId) {
        case "skate-10-stair-gap": {
          const dropM = p.dropM ?? 1.8;
          const gapM = p.gapM ?? 4.2;
          startY = dropM;
          startZ = 3.2;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Drop Δy", value: `${dropM.toFixed(2)} m` },
            { label: "Gap Δz", value: `${gapM.toFixed(2)} m` }
          ];
          break;
        }

        case "skate-planet-ollie": {
          const targetHeightM = p.targetHeightM ?? 0.54;
          startY = 0;
          startZ = 2.4;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Planet g", value: `${g.toFixed(2)} m/s²` },
            { label: "Rail Height", value: `${targetHeightM.toFixed(2)} m` }
          ];
          break;
        }

        case "snow-park-sweet-spot": {
          const angleDeg = p.angleDeg ?? 30;
          const targetRangeM = p.targetRangeM ?? 18.0;
          const angleRad = (angleDeg * Math.PI) / 180;
          const kickerRunZ = SNOW_KICKER_LIP_Y / Math.tan(angleRad);
          startY = 0;
          startZ = kickerRunZ;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Kicker Angle", value: `${angleDeg.toFixed(0)}°` },
            { label: "Target Range", value: `${targetRangeM.toFixed(1)} m` }
          ];
          break;
        }

        case "snow-energy-drop": {
          const slopeDeg = p.slopeDeg ?? 30;
          const targetSpeedMs = p.targetSpeedMs ?? 14.0;
          const slopeRad = (slopeDeg * Math.PI) / 180;
          const sinS = Math.sin(slopeRad);
          const cosS = Math.cos(slopeRad);
          const maxRampD = Math.max(42, Math.ceil(ch.max + 4));
          const d = clamp(nextCfg.userValue, 2, maxRampD - 1);
          startZ = d * cosS;
          startY = d * sinS;
          pitch = -slopeRad;
          refY = 0;
          computeInclinedPlaneForces(
            massKg,
            g,
            { x: 0, y: cosS, z: -sinS },
            0,
            0,
            0,
            reg
          );
          sim.liveMetrics = [
            { label: "Start Height", value: `${startY.toFixed(2)} m` },
            { label: "Target Speed", value: `${targetSpeedMs.toFixed(1)} m/s` }
          ];
          break;
        }

        case "surf-hollow-barrel": {
          const beachSlope = p.beachSlope ?? 0.11;
          const swellHeightM = p.swellHeightM ?? 2.0;
          const wave = computeAiryWavePhysics(
            swellHeightM,
            nextCfg.userValue,
            Math.max(1.5, swellHeightM),
            beachSlope,
            g
          );
          const heightScale = clamp(swellHeightM / 2.0, 0.72, 1.48);
          startX = -3.8;
          startY = 1.05 * heightScale;
          startZ = -1.65;
          refY = 0;
          reg.addForce({
            id: "surf_gravity",
            kind: "gravity",
            fx: 0,
            fy: -massKg * g,
            fz: 0,
            massKg,
            formula: "F_g = m·g",
            substituted: `F_g = ${massKg.toFixed(0)} × ${g.toFixed(2)} = ${(massKg * g).toFixed(1)} N`
          });
          reg.addForce({
            id: "surf_buoyancy",
            kind: "buoyancy",
            fx: 0,
            fy: massKg * g * 0.94,
            fz: -massKg * g * 0.34,
            massKg,
            formula: "F_B = ρ·V_sub·g",
            substituted: `Face support = ${(massKg * g).toFixed(1)} N`
          });
          sim.liveMetrics = [
            { label: "Iribarren ξ", value: wave.iribarrenNumber.toFixed(2) },
            { label: "Breaker", value: wave.breakerType.toUpperCase() },
            { label: "Wavelength L₀", value: `${wave.deepWavelengthM.toFixed(0)} m` },
            { label: "Phase c₀", value: `${wave.deepPhaseSpeedMs.toFixed(1)} m/s` }
          ];
          break;
        }

        case "surf-buoyancy-catch": {
          const targetSupportRatio = p.targetSupportRatio ?? 0.5;
          const rho = p.seawaterDensityKgM3 ?? SEAWATER_DENSITY_KG_M3;
          const buoy = computeSurfboardBuoyancy(
            nextCfg.userValue,
            massKg,
            rho,
            g
          );
          startY = clamp((buoy.supportRatio - targetSupportRatio) * 0.72, -0.38, 0.35);
          startZ = 0.6;
          refY = -0.5;
          reg.addForce({
            id: "buoy_gravity",
            kind: "gravity",
            fx: 0,
            fy: -buoy.weightN,
            fz: 0,
            massKg,
            formula: "F_g = m·g",
            substituted: `F_g = ${massKg.toFixed(0)} × ${g.toFixed(2)} = ${buoy.weightN.toFixed(1)} N`
          });
          reg.addForce({
            id: "buoy_archimedes",
            kind: "buoyancy",
            fx: 0,
            fy: buoy.buoyantForceN,
            fz: 0,
            massKg,
            formula: "F_B = ρ·V·g",
            substituted: `F_B = ${rho.toFixed(0)} × ${buoy.volumeM3.toFixed(4)} × ${g.toFixed(2)} = ${buoy.buoyantForceN.toFixed(1)} N`
          });
          sim.liveMetrics = [
            { label: "Support %", value: `${buoy.supportPercent.toFixed(1)}%` },
            { label: "Buoyancy F_B", value: `${buoy.buoyantForceN.toFixed(1)} N` },
            { label: "Weight F_g", value: `${buoy.weightN.toFixed(1)} N` }
          ];
          break;
        }

        case "bike-canyon-drop": {
          const dropM = p.dropM ?? 8.0;
          const gapM = p.gapM ?? 10.0;
          const catchSlopeDeg = p.catchSlopeDeg ?? 35;
          const { cliffY, catchLipY } = getBikeCanyonMetrics(
            dropM,
            gapM,
            catchSlopeDeg
          );
          startY = cliffY;
          startZ = 4.2;
          refY = catchLipY;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Drop Δy", value: `${dropM.toFixed(1)} m` },
            { label: "Canyon Gap", value: `${gapM.toFixed(1)} m` },
            { label: "Catch Slope", value: `${catchSlopeDeg.toFixed(0)}°` }
          ];
          break;
        }

        case "bike-fraction-bridge": {
          const denominator = Math.max(1, Math.round(p.denominator ?? 8));
          const existingNum = Math.max(0, Math.round(p.existingNum ?? 3));
          const targetNum = Math.max(1, Math.round(p.targetNum ?? denominator));
          const userPlanks = Math.max(0, Math.round(nextCfg.userValue));
          const totalBuilt = existingNum + userPlanks;
          const bridgeStatus =
            totalBuilt === targetNum
              ? "EXACT MATCH ✓"
              : totalBuilt < targetNum
                ? `GAP (${targetNum - totalBuilt} short)`
                : `OVERFLOW (+${totalBuilt - targetNum})`;
          startY = 0;
          startZ = 3.2;
          refY = -5.5;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Built", value: `${totalBuilt}/${denominator}` },
            { label: "Goal", value: `${targetNum}/${denominator}` },
            { label: "Status", value: bridgeStatus }
          ];
          break;
        }

        case "snow-algebra-gondola": {
          const leftA = p.leftCoeffA ?? 2;
          const leftB = p.leftConstB ?? 4;
          const rightC = p.rightCoeffC ?? 0;
          const rightD = p.rightConstD ?? 14;
          const guessX = nextCfg.userValue;
          const leftTotal = leftA * guessX + leftB;
          const rightTotal = rightC * guessX + rightD;
          const imbalance = rightTotal - leftTotal;
          const targetTilt = clamp(-imbalance * 0.032, -0.34, 0.34);

          if (resetCam) {
            sim.beamTiltRad = targetTilt;
          }
          sim.gondolaX = -7.0;
          startX = -7.0;
          startY = 3.88;
          startZ = -4.5;
          refY = 0;

          reg.addForce({
            id: "gondola_left_weight",
            kind: "gravity",
            label: "Left Pan Weight",
            fx: 0,
            fy: -leftTotal * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(leftTotal)),
            formula: "F_L = (a·x + b)·g",
            substituted: `F_L = ${leftTotal} kg × ${g.toFixed(2)} = ${(leftTotal * g).toFixed(1)} N`
          });
          reg.addForce({
            id: "gondola_right_weight",
            kind: "gravity",
            label: "Right Pan Weight",
            fx: 0,
            fy: -rightTotal * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(rightTotal)),
            formula: "F_R = (c·x + d)·g",
            substituted: `F_R = ${rightTotal} kg × ${g.toFixed(2)} = ${(rightTotal * g).toFixed(1)} N`
          });
          reg.addForce({
            id: "gondola_fulcrum_normal",
            kind: "normal",
            label: "Fulcrum Normal",
            fx: 0,
            fy: (leftTotal + rightTotal) * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(leftTotal + rightTotal)),
            formula: "F_N = (m_L + m_R)·g",
            substituted: `F_N = ${leftTotal + rightTotal} kg × ${g.toFixed(2)} = ${((leftTotal + rightTotal) * g).toFixed(1)} N`
          });

          sim.liveMetrics = [
            { label: "Left Side", value: `${leftTotal} kg` },
            { label: "Right Side", value: `${rightTotal} kg` },
            { label: "Difference", value: `${Math.abs(imbalance)} kg` }
          ];
          break;
        }
      }

      sim.body.x = startX;
      sim.body.y = startY;
      sim.body.z = startZ;

      sim.pose = {
        x: startX,
        y: startY,
        z: startZ,
        vx: 0,
        vy: 0,
        vz: 0,
        pitch,
        yaw:
          nextCfg.challengeId === "surf-hollow-barrel" ||
          nextCfg.challengeId === "snow-algebra-gondola"
            ? -Math.PI / 2
            : 0,
        roll: 0,
        wheelSpin: 0,
        wavePhase: sim.wavePhase,
        airborne: false,
        beamTiltRad: sim.beamTiltRad
      };

      energy.reset({ referenceY: refY });
      energy.update({
        massKg,
        speedMs: 0,
        heightY: startY,
        gravityMs2: g
      });
      sim.forces = reg.snapshot();
      sim.energy = energy.snapshot();

      if (resetCam) {
        labStore.resetCameraForChallenge(nextCfg.challengeId);
      }
      pushTelemetryToReact(true);
    },
    [pushTelemetryToReact]
  );

  // Launch the active Solve-Then-Send physics run!
  const startRun = React.useCallback(
    (nextCfg: BridgeConfig) => {
      resetSimulation(nextCfg, false);
      const sim = simRef.current;
      const energy = energyRef.current;
      const planet = PLANET_PRESETS[nextCfg.planetId];
      const g = planet.gravityMs2;
      const dragEnabled = nextCfg.fidelity === "arcade";
      const val = nextCfg.userValue;
      const ch = nextCfg.challenge;
      const p = ch.params;
      const massKg = getMassForChallenge(ch);

      sim.status = "running";
      sim.simTime = 0;
      sim.actualTrail = [{ x: sim.body.x, y: sim.body.y, z: sim.body.z }];

      switch (nextCfg.challengeId) {
        case "skate-10-stair-gap": {
          const dropM = p.dropM ?? 1.8;
          const gapM = p.gapM ?? 4.2;
          const stairCount = Math.max(4, Math.round(p.stairCount ?? 10));
          sim.phase = "approach";
          sim.body.vz = -val;
          const pred = predictTrajectory(
            { x: 0, y: dropM, z: 0 },
            { x: 0, y: 0, z: -val },
            g,
            {
              surfaceHeightFn: (_x, z) =>
                stairSurfaceY(z, dropM, gapM, stairCount),
              massKg,
              dragAreaCdA: 0.35,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "skate-planet-ollie": {
          sim.phase = "approach";
          sim.body.vz = -3.4;
          const launchVy = val / massKg;
          const pred = predictTrajectory(
            { x: 0, y: 0, z: 0.95 },
            { x: 0, y: launchVy, z: -3.4 },
            g,
            {
              surfaceHeightFn: () => 0,
              massKg,
              dragAreaCdA: 0.35,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "snow-park-sweet-spot": {
          const angleDeg = p.angleDeg ?? 30;
          const angleRad = (angleDeg * Math.PI) / 180;
          const sinA = Math.sin(angleRad);
          const cosA = Math.cos(angleRad);
          sim.phase = "approach";
          sim.body.vz = -val * cosA;
          sim.body.vy = val * sinA;
          const pred = predictTrajectory(
            { x: 0, y: SNOW_KICKER_LIP_Y, z: 0 },
            { x: 0, y: val * sinA, z: -val * cosA },
            g,
            {
              surfaceHeightFn: () => SNOW_KICKER_LIP_Y,
              massKg,
              dragAreaCdA: 0.42,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "snow-energy-drop": {
          const slopeDeg = p.slopeDeg ?? 30;
          const slopeRad = (slopeDeg * Math.PI) / 180;
          const sinS = Math.sin(slopeRad);
          const cosS = Math.cos(slopeRad);
          const maxRampD = Math.max(42, Math.ceil(ch.max + 4));
          sim.phase = "approach";
          const d = clamp(val, 2, maxRampD - 1);
          sim.body.z = d * cosS;
          sim.body.y = d * sinS;
          sim.body.vz = 0;
          sim.body.vy = 0;
          energy.reset({ referenceY: 0 });
          energy.update({
            massKg,
            speedMs: 0,
            heightY: sim.body.y,
            gravityMs2: g
          });
          break;
        }

        case "surf-hollow-barrel": {
          const swellHeightM = p.swellHeightM ?? 2.0;
          const heightScale = clamp(swellHeightM / 2.0, 0.72, 1.48);
          sim.phase = "carve";
          sim.body.x = -5.2;
          sim.body.y = 1.45 * heightScale;
          sim.body.z = -1.65;
          break;
        }

        case "surf-buoyancy-catch": {
          sim.phase = "float";
          // Drop from slightly above water to animate Archimedes buoyancy oscillation!
          sim.body.y = 0.58;
          sim.body.vy = -0.35;
          sim.body.z = 1.1;
          sim.body.vz = 0;
          break;
        }

        case "bike-canyon-drop": {
          const dropM = p.dropM ?? 8.0;
          const gapM = p.gapM ?? 10.0;
          const catchSlopeDeg = p.catchSlopeDeg ?? 35;
          const { cliffY } = getBikeCanyonMetrics(dropM, gapM, catchSlopeDeg);
          sim.phase = "approach";
          sim.body.vz = -val;
          const pred = predictTrajectory(
            { x: 0, y: cliffY, z: 0 },
            { x: 0, y: 0, z: -val },
            g,
            {
              surfaceHeightFn: (_x, z) =>
                canyonSurfaceY(z, dropM, gapM, catchSlopeDeg),
              massKg,
              dragAreaCdA: 0.55,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "bike-fraction-bridge": {
          sim.phase = "approach";
          sim.body.x = 0;
          sim.body.y = 0;
          sim.body.z = 3.2;
          sim.body.vx = 0;
          sim.body.vy = 0;
          sim.body.vz = -7.5;
          break;
        }

        case "snow-algebra-gondola": {
          sim.phase = "approach";
          sim.gondolaX = -7.0;
          sim.body.x = -7.0;
          sim.body.y = 3.88;
          sim.body.z = -4.5;
          sim.body.vx = 0;
          sim.body.vy = 0;
          sim.body.vz = 0;
          break;
        }
      }

      pushTelemetryToReact(true);
    },
    [resetSimulation, pushTelemetryToReact]
  );

  // Initial setup + react to challenge, slider (in ready state), send, reset, and scrub triggers
  useEffect(() => {
    const sim = simRef.current;

    if (cfg.challengeId !== sim.lastChallengeId) {
      sim.lastChallengeId = cfg.challengeId;
      sim.lastChallenge = cfg.challenge;
      sim.lastSendNonce = cfg.sendNonce;
      sim.lastResetNonce = cfg.resetNonce;
      sim.lastScrubNonce = cfg.scrubNonce;
      resetSimulation(cfg, true);
      return;
    }

    if (cfg.challenge !== sim.lastChallenge) {
      sim.lastChallenge = cfg.challenge;
      sim.lastResetNonce = cfg.resetNonce;
      resetSimulation(cfg, false);
      return;
    }

    if (cfg.resetNonce !== sim.lastResetNonce) {
      sim.lastResetNonce = cfg.resetNonce;
      resetSimulation(cfg, false);
      return;
    }

    if (cfg.sendNonce !== sim.lastSendNonce) {
      sim.lastSendNonce = cfg.sendNonce;
      startRun(cfg);
      return;
    }

    if (cfg.scrubNonce !== sim.lastScrubNonce) {
      sim.lastScrubNonce = cfg.scrubNonce;
      const frame = replayRef.current.sampleAtNormalized(
        cfg.scrubNormalized,
        interpolatePose
      );
      if (frame) {
        sim.isScrubbing = true;
        sim.replayNormalized = cfg.scrubNormalized;
        sim.simTime = frame.t;
        sim.pose = { ...frame.pose };
        sim.forces = frame.forces;
        sim.energy = { ...frame.energy };
        pushTelemetryToReact(true);
      }
      return;
    }

    // If still in ready state and user tweaks slider or planet, live-update preview props & static FBD!
    if (sim.status === "ready") {
      resetSimulation(cfg, false);
    }
  }, [cfg, resetSimulation, startRun, pushTelemetryToReact]);

  // Initial mount seed
  useEffect(() => {
    resetSimulation(labStore.getSnapshot(), true);
  }, [resetSimulation]);

  // Main 120 Hz fixed-step physics + camera orbit frame loop
  useFrame((_state, delta) => {
    const sim = simRef.current;
    const currentCfg = labStore.getSnapshot();
    const orbit = labStore.orbit;

    // Smoothly animate ambient ocean wave phase even when ready (unless frozen)
    if (!currentCfg.frozen) {
      sim.wavePhase += Math.min(delta, 0.05);
      sim.pose.wavePhase = sim.wavePhase;
    }

    // Step 120 Hz physics when running and not frozen
    if (sim.status === "running" && !currentCfg.frozen) {
      sim.isScrubbing = false;
      const reg = registryRef.current;
      const energy = energyRef.current;
      const replay = replayRef.current;
      const planet = PLANET_PRESETS[currentCfg.planetId];
      const g = planet.gravityMs2;
      const dragEnabled = currentCfg.fidelity === "arcade";
      const ch = currentCfg.challenge;
      const p = ch.params;
      const massKg = sim.body.massKg;
      const workOut = { dragWorkJ: 0 };

      sim.simTime = stepFixed120Hz(delta, sim.simTime, (dt, simT) => {
        if (sim.status !== "running") return;
        reg.clear(massKg);
        sim.phaseTimer += dt;

        // ------------------------------------------------------------------
        // 1. SKATE STAIR GAP
        // ------------------------------------------------------------------
        if (currentCfg.challengeId === "skate-10-stair-gap") {
          const dropM = p.dropM ?? 1.8;
          const gapM = p.gapM ?? 4.2;
          const stairCount = Math.max(4, Math.round(p.stairCount ?? 10));
          const tread = gapM / stairCount;
          const v0 = currentCfg.userValue;
          if (sim.phase === "approach") {
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              -v0,
              0,
              reg
            );
            sim.body.z -= v0 * dt;
            sim.body.y = dropM;
            sim.body.vz = -v0;
            sim.body.vy = 0;
            sim.pose.wheelSpin -= v0 * dt * 14;
            if (sim.body.z <= 0) {
              sim.body.z = 0;
              sim.phase = "airborne";
              sim.pose.airborne = true;
            }
          } else if (sim.phase === "airborne") {
            stepBallisticBody(sim.body, dt, g, reg, dragEnabled, workOut);
            if (workOut.dragWorkJ !== 0) {
              energy.recordWork("drag", workOut.dragWorkJ, 0, 0, 1, 0, 0);
            }
            const groundY = stairSurfaceY(sim.body.z, dropM, gapM, stairCount);
            sim.pose.pitch = clamp(sim.body.vy * 0.045, -0.35, 0.25);

            if (sim.body.y <= groundY) {
              sim.body.y = groundY;
              sim.landingZ = sim.body.z;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;
              sim.pose.pitch = 0;

              const distM = -sim.landingZ;
              const cleared = distM >= gapM;
              const evaluation = ch.evaluateForTier(
                currentCfg.userValue,
                currentCfg.learningTier
              );
              const clippedStep = Math.min(
                stairCount,
                Math.max(1, Math.ceil(distM / tread))
              );

              sim.outcome = {
                challengeId: "skate-10-stair-gap",
                evaluation,
                headline: cleared
                  ? `Landed at ${distM.toFixed(2)} m — Cleared the ${gapM.toFixed(2)} m ${stairCount}-Stair Gap!`
                  : `Clipped Step ${clippedStep} at ${distM.toFixed(2)} m (short by ${(gapM - distM).toFixed(2)} m)`,
                detail: evaluation.feedback,
                metricLabel: "Horizontal Jump",
                metricValue: `${distM.toFixed(2)} m`
              };
            }
          } else if (sim.phase === "landed") {
            const cleared = -sim.landingZ >= gapM;
            const mu = cleared ? 0.08 : 0.65;
            const plane = computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              mu,
              reg
            );
            sim.body.vz += plane.az * dt;
            if (sim.body.vz > -0.15) sim.body.vz = 0;
            sim.body.z += sim.body.vz * dt;
            sim.body.y = stairSurfaceY(sim.body.z, dropM, gapM, stairCount);
            sim.pose.wheelSpin += sim.body.vz * dt * 14;
            if (!cleared) {
              sim.pose.roll = Math.sin(sim.phaseTimer * 18) * 0.25;
            }
            if (sim.phaseTimer >= 0.65) {
              sim.status = "finished";
            }
          }

          sim.liveMetrics = [
            { label: "Horizontal Dist", value: `${Math.max(0, -sim.body.z).toFixed(2)} m` },
            { label: "Clear Target", value: `${gapM.toFixed(2)} m` }
          ];
        }

        // ------------------------------------------------------------------
        // 2. SKATE PLANET OLLIE
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "skate-planet-ollie") {
          const targetHeightM = p.targetHeightM ?? 0.54;
          const J = currentCfg.userValue;
          if (sim.phase === "approach") {
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0,
              reg
            );
            sim.body.z += sim.body.vz * dt;
            sim.pose.wheelSpin += sim.body.vz * dt * 14;
            if (sim.body.z <= 0.95) {
              sim.phase = "pop";
              sim.phaseTimer = 0;
              energy.recordImpulse(J);
            }
          } else if (sim.phase === "pop") {
            const popDur = 0.08;
            const thrustN = J / popDur;
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0,
              reg
            );
            reg.addForce({
              id: "ollie_pop_thrust",
              kind: "thrust",
              label: "Tail Pop Impulse",
              fx: 0,
              fy: thrustN,
              fz: 0,
              massKg,
              formula: "F_T = J / Δt",
              substituted: `F_T = ${J.toFixed(1)} / 0.08 = ${thrustN.toFixed(0)} N`
            });
            sim.body.z += sim.body.vz * dt;
            sim.pose.pitch = 0.35 * (sim.phaseTimer / popDur);
            if (sim.phaseTimer >= popDur) {
              sim.body.vy = J / massKg;
              sim.phase = "airborne";
              sim.pose.airborne = true;
              sim.apexY = 0;
            }
          } else if (sim.phase === "airborne") {
            stepBallisticBody(sim.body, dt, g, reg, dragEnabled, workOut);
            if (workOut.dragWorkJ !== 0) {
              energy.recordWork("drag", workOut.dragWorkJ, 0, 0, 1, 0, 0);
            }
            if (sim.body.y > sim.apexY) sim.apexY = sim.body.y;
            sim.pose.pitch = clamp(sim.body.vy * 0.08, -0.25, 0.38);

            if (sim.body.y <= 0 && sim.body.vy < 0) {
              sim.body.y = 0;
              sim.body.vy = 0;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;
              sim.pose.pitch = 0;

              const sol = solvePlanetOllie(
                currentCfg.planetId,
                massKg,
                targetHeightM
              );
              const earthSol = solvePlanetOllie("earth", massKg, targetHeightM);
              const tierSpec = ch.guidedByTier[currentCfg.learningTier];
              const evaluation =
                currentCfg.planetId === "earth"
                  ? ch.evaluateForTier(J, currentCfg.learningTier)
                  : buildDynamicEvaluation(
                      J,
                      sol.requiredImpulseNs,
                      Math.max(4.0, sol.requiredImpulseNs * 0.04) *
                        tierSpec.toleranceMult,
                      "N·s",
                      tierSpec
                    );
              const clearedRail = sim.apexY >= targetHeightM - 0.005;
              const earthCompareH = computeOllieHeight(
                earthSol.requiredImpulseNs / massKg,
                g
              );

              sim.outcome = {
                challengeId: "skate-planet-ollie",
                evaluation,
                headline: clearedRail
                  ? `Soared ${sim.apexY.toFixed(2)} m high on ${planet.label} — Cleared the ${targetHeightM.toFixed(2)} m Rail!`
                  : `Reached ${sim.apexY.toFixed(2)} m — Clipped the ${targetHeightM.toFixed(2)} m Handrail`,
                detail:
                  currentCfg.planetId !== "earth"
                    ? `${planet.label} (g=${g} m/s²): needs ${sol.requiredImpulseNs.toFixed(1)} N·s for ${targetHeightM.toFixed(2)} m, while Earth's ${earthSol.requiredImpulseNs.toFixed(1)} N·s pops ${earthCompareH.toFixed(2)} m!`
                    : evaluation.feedback,
                metricLabel: "Peak Ollie Height",
                metricValue: `${sim.apexY.toFixed(2)} m`
              };
            }
          } else if (sim.phase === "landed") {
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0.12,
              reg
            );
            sim.body.z += sim.body.vz * dt * 0.65;
            if (sim.phaseTimer >= 0.55) {
              sim.status = "finished";
            }
          }

          sim.liveMetrics = [
            { label: "Peak Height", value: `${Math.max(sim.apexY, sim.body.y).toFixed(2)} m` },
            { label: "Planet g", value: `${g.toFixed(2)} m/s²` }
          ];
        }

        // ------------------------------------------------------------------
        // 3. SNOW PARK SWEET SPOT
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "snow-park-sweet-spot") {
          const angleDeg = p.angleDeg ?? 30;
          const targetRangeM = p.targetRangeM ?? 18.0;
          const angleRad = (angleDeg * Math.PI) / 180;
          const sinA = Math.sin(angleRad);
          const cosA = Math.cos(angleRad);
          const tanA = Math.tan(angleRad);
          const kickerRunZ = SNOW_KICKER_LIP_Y / tanA;
          const v0 = currentCfg.userValue;
          if (sim.phase === "approach") {
            const rampNormal = { x: 0, y: cosA, z: sinA };
            computeInclinedPlaneForces(
              massKg,
              g,
              rampNormal,
              0,
              -v0 * cosA,
              0,
              reg
            );
            sim.body.z -= v0 * cosA * dt;
            sim.body.y = Math.max(0, (kickerRunZ - sim.body.z) * tanA);
            sim.body.vz = -v0 * cosA;
            sim.body.vy = v0 * sinA;
            sim.pose.pitch = angleRad;
            if (sim.body.z <= 0) {
              sim.body.z = 0;
              sim.body.y = SNOW_KICKER_LIP_Y;
              sim.body.vz = -v0 * cosA;
              sim.body.vy = v0 * sinA;
              sim.phase = "airborne";
              sim.pose.airborne = true;
            }
          } else if (sim.phase === "airborne") {
            stepBallisticBody(sim.body, dt, g, reg, dragEnabled, workOut);
            if (workOut.dragWorkJ !== 0) {
              energy.recordWork("drag", workOut.dragWorkJ, 0, 0, 1, 0, 0);
            }
            if (sim.body.y > sim.apexY) sim.apexY = sim.body.y;
            sim.pose.pitch = clamp(
              Math.atan2(sim.body.vy, Math.max(1, -sim.body.vz)),
              -0.55,
              0.55
            );

            if (sim.body.y <= SNOW_KICKER_LIP_Y && sim.body.vy < 0) {
              sim.body.y = SNOW_KICKER_LIP_Y;
              sim.landingZ = sim.body.z;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;
              sim.pose.pitch = 0;

              const rangeM = -sim.landingZ;
              const evaluation = ch.evaluateForTier(v0, currentCfg.learningTier);
              const diff = rangeM - targetRangeM;
              sim.outcome = {
                challengeId: "snow-park-sweet-spot",
                evaluation,
                headline: evaluation.passed
                  ? `Stomped at ${rangeM.toFixed(2)} m — Right on the ${targetRangeM.toFixed(1)} m Sweet Spot!`
                  : diff < 0
                    ? `Knuckled at ${rangeM.toFixed(2)} m (${Math.abs(diff).toFixed(2)} m short of ${targetRangeM.toFixed(1)} m)`
                    : `Overshot to ${rangeM.toFixed(2)} m (${diff.toFixed(2)} m past ${targetRangeM.toFixed(1)} m)`,
                detail: evaluation.feedback,
                metricLabel: "Flight Range",
                metricValue: `${rangeM.toFixed(2)} m`
              };
            }
          } else if (sim.phase === "landed") {
            const plane = computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0.25,
              reg
            );
            sim.body.vz += plane.az * dt;
            if (sim.body.vz > -0.2) sim.body.vz = 0;
            sim.body.z += sim.body.vz * dt;
            if (sim.phaseTimer >= 0.65) {
              sim.status = "finished";
            }
          }

          sim.liveMetrics = [
            { label: "Flight Range", value: `${Math.max(0, -sim.body.z).toFixed(2)} m` },
            { label: "Sweet Spot", value: `${targetRangeM.toFixed(1)} m` }
          ];
        }

        // ------------------------------------------------------------------
        // 4. SNOW START-GATE ENERGY DROP
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "snow-energy-drop") {
          const slopeDeg = p.slopeDeg ?? 30;
          const targetSpeedMs = p.targetSpeedMs ?? 14.0;
          const slopeRad = (slopeDeg * Math.PI) / 180;
          const sinS = Math.sin(slopeRad);
          const cosS = Math.cos(slopeRad);
          const tanS = Math.tan(slopeRad);
          const muK = currentCfg.fidelity === "textbook" ? 0 : 0.04;
          if (sim.phase === "approach") {
            const slopeNormal = { x: 0, y: cosS, z: -sinS };
            const plane = computeInclinedPlaneForces(
              massKg,
              g,
              slopeNormal,
              0,
              sim.body.vz,
              muK,
              reg
            );
            sim.body.vz += plane.az * dt;
            sim.body.vy += plane.ay * dt;
            sim.body.z += sim.body.vz * dt;
            sim.body.y = Math.max(0, sim.body.z * tanS);
            sim.pose.pitch = -slopeRad;

            // Record non-conservative friction work if Arcade friction is enabled
            if (plane.frictionN > 0) {
              const speed = Math.hypot(sim.body.vy, sim.body.vz);
              energy.recordPowerStep(
                "friction",
                0,
                0,
                -plane.frictionN,
                0,
                0,
                speed,
                dt
              );
            }

            if (sim.body.z <= 0) {
              sim.body.z = 0;
              sim.body.y = 0;
              sim.lipSpeedMs = Math.hypot(sim.body.vy, sim.body.vz);
              sim.body.vz = -sim.lipSpeedMs;
              sim.body.vy = 0;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.pitch = 0;

              const evaluation = ch.evaluateForTier(
                currentCfg.userValue,
                currentCfg.learningTier
              );
              const diffV = sim.lipSpeedMs - targetSpeedMs;
              sim.outcome = {
                challengeId: "snow-energy-drop",
                evaluation,
                headline: evaluation.passed
                  ? `Hit the Lip at ${sim.lipSpeedMs.toFixed(2)} m/s — Target ${targetSpeedMs.toFixed(1)} m/s Nailed!`
                  : diffV < 0
                    ? `Lip Speed ${sim.lipSpeedMs.toFixed(2)} m/s — Too Slow (Target ${targetSpeedMs.toFixed(1)} m/s)`
                    : `Lip Speed ${sim.lipSpeedMs.toFixed(2)} m/s — Too Fast (Target ${targetSpeedMs.toFixed(1)} m/s)`,
                detail: evaluation.feedback,
                metricLabel: "Lip Speed",
                metricValue: `${sim.lipSpeedMs.toFixed(2)} m/s`
              };
            }
          } else if (sim.phase === "landed") {
            const plane = computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0.32,
              reg
            );
            sim.body.vz += plane.az * dt;
            if (sim.body.vz > -0.2) sim.body.vz = 0;
            sim.body.z += sim.body.vz * dt;
            if (sim.phaseTimer >= 0.7) {
              sim.status = "finished";
            }
          }

          sim.liveMetrics = [
            {
              label: "Current Speed",
              value: `${Math.hypot(sim.body.vy, sim.body.vz).toFixed(2)} m/s`
            },
            { label: "Target Lip v", value: `${targetSpeedMs.toFixed(1)} m/s` }
          ];
        }

        // ------------------------------------------------------------------
        // 5. SURF HOLLOW BARREL
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "surf-hollow-barrel") {
          const beachSlope = p.beachSlope ?? 0.11;
          const swellHeightM = p.swellHeightM ?? 2.0;
          const targetXi = p.targetXi ?? 1.5;
          const heightScale = clamp(swellHeightM / 2.0, 0.72, 1.48);
          const T = currentCfg.userValue;
          const wave = computeAiryWavePhysics(
            swellHeightM,
            T,
            Math.max(1.5, swellHeightM),
            beachSlope,
            g
          );
          const carveSpeed = clamp(wave.shallowSpeedMs * 1.15, 4.5, 11.5);
          const duration = 2.6;
          const u = clamp(sim.phaseTimer / duration, 0, 1);

          // Surfer carves smoothly along the turquoise wave face from x=-5.2 to x=+5.2
          const nextX = lerp(-5.2, 5.2, u);
          const carveOsc = Math.sin(u * Math.PI * 2);
          const nextY =
            (1.05 + 0.45 * Math.sin(u * Math.PI) + 0.18 * carveOsc) * heightScale;
          const nextZ = -1.65 - 0.38 * Math.sin(u * Math.PI);

          sim.body.vx = (nextX - sim.body.x) / dt;
          sim.body.vy = (nextY - sim.body.y) / dt;
          sim.body.vz = (nextZ - sim.body.z) / dt;
          sim.body.x = nextX;
          sim.body.y = nextY;
          sim.body.z = nextZ;

          sim.pose.yaw = -Math.PI / 2 + carveOsc * 0.22;
          sim.pose.roll = -0.35 - carveOsc * 0.25;
          sim.pose.pitch = 0.08 * Math.cos(u * Math.PI * 2);

          // Live Hydrodynamic Free-Body Diagram Forces
          const weightN = massKg * g;
          const liftN = weightN * 0.78;
          const buoyN = weightN * 0.48;
          const dragN = 0.5 * 1025 * 0.012 * carveSpeed * carveSpeed;
          const centripN = (massKg * carveSpeed * carveSpeed) / 7.5;

          reg.addForce({
            id: "barrel_gravity",
            kind: "gravity",
            fx: 0,
            fy: -weightN,
            fz: 0,
            massKg,
            formula: "F_g = m·g",
            substituted: `F_g = ${massKg.toFixed(0)} × ${g.toFixed(2)} = ${weightN.toFixed(1)} N`
          });
          reg.addForce({
            id: "barrel_buoyancy",
            kind: "buoyancy",
            label: "Hydro Buoyancy",
            fx: 0,
            fy: buoyN,
            fz: -buoyN * 0.35,
            massKg,
            formula: "F_B = ρ·V_sub·g",
            substituted: `F_B = ${buoyN.toFixed(1)} N`
          });
          reg.addForce({
            id: "barrel_lift",
            kind: "lift",
            label: "Rail & Fin Lift",
            fx: 0,
            fy: liftN * 0.72,
            fz: -liftN * 0.69,
            massKg,
            formula: "F_L = ½·ρ·C_L·A·v²",
            substituted: `F_L = ${liftN.toFixed(1)} N @ c=${wave.shallowSpeedMs.toFixed(1)} m/s`
          });
          reg.addForce({
            id: "barrel_drag",
            kind: "drag",
            label: "Hull Drag",
            fx: -dragN,
            fy: 0,
            fz: 0,
            massKg,
            formula: "F_D = ½·ρ·C_D·A·v²",
            substituted: `F_D = ${dragN.toFixed(1)} N`
          });
          reg.addForce({
            id: "barrel_centripetal",
            kind: "centripetal",
            label: "Carve Turn",
            fx: 0,
            fy: centripN * 0.35,
            fz: centripN * 0.92 * Math.sign(carveOsc || 1),
            massKg,
            formula: "F_c = m·v² / r",
            substituted: `F_c = ${massKg} × ${carveSpeed.toFixed(1)}² / 7.5 = ${centripN.toFixed(1)} N`
          });

          sim.liveMetrics = [
            { label: "Iribarren ξ", value: wave.iribarrenNumber.toFixed(2) },
            { label: "Breaker", value: wave.breakerType.toUpperCase() },
            { label: "Wavelength L₀", value: `${wave.deepWavelengthM.toFixed(0)} m` },
            { label: "Shallow c", value: `${wave.shallowSpeedMs.toFixed(1)} m/s` }
          ];

          if (sim.phaseTimer >= duration) {
            sim.status = "finished";
            const evaluation = ch.evaluateForTier(T, currentCfg.learningTier);
            sim.outcome = {
              challengeId: "surf-hollow-barrel",
              evaluation,
              headline:
                wave.breakerType === "plunging" && evaluation.passed
                  ? `Hollow Plunging Barrel Dialed! (ξ = ${wave.iribarrenNumber.toFixed(2)}, L₀ = ${wave.deepWavelengthM.toFixed(0)} m)`
                  : `Wave Classified as ${wave.breakerType.toUpperCase()} (ξ = ${wave.iribarrenNumber.toFixed(2)} vs target ${targetXi.toFixed(2)})`,
              detail: evaluation.feedback,
              metricLabel: "Iribarren ξ",
              metricValue: wave.iribarrenNumber.toFixed(2)
            };
          }
        }

        // ------------------------------------------------------------------
        // 6. SURF SHAPING ROOM BUOYANCY
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "surf-buoyancy-catch") {
          const targetSupportRatio = p.targetSupportRatio ?? 0.5;
          const targetSupportPct = targetSupportRatio * 100;
          const rho = p.seawaterDensityKgM3 ?? SEAWATER_DENSITY_KG_M3;
          const volumeL = currentCfg.userValue;
          const buoy = computeSurfboardBuoyancy(volumeL, massKg, rho, g);
          const eqY = clamp(
            (buoy.supportRatio - targetSupportRatio) * 0.72,
            -0.38,
            0.35
          );

          // Damped Archimedes vertical oscillation around exact buoyant waterline
          const stiffness = 1550;
          const damping = 360;
          const springF = -stiffness * (sim.body.y - eqY);
          const dragFy = -damping * sim.body.vy;
          const ay = (springF + dragFy) / massKg;

          sim.body.vy += ay * dt;
          sim.body.y += sim.body.vy * dt;

          // Gentle forward paddle glide after settling
          const paddleActive = sim.phaseTimer > 0.7;
          const thrustN = paddleActive ? 85 : 0;
          const dragFz = -45 * sim.body.vz;
          sim.body.vz += ((-thrustN + dragFz) / massKg) * dt;
          sim.body.z += sim.body.vz * dt;
          sim.pose.pitch = clamp(sim.body.vy * 0.18, -0.2, 0.2);

          const dynBuoyN = Math.max(0, buoy.buoyantForceN + springF * 0.35);
          reg.addForce({
            id: "catch_gravity",
            kind: "gravity",
            fx: 0,
            fy: -buoy.weightN,
            fz: 0,
            massKg,
            formula: "F_g = m·g",
            substituted: `F_g = ${massKg.toFixed(0)} × ${g.toFixed(2)} = ${buoy.weightN.toFixed(1)} N`
          });
          reg.addForce({
            id: "catch_buoyancy",
            kind: "buoyancy",
            fx: 0,
            fy: dynBuoyN,
            fz: 0,
            massKg,
            formula: "F_B = ρ·V·g",
            substituted: `F_B = ${rho.toFixed(0)} × ${buoy.volumeM3.toFixed(4)} × ${g.toFixed(2)} = ${buoy.buoyantForceN.toFixed(1)} N`
          });
          if (Math.abs(dragFy) > 8 || Math.abs(dragFz) > 8) {
            reg.addForce({
              id: "catch_drag",
              kind: "drag",
              label: "Water Drag",
              fx: 0,
              fy: dragFy,
              fz: dragFz,
              massKg,
              formula: "F_D = -c·v",
              substituted: `F_D = ${Math.hypot(dragFy, dragFz).toFixed(1)} N`
            });
          }
          if (thrustN > 0) {
            reg.addForce({
              id: "catch_thrust",
              kind: "thrust",
              label: "Paddle Thrust",
              fx: 0,
              fy: 0,
              fz: -thrustN,
              massKg,
              formula: "F_T = Paddle Pull",
              substituted: `F_T = ${thrustN.toFixed(0)} N forward`
            });
          }

          sim.liveMetrics = [
            { label: "Support %", value: `${buoy.supportPercent.toFixed(1)}%` },
            { label: "Buoyancy F_B", value: `${buoy.buoyantForceN.toFixed(1)} N` },
            { label: "L / kg", value: `${buoy.litersPerKg.toFixed(2)} L/kg` }
          ];

          if (sim.phaseTimer >= 2.2) {
            sim.status = "finished";
            const evaluation = ch.evaluateForTier(volumeL, currentCfg.learningTier);
            sim.outcome = {
              challengeId: "surf-buoyancy-catch",
              evaluation,
              headline: evaluation.passed
                ? `${volumeL.toFixed(2)} L Board Floats at ${buoy.supportPercent.toFixed(1)}% Support — Easy Wave Catch!`
                : buoy.supportPercent < targetSupportPct
                  ? `${volumeL.toFixed(2)} L Sinks Too Deep (${buoy.supportPercent.toFixed(1)}% < ${targetSupportPct.toFixed(0)}% target)`
                  : `${volumeL.toFixed(2)} L Over-Buoyant (${buoy.supportPercent.toFixed(1)}% support — try closer to ${ch.exactAnswer.toFixed(2)} L)`,
              detail: evaluation.feedback,
              metricLabel: "Buoyant Support",
              metricValue: `${buoy.supportPercent.toFixed(1)}%`
            };
          }
        }

        // ------------------------------------------------------------------
        // 7. BIKE LAB: RAMPAGE CANYON DROP
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "bike-canyon-drop") {
          const dropM = p.dropM ?? 8.0;
          const gapM = p.gapM ?? 10.0;
          const catchSlopeDeg = p.catchSlopeDeg ?? 35;
          const { slopeRad, sinS, cosS, catchRun, catchLipY, cliffY } =
            getBikeCanyonMetrics(dropM, gapM, catchSlopeDeg);
          const v0 = currentCfg.userValue;
          if (sim.phase === "approach") {
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              -v0,
              0,
              reg
            );
            sim.body.z -= v0 * dt;
            sim.body.y = cliffY;
            sim.body.vz = -v0;
            sim.body.vy = 0;
            sim.pose.wheelSpin -= v0 * dt * 3.1;
            sim.pose.pitch = 0;
            if (sim.body.z <= 0) {
              sim.body.z = 0;
              sim.phase = "airborne";
              sim.pose.airborne = true;
            }
          } else if (sim.phase === "airborne") {
            const prevY = sim.body.y;
            const prevZ = sim.body.z;
            stepBallisticBody(sim.body, dt, g, reg, dragEnabled, workOut);
            if (workOut.dragWorkJ !== 0) {
              energy.recordWork("drag", workOut.dragWorkJ, 0, 0, 1, 0, 0);
            }

            // Record exact horizontal clearance when dropping through Δy = dropM (y = catchLipY)
            if (
              sim.dropCrossZ === null &&
              prevY >= catchLipY &&
              sim.body.y <= catchLipY
            ) {
              const frac =
                prevY > sim.body.y
                  ? (prevY - catchLipY) / (prevY - sim.body.y)
                  : 1;
              sim.dropCrossZ = lerp(prevZ, sim.body.z, clamp(frac, 0, 1));
            }

            sim.pose.wheelSpin -= Math.max(1.5, -sim.body.vz) * dt * 2.4;
            sim.pose.pitch = clamp(
              Math.atan2(sim.body.vy, Math.max(1.8, -sim.body.vz)) * 0.72,
              -0.75,
              0.22
            );

            // Detect canyon escarpment wall impact if coming up short right below the lip
            const hitWall =
              prevZ > -gapM &&
              sim.body.z <= -(gapM - 0.1) &&
              sim.body.y < catchLipY - 0.15;
            const groundY = canyonSurfaceY(
              sim.body.z,
              dropM,
              gapM,
              catchSlopeDeg
            );

            if (hitWall || sim.body.y <= groundY) {
              if (hitWall) {
                sim.body.z = -(gapM - 0.1);
                sim.body.vz = 0;
              } else {
                sim.body.y = groundY;
              }
              sim.landingZ = sim.body.z;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;

              const distAtDropM =
                sim.dropCrossZ !== null ? -sim.dropCrossZ : -sim.landingZ;
              const landedOnSlope =
                !hitWall &&
                sim.landingZ <= -(gapM - 0.05) &&
                sim.landingZ >= -(gapM + catchRun + 0.2);
              const impactSpeedMs = Math.hypot(sim.body.vy, sim.body.vz);

              const evaluation = ch.evaluateForTier(v0, currentCfg.learningTier);

              if (landedOnSlope) {
                // Project velocity smoothly along the dynamic catch-slope tangent!
                const tangentSpeed = Math.max(
                  2.5,
                  -sim.body.vz * cosS - sim.body.vy * sinS
                );
                sim.body.vz = -tangentSpeed * cosS;
                sim.body.vy = -tangentSpeed * sinS;
                sim.pose.pitch = -slopeRad;
              } else {
                sim.body.vy = 0;
                sim.pose.pitch = 0;
              }

              sim.outcome = {
                challengeId: "bike-canyon-drop",
                evaluation,
                headline: evaluation.passed
                  ? `Stomped the ${catchSlopeDeg.toFixed(0)}° Catch-Slope! Cleared ${distAtDropM.toFixed(2)} m at ${impactSpeedMs.toFixed(1)} m/s!`
                  : distAtDropM < gapM || evaluation.direction === "too_low"
                    ? `Short of the ${gapM.toFixed(1)} m Canyon Lip (${distAtDropM.toFixed(2)} m — short by ${Math.max(0, gapM - distAtDropM).toFixed(2)} m)`
                    : `Overshot the Sweet Spot (${distAtDropM.toFixed(2)} m — past the ${catchSlopeDeg.toFixed(0)}° catch-slope!)`,
                detail: evaluation.feedback,
                metricLabel: "Canyon Clearance",
                metricValue: `${distAtDropM.toFixed(2)} m`
              };
            }
          } else if (sim.phase === "landed") {
            const onSlope =
              sim.body.z <= -(gapM - 0.05) &&
              sim.body.z >= -(gapM + catchRun);
            const pastSlope = sim.body.z < -(gapM + catchRun);
            if (onSlope) {
              const slopeNormal = { x: 0, y: cosS, z: -sinS };
              const plane = computeInclinedPlaneForces(
                massKg,
                g,
                slopeNormal,
                0,
                sim.body.vz,
                0.28,
                reg
              );
              sim.body.vz += plane.az * dt;
              sim.body.vy += plane.ay * dt;
              sim.body.z += sim.body.vz * dt;
              sim.body.y = canyonSurfaceY(
                sim.body.z,
                dropM,
                gapM,
                catchSlopeDeg
              );
              sim.pose.pitch = -slopeRad;
              sim.pose.wheelSpin += sim.body.vz * dt * 3.1;
            } else {
              const mu = pastSlope ? 0.35 : 0.85;
              const plane = computeInclinedPlaneForces(
                massKg,
                g,
                { x: 0, y: 1, z: 0 },
                0,
                sim.body.vz,
                mu,
                reg
              );
              sim.body.vz += plane.az * dt;
              if (sim.body.vz > -0.15) sim.body.vz = 0;
              sim.body.z += sim.body.vz * dt;
              sim.body.y = Math.max(
                0,
                canyonSurfaceY(sim.body.z, dropM, gapM, catchSlopeDeg)
              );
              sim.pose.pitch = 0;
              sim.pose.wheelSpin += sim.body.vz * dt * 3.1;
              if (!pastSlope) {
                sim.pose.roll = Math.sin(sim.phaseTimer * 18) * 0.32;
              }
            }
            if (sim.phaseTimer >= (onSlope || pastSlope ? 0.85 : 0.65)) {
              sim.status = "finished";
            }
          }

          sim.liveMetrics = [
            {
              label: "Canyon Dist",
              value: `${Math.max(0, -sim.body.z).toFixed(2)} m`
            },
            { label: "Clear Target", value: `${gapM.toFixed(1)} m` },
            {
              label: "Vert Speed",
              value: `${Math.abs(sim.body.vy).toFixed(1)} m/s`
            }
          ];
        }

        // ------------------------------------------------------------------
        // 8. BIKE LAB: FRACTION CANYON BRIDGE
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "bike-fraction-bridge") {
          const denominator = Math.max(1, Math.round(p.denominator ?? 8));
          const existingNum = Math.max(0, Math.round(p.existingNum ?? 3));
          const targetNum = Math.max(1, Math.round(p.targetNum ?? denominator));
          const bridgeLengthM = p.bridgeLengthM ?? 12.0;
          const userPlanks = Math.max(0, Math.round(currentCfg.userValue));
          const totalBuilt = existingNum + userPlanks;
          const isExact = totalBuilt === targetNum;
          const isShort = totalBuilt < targetNum;
          const isOverflow = totalBuilt > targetNum;
          const builtEndZ = -(totalBuilt / denominator) * bridgeLengthM;
          const targetEndZ = -(targetNum / denominator) * bridgeLengthM;
          const bonkZ = targetEndZ + 0.6;

          if (sim.phase === "approach") {
            computeInclinedPlaneForces(
              massKg,
              g,
              { x: 0, y: 1, z: 0 },
              0,
              sim.body.vz,
              0,
              reg
            );
            sim.body.z += sim.body.vz * dt;
            sim.body.y = 0;
            sim.pose.wheelSpin += sim.body.vz * dt * 3.1;
            sim.pose.pitch = 0;
            sim.pose.roll = 0;

            if (isShort && sim.body.z <= builtEndZ) {
              // Drop ballistically off the edge of the built planks!
              sim.body.z = builtEndZ;
              sim.phase = "airborne";
              sim.phaseTimer = 0;
              sim.pose.airborne = true;
            } else if (isOverflow && sim.body.z <= bonkZ) {
              // Comical recoil bonk off the stacked overflow plank pile!
              sim.body.z = bonkZ;
              sim.body.vz = 2.6;
              sim.body.vy = 1.65;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;

              const evaluation = ch.evaluateForTier(
                userPlanks,
                currentCfg.learningTier
              );
              sim.outcome = {
                challengeId: "bike-fraction-bridge",
                evaluation,
                headline: `Bonked the Overflow Pile! (${totalBuilt}/${denominator} vs goal ${targetNum}/${denominator})`,
                detail: evaluation.feedback,
                metricLabel: "Bridge Built",
                metricValue: `${totalBuilt}/${denominator}`
              };
            } else if (isExact && sim.body.z <= -bridgeLengthM - 2.0) {
              // Ripped cleanly all the way across to the far canyon cliff!
              sim.body.z = -bridgeLengthM - 2.0;
              sim.body.vz = 0;
              sim.status = "finished";

              const evaluation = ch.evaluateForTier(
                userPlanks,
                currentCfg.learningTier
              );
              sim.outcome = {
                challengeId: "bike-fraction-bridge",
                evaluation,
                headline: `Clean Canyon Crossing! Exact ${totalBuilt}/${denominator} Bridge Complete!`,
                detail: evaluation.feedback,
                metricLabel: "Bridge Built",
                metricValue: `${totalBuilt}/${denominator}`
              };
            }
          } else if (sim.phase === "airborne") {
            stepBallisticBody(sim.body, dt, g, reg, dragEnabled, workOut);
            sim.pose.pitch = clamp(sim.body.vy * 0.09, -0.75, 0.25);
            sim.pose.wheelSpin += sim.body.vz * dt * 2.4;

            if (sim.body.y <= -4.8) {
              // Splashed into the turquoise canyon creek!
              sim.body.y = -4.8;
              sim.body.vy = 0;
              sim.body.vz *= 0.25;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;

              const evaluation = ch.evaluateForTier(
                userPlanks,
                currentCfg.learningTier
              );
              sim.outcome = {
                challengeId: "bike-fraction-bridge",
                evaluation,
                headline: `Creek Splash! Built ${totalBuilt}/${denominator} — Still Short by ${targetNum - totalBuilt}/${denominator}!`,
                detail: evaluation.feedback,
                metricLabel: "Bridge Built",
                metricValue: `${totalBuilt}/${denominator}`
              };
            }
          } else if (sim.phase === "landed") {
            if (isShort) {
              // Bobbing in the turquoise creek water with upward Creek Splash force
              sim.body.y = -4.85 + Math.sin(sim.phaseTimer * 7.5) * 0.14;
              sim.body.vz *= 1 - Math.min(1, dt * 4.0);
              sim.body.z += sim.body.vz * dt;
              sim.pose.roll = Math.sin(sim.phaseTimer * 6.5) * 0.35;
              sim.pose.pitch = -0.25;

              const weightN = massKg * g;
              reg.addForce({
                id: "bridge_creek_gravity",
                kind: "gravity",
                fx: 0,
                fy: -weightN,
                fz: 0,
                massKg,
                formula: "F_g = m·g",
                substituted: `F_g = ${massKg.toFixed(0)} × ${g.toFixed(2)} = ${weightN.toFixed(1)} N`
              });
              reg.addForce({
                id: "bridge_creek_splash",
                kind: "buoyancy",
                label: "Creek Splash",
                fx: 0,
                fy: weightN * 1.12,
                fz: 0,
                massKg,
                formula: "F_splash = ρ·V·g + F_drag",
                substituted: `Upward Creek Splash = ${(weightN * 1.12).toFixed(1)} N`
              });
              if (sim.phaseTimer >= 0.65) {
                sim.status = "finished";
              }
            } else {
              // Overflow recoil hop & wobble on bridge deck
              sim.body.vy -= g * dt;
              sim.body.y += sim.body.vy * dt;
              if (sim.body.y < 0) {
                sim.body.y = 0;
                sim.body.vy = 0;
              }
              sim.body.vz *= 1 - Math.min(1, dt * 4.5);
              sim.body.z += sim.body.vz * dt;
              sim.pose.pitch = Math.exp(-sim.phaseTimer * 4) * 0.32;
              sim.pose.roll = Math.sin(sim.phaseTimer * 18) * Math.exp(-sim.phaseTimer * 3) * 0.3;
              computeInclinedPlaneForces(
                massKg,
                g,
                { x: 0, y: 1, z: 0 },
                0,
                sim.body.vz,
                0.55,
                reg
              );
              if (sim.phaseTimer >= 0.72) {
                sim.status = "finished";
              }
            }
          }

          sim.liveMetrics = [
            { label: "Built", value: `${totalBuilt}/${denominator}` },
            { label: "Goal", value: `${targetNum}/${denominator}` },
            {
              label: "Status",
              value: isExact
                ? sim.status === "finished"
                  ? "CLEARED ✓"
                  : "ROLLING ✓"
                : isShort
                  ? sim.phase === "approach"
                    ? "GAP AHEAD"
                    : "SPLASH!"
                  : sim.phase === "approach"
                    ? "OVERFLOW"
                    : "BONK!"
            }
          ];
        }

        // ------------------------------------------------------------------
        // 9. SNOWLAB: ALPINE BALANCE ALGEBRA GONDOLA
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "snow-algebra-gondola") {
          const leftA = p.leftCoeffA ?? 2;
          const leftB = p.leftConstB ?? 4;
          const rightC = p.rightCoeffC ?? 0;
          const rightD = p.rightConstD ?? 14;
          const guessX = currentCfg.userValue;
          const leftTotal = leftA * guessX + leftB;
          const rightTotal = rightC * guessX + rightD;
          const imbalance = rightTotal - leftTotal;
          const isBalanced = Math.abs(imbalance) < 1e-6;
          const targetTilt = clamp(-imbalance * 0.032, -0.34, 0.34);

          if (isBalanced) {
            // Smoothly settle scale to dead-level 0 rad & glide Gondola Cable Car across the valley!
            const duration = 2.2;
            const u = clamp(sim.phaseTimer / duration, 0, 1);
            const smoothU = u * u * (3 - 2 * u);
            sim.beamTiltRad = lerp(sim.beamTiltRad, 0, Math.min(1, dt * 10));
            const nextX = lerp(-7.0, 7.0, smoothU);
            sim.body.vx = (nextX - sim.body.x) / dt;
            sim.body.vy = 0;
            sim.body.vz = 0;
            sim.body.x = nextX;
            sim.body.y = 3.88;
            sim.body.z = -4.5;
            sim.gondolaX = nextX;
            sim.pose.yaw = -Math.PI / 2;
            sim.pose.pitch = 0;
            sim.pose.roll = Math.sin(u * Math.PI) * 0.04;

            if (sim.phaseTimer >= duration) {
              sim.status = "finished";
              const evaluation = ch.evaluateForTier(
                guessX,
                currentCfg.learningTier
              );
              sim.outcome = {
                challengeId: "snow-algebra-gondola",
                evaluation,
                headline: `Level Scale (${leftTotal} kg = ${rightTotal} kg) — Gondola Cleared the Valley!`,
                detail: evaluation.feedback,
                metricLabel: "Scale Balance",
                metricValue: `${leftTotal} = ${rightTotal} kg`
              };
            }
          } else {
            // Lively damped spring wobble to the heavier side and hold so kids see WHICH side is heavier!
            const duration = 1.55;
            const wobble =
              Math.sin(sim.phaseTimer * 12.5) *
              Math.exp(-sim.phaseTimer * 2.1) *
              0.16 *
              Math.sign(targetTilt || 1);
            sim.beamTiltRad = clamp(targetTilt + wobble, -0.38, 0.38);
            const shakeX =
              -7.0 +
              Math.sin(sim.phaseTimer * 20) *
                Math.exp(-sim.phaseTimer * 3.4) *
                0.14;
            sim.gondolaX = shakeX;
            sim.body.x = shakeX;
            sim.body.y = 3.88;
            sim.body.z = -4.5;
            sim.body.vx = 0;
            sim.body.vy = 0;
            sim.body.vz = 0;
            sim.pose.yaw = -Math.PI / 2;

            if (sim.phaseTimer >= duration) {
              sim.beamTiltRad = targetTilt;
              sim.status = "finished";
              const evaluation = ch.evaluateForTier(
                guessX,
                currentCfg.learningTier
              );
              sim.outcome = {
                challengeId: "snow-algebra-gondola",
                evaluation,
                headline:
                  leftTotal > rightTotal
                    ? `Left Pan Too Heavy! (${leftTotal} kg vs ${rightTotal} kg)`
                    : `Right Pan Too Heavy! (${leftTotal} kg vs ${rightTotal} kg)`,
                detail: evaluation.feedback,
                metricLabel: "Imbalance",
                metricValue: `${Math.abs(imbalance)} kg`
              };
            }
          }

          reg.addForce({
            id: "gondola_left_weight",
            kind: "gravity",
            label: "Left Pan Weight",
            fx: 0,
            fy: -leftTotal * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(leftTotal)),
            formula: "F_L = (a·x + b)·g",
            substituted: `F_L = ${leftTotal} kg × ${g.toFixed(2)} = ${(leftTotal * g).toFixed(1)} N`
          });
          reg.addForce({
            id: "gondola_right_weight",
            kind: "gravity",
            label: "Right Pan Weight",
            fx: 0,
            fy: -rightTotal * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(rightTotal)),
            formula: "F_R = (c·x + d)·g",
            substituted: `F_R = ${rightTotal} kg × ${g.toFixed(2)} = ${(rightTotal * g).toFixed(1)} N`
          });
          reg.addForce({
            id: "gondola_fulcrum_normal",
            kind: "normal",
            label: "Fulcrum Normal",
            fx: 0,
            fy: (leftTotal + rightTotal) * g,
            fz: 0,
            massKg: Math.max(1, Math.abs(leftTotal + rightTotal)),
            formula: "F_N = (m_L + m_R)·g",
            substituted: `F_N = ${leftTotal + rightTotal} kg × ${g.toFixed(2)} = ${((leftTotal + rightTotal) * g).toFixed(1)} N`
          });

          sim.liveMetrics = [
            { label: "Left Side", value: `${leftTotal} kg` },
            { label: "Right Side", value: `${rightTotal} kg` },
            { label: "Difference", value: `${Math.abs(imbalance)} kg` }
          ];
        }

        // Sync pose from ballistic body
        sim.pose.x = sim.body.x;
        sim.pose.y = sim.body.y;
        sim.pose.z = sim.body.z;
        sim.pose.vx = sim.body.vx;
        sim.pose.vy = sim.body.vy;
        sim.pose.vz = sim.body.vz;
        sim.pose.wavePhase = sim.wavePhase;
        sim.pose.beamTiltRad = sim.beamTiltRad;

        // Update EnergyTracker
        const speedMs = Math.hypot(sim.body.vx, sim.body.vy, sim.body.vz);
        energy.update({
          massKg,
          speedMs,
          heightY: sim.body.y,
          gravityMs2: g
        });

        // Record actual path trail every 0.04 s
        sim.trailAccum += dt;
        if (sim.trailAccum >= 0.04) {
          sim.trailAccum = 0;
          sim.actualTrail.push({
            x: sim.body.x,
            y: sim.body.y,
            z: sim.body.z
          });
        }

        // Record 30 Hz ReplayBuffer frame
        replay.record(simT, { ...sim.pose }, reg, energy);

        sim.forces = reg.snapshot();
        sim.energy = energy.snapshot();
        sim.replayNormalized = 1;
      });
    }

    // Smooth real-time balance beam tilt while adjusting guessX on snow-algebra-gondola
    let algebraTiltMoving = false;
    if (
      currentCfg.challengeId === "snow-algebra-gondola" &&
      sim.status === "ready" &&
      !currentCfg.frozen
    ) {
      const p = currentCfg.challenge.params;
      const leftTotal = (p.leftCoeffA ?? 2) * currentCfg.userValue + (p.leftConstB ?? 4);
      const rightTotal = (p.rightCoeffC ?? 0) * currentCfg.userValue + (p.rightConstD ?? 14);
      const targetTilt = clamp(-(rightTotal - leftTotal) * 0.032, -0.34, 0.34);
      const tiltBlend = expDamp(8.5, Math.min(delta, 0.05));
      if (Math.abs(sim.beamTiltRad - targetTilt) > 0.0008) {
        sim.beamTiltRad = lerp(sim.beamTiltRad, targetTilt, tiltBlend);
        sim.pose.beamTiltRad = sim.beamTiltRad;
        algebraTiltMoving = true;
      } else if (sim.beamTiltRad !== targetTilt) {
        sim.beamTiltRad = targetTilt;
        sim.pose.beamTiltRad = targetTilt;
        algebraTiltMoving = true;
      }
    }

    // Smooth camera orbit follow (ALWAYS runs, even during Freeze-Frame [T]!)
    let desiredTarget: THREE.Vector3;
    if (currentCfg.challengeId === "bike-fraction-bridge") {
      const bridgeLengthM = currentCfg.challenge.params.bridgeLengthM ?? 12.0;
      desiredTarget =
        sim.status === "ready"
          ? new THREE.Vector3(0, 0.2, -bridgeLengthM * 0.42)
          : new THREE.Vector3(
              0,
              Math.max(-2.6, sim.pose.y + 0.4),
              clamp(sim.pose.z - 1.2, -bridgeLengthM - 0.5, 0.5)
            );
    } else if (currentCfg.challengeId === "snow-algebra-gondola") {
      desiredTarget = new THREE.Vector3(
        sim.status === "running" ? (sim.gondolaX + 7.0) * 0.14 - 0.9 : 0,
        2.8,
        -0.8
      );
    } else {
      desiredTarget = new THREE.Vector3(
        sim.pose.x,
        sim.pose.y + 0.95,
        sim.pose.z
      );
    }
    const followBlend = expDamp(4.8, Math.min(delta, 0.05));
    orbit.target.lerp(desiredTarget, followBlend);

    const cosP = Math.cos(orbit.pitch);
    const camX = orbit.target.x + orbit.distance * cosP * Math.sin(orbit.yaw);
    const camY = Math.max(
      0.5,
      orbit.target.y + orbit.distance * Math.sin(orbit.pitch)
    );
    const camZ = orbit.target.z + orbit.distance * cosP * Math.cos(orbit.yaw);
    camera.position.set(camX, camY, camZ);
    camera.lookAt(orbit.target.x, orbit.target.y, orbit.target.z);

    // Emit HUD & render state at ~30 Hz during active runs or live ambient animations
    sim.hudEmitAccum += delta;
    const isAmbientLive =
      !currentCfg.frozen &&
      (currentCfg.challengeId === "surf-hollow-barrel" ||
        currentCfg.challengeId === "bike-fraction-bridge" ||
        (currentCfg.challengeId === "snow-algebra-gondola" &&
          (algebraTiltMoving ||
            (currentCfg.challenge.params.leftConstB ?? 0) < 0 ||
            (currentCfg.challenge.params.rightConstD ?? 0) < 0)));
    if (
      (sim.status === "running" && !currentCfg.frozen && sim.hudEmitAccum >= 1 / 30) ||
      (algebraTiltMoving && sim.hudEmitAccum >= 1 / 30) ||
      (isAmbientLive && sim.hudEmitAccum >= 1 / 20)
    ) {
      sim.hudEmitAccum = 0;
      pushTelemetryToReact(false);
    } else if (sim.status === "finished" && sim.hudEmitAccum >= 0) {
      // Ensure final outcome flushes immediately once finished
      if (sim.hudEmitAccum < 900) {
        sim.hudEmitAccum = 999;
        pushTelemetryToReact(true);
      }
    }
  });

  const skyColor = getSkyColor(cfg.challengeId, cfg.planetId);
  const planet = PLANET_PRESETS[cfg.planetId];
  const sport = cfg.challenge.sport;
  const chParams = cfg.challenge.params;

  const vectorAnchor = useMemo<Vec3>(() => {
    if (cfg.challengeId === "snow-algebra-gondola") {
      return { x: 0, y: 3.1, z: 0 };
    }
    return {
      x: renderFrame.pose.x,
      y: renderFrame.pose.y + (cfg.challengeId === "surf-buoyancy-catch" ? 0.35 : 0.95),
      z: renderFrame.pose.z
    };
  }, [renderFrame.pose.x, renderFrame.pose.y, renderFrame.pose.z, cfg.challengeId]);

  const algebraLeftTotal =
    (chParams.leftCoeffA ?? 2) * cfg.userValue + (chParams.leftConstB ?? 4);
  const algebraRightTotal =
    (chParams.rightCoeffC ?? 0) * cfg.userValue + (chParams.rightConstD ?? 14);
  const algebraImbalance = algebraRightTotal - algebraLeftTotal;

  return (
    <>
      <color attach="background" args={[skyColor]} />

      {/* Bright Daylight Three-Point Lighting */}
      <hemisphereLight args={["#e0f2fe", "#94a3b8", 1.15]} />
      <directionalLight
        position={[14, 24, 16]}
        intensity={2.15}
        color="#fffbeb"
      />
      <directionalLight
        position={[-12, 10, -10]}
        intensity={0.55}
        color="#bae6fd"
      />

      {/* Tailored 3D Arena for Active Challenge (dynamically reshaped from challenge.params!) */}
      {cfg.challengeId === "skate-10-stair-gap" && (
        <SkateStairsArena
          dropM={chParams.dropM ?? 1.8}
          gapM={chParams.gapM ?? 4.2}
          stairCount={Math.max(4, Math.round(chParams.stairCount ?? 10))}
        />
      )}
      {cfg.challengeId === "skate-planet-ollie" && (
        <SkatePlanetOllieArena
          planetId={cfg.planetId}
          targetHeightM={chParams.targetHeightM ?? 0.54}
        />
      )}
      {cfg.challengeId === "snow-park-sweet-spot" && (
        <SnowSweetSpotArena
          angleDeg={chParams.angleDeg ?? 30}
          targetRangeM={chParams.targetRangeM ?? 18.0}
        />
      )}
      {cfg.challengeId === "snow-energy-drop" && (
        <SnowEnergyDropArena
          startDistanceM={cfg.userValue}
          slopeDeg={chParams.slopeDeg ?? 30}
          maxRampD={Math.max(42, Math.ceil(cfg.challenge.max + 4))}
        />
      )}
      {cfg.challengeId === "surf-hollow-barrel" && (
        <SurfBarrelArena
          periodSec={cfg.userValue}
          gravity={planet.gravityMs2}
          wavePhase={renderFrame.pose.wavePhase}
          beachSlope={chParams.beachSlope ?? 0.11}
          swellHeightM={chParams.swellHeightM ?? 2.0}
          targetXi={chParams.targetXi ?? 1.5}
        />
      )}
      {cfg.challengeId === "surf-buoyancy-catch" && <SurfBuoyancyArena />}
      {cfg.challengeId === "bike-canyon-drop" && (
        <BikeCanyonDropStage
          dropM={chParams.dropM ?? 8.0}
          gapM={chParams.gapM ?? 10.0}
          catchSlopeDeg={chParams.catchSlopeDeg ?? 35}
        />
      )}
      {cfg.challengeId === "bike-fraction-bridge" && (
        <FractionBridgeStage
          denominator={chParams.denominator ?? 8}
          existingNum={chParams.existingNum ?? 3}
          targetNum={chParams.targetNum ?? chParams.denominator ?? 8}
          bridgeLengthM={chParams.bridgeLengthM ?? 12.0}
          helperFracANum={chParams.helperFracANum ?? 0}
          helperFracADen={chParams.helperFracADen ?? 1}
          helperFracBNum={chParams.helperFracBNum ?? 0}
          helperFracBDen={chParams.helperFracBDen ?? 1}
          modeCode={chParams.modeCode ?? 0}
          userPlanks={Math.max(0, Math.round(cfg.userValue))}
          wavePhase={renderFrame.pose.wavePhase}
        />
      )}
      {cfg.challengeId === "snow-algebra-gondola" && (
        <AlgebraGondolaStage
          leftCoeffA={chParams.leftCoeffA ?? 2}
          leftConstB={chParams.leftConstB ?? 4}
          rightCoeffC={chParams.rightCoeffC ?? 0}
          rightConstD={chParams.rightConstD ?? 14}
          beamTiltRad={renderFrame.pose.beamTiltRad ?? 0}
          gondolaX={renderFrame.pose.x}
          isBalanced={Math.abs(algebraImbalance) < 1e-6}
          imbalanceAbs={Math.abs(algebraImbalance)}
          wavePhase={renderFrame.pose.wavePhase}
        />
      )}

      {/* Articulated Sport Rider */}
      {sport === "skate" && <SkaterRider pose={renderFrame.pose} />}
      {sport === "snow" && <SkierRider pose={renderFrame.pose} />}
      {sport === "surf" && (
        <SurferRider
          pose={renderFrame.pose}
          volumeL={cfg.challengeId === "surf-buoyancy-catch" ? cfg.userValue : 34}
          paddling={cfg.challengeId === "surf-buoyancy-catch"}
        />
      )}
      {sport === "bike" && <BikeRider pose={renderFrame.pose} />}

      {/* Live 3D Force Vector Overlay + Predicted vs. Actual Trajectory */}
      <ForceVectorOverlay
        visible={cfg.vectorsVisible}
        anchor={vectorAnchor}
        forces={renderFrame.forces}
        massKg={renderFrame.massKg}
        selectedForceId={cfg.selectedForceId}
        onSelectForce={(id) => labStore.onSelectForce?.(id)}
        predictedPoints={renderFrame.predictedPoints}
        actualTrail={renderFrame.actualTrail}
        showTrajectory={
          cfg.challengeId === "skate-10-stair-gap" ||
          cfg.challengeId === "skate-planet-ollie" ||
          cfg.challengeId === "snow-park-sweet-spot" ||
          cfg.challengeId === "snow-energy-drop" ||
          cfg.challengeId === "bike-canyon-drop"
        }
      />
    </>
  );
};

// ============================================================================
// WebGPU Error Boundary & Memoized StaticWebGPUCanvas
// ============================================================================

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class WebGPUErrorBoundary extends Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  public state: ErrorBoundaryState = { hasError: false, message: "" };

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "WebGPU renderer could not be initialized."
    };
  }

  public render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="webgpu-fallback">
          <div className="webgpu-fallback-card">
            <h3>WebGPU Viewport Notice</h3>
            <p>{this.state.message}</p>
            <p className="fallback-sub">
              Adventure Lab uses WebGPU via <code>@threegpu/fiber</code>. Please
              open in Chrome, Edge, or Safari with WebGPU enabled.
            </p>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const StaticWebGPUCanvas = React.memo(function StaticWebGPUCanvas() {
  return (
    <Canvas
      camera={{ position: [9, 5, 9], fov: 46, near: 0.1, far: 260 }}
      dpr={[1, 2]}
      style={{ width: "100%", height: "100%", display: "block" }}
      onCreated={({
        gl,
        size
      }: {
        gl: { setSize?: (w: number, h: number, updateStyle?: boolean) => void };
        size: { width: number; height: number };
      }) => {
        if (gl && typeof gl.setSize === "function") {
          gl.setSize(size.width, size.height, false);
        }
      }}
    >
      <LabSceneContent />
    </Canvas>
  );
});

export const LabScene: React.FC<LabSceneProps> = ({
  challenge,
  challengeId,
  learningTier,
  userValue,
  planetId,
  fidelity,
  vectorsVisible,
  frozen,
  selectedForceId,
  sendNonce,
  resetNonce,
  scrubNonce,
  scrubNormalized,
  onTelemetry,
  onSelectForce
}) => {
  const resolvedChallengeId = challengeId ?? challenge.id;

  // Bridge React props & callbacks into external store without re-rendering Canvas
  useEffect(() => {
    labStore.onTelemetry = onTelemetry;
    labStore.onSelectForce = onSelectForce;
  }, [onTelemetry, onSelectForce]);

  useEffect(() => {
    labStore.update({
      challenge,
      challengeId: resolvedChallengeId,
      learningTier,
      userValue,
      planetId,
      fidelity,
      vectorsVisible,
      frozen,
      selectedForceId,
      sendNonce,
      resetNonce,
      scrubNonce,
      scrubNormalized
    });
  }, [
    challenge,
    resolvedChallengeId,
    learningTier,
    userValue,
    planetId,
    fidelity,
    vectorsVisible,
    frozen,
    selectedForceId,
    sendNonce,
    resetNonce,
    scrubNonce,
    scrubNormalized
  ]);

  // Pointer-drag 3D orbit + scroll wheel zoom handlers
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    labStore.orbit.dragging = true;
    labStore.orbit.lastX = e.clientX;
    labStore.orbit.lastY = e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!labStore.orbit.dragging) return;
    const dx = e.clientX - labStore.orbit.lastX;
    const dy = e.clientY - labStore.orbit.lastY;
    labStore.orbit.lastX = e.clientX;
    labStore.orbit.lastY = e.clientY;
    labStore.orbit.yaw -= dx * 0.0075;
    labStore.orbit.pitch = clamp(labStore.orbit.pitch + dy * 0.006, 0.04, 1.32);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    labStore.orbit.dragging = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    labStore.orbit.distance = clamp(
      labStore.orbit.distance + e.deltaY * 0.012,
      4.0,
      48.0
    );
  };

  return (
    <div
      className="lab-viewport"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onWheel={handleWheel}
    >
      <WebGPUErrorBoundary>
        <StaticWebGPUCanvas />
      </WebGPUErrorBoundary>

      {/* Subtle bottom-center camera & trajectory legend */}
      <div className="viewport-legend" aria-hidden="true">
        {(resolvedChallengeId === "skate-10-stair-gap" ||
          resolvedChallengeId === "skate-planet-ollie" ||
          resolvedChallengeId === "snow-park-sweet-spot" ||
          resolvedChallengeId === "snow-energy-drop" ||
          resolvedChallengeId === "bike-canyon-drop") && (
          <>
            <span className="legend-pill">
              <span className="dot-pred" /> Predicted Arc
            </span>
            <span className="legend-pill">
              <span className="dot-actual" /> Actual Path
            </span>
          </>
        )}
        <span className="legend-pill">🖱️ Drag to Orbit · Scroll to Zoom</span>
      </div>
    </div>
  );
};

export default LabScene;
