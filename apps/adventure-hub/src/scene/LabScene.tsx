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
  type EnergySnapshot,
  type ForceEntry,
  type PhysicsFidelity,
  type PlanetId,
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
  challengeId: ChallengeId;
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
  challengeId: ChallengeId;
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
    challengeId: "skate-10-stair-gap",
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
      prev.challengeId === next.challengeId &&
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
        this.orbit.yaw = 0.85;
        this.orbit.pitch = 0.28;
        this.orbit.distance = 11.2;
        this.orbit.target.set(0, 1.0, -1.6);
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
    }
  }
}

const labStore = new LabBridgeStore();

// Helper geometry/physics functions
function stairSurfaceY(z: number): number {
  if (z >= 0) return 1.8;
  if (z <= -4.2) return 0;
  const stepIdx = Math.ceil(-z / 0.42);
  return Math.max(0, 1.8 - stepIdx * 0.18);
}

const DEG30 = (30 * Math.PI) / 180;
const SIN30 = Math.sin(DEG30);
const COS30 = Math.cos(DEG30);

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
    airborne: alpha < 0.5 ? a.airborne : b.airborne
  };
}

function getMassForChallenge(id: ChallengeId): number {
  const c = CHALLENGES[id];
  return c.params.massKg ?? (c.sport === "skate" ? 60 : 70);
}

function buildDynamicEvaluation(
  userValue: number,
  exactAnswer: number,
  tolerance: number,
  unit: string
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

  const feedback =
    stars >= 2
      ? `Dialed in! ${userValue.toFixed(2)} ${unit} hits the target window (exact ${exactAnswer.toFixed(2)} ${unit}).`
      : direction === "too_low"
        ? `Too low by ${errorAbs.toFixed(2)} ${unit} — try raising your value.`
        : `Too high by ${errorAbs.toFixed(2)} ${unit} — dial it down slightly.`;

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

// ============================================================================
// Tailored 3D Sport Arenas
// ============================================================================

const SkateStairsArena: React.FC = () => {
  const steps = useMemo(() => {
    const arr: { idx: number; y: number; z: number; h: number }[] = [];
    for (let i = 0; i < 10; i++) {
      const h = 1.8 - (i + 1) * 0.18;
      if (h > 0.01) {
        arr.push({
          idx: i,
          y: h * 0.5,
          z: -i * 0.42 - 0.21,
          h
        });
      }
    }
    return arr;
  }, []);

  return (
    <group name="skate-10-stair-arena">
      {/* Ground Plaza */}
      <mesh position={[0, -0.1, -3.0]} receiveShadow>
        <boxGeometry args={[28, 0.2, 30]} />
        <meshStandardMaterial color="#cbd5e1" roughness={0.85} />
      </mesh>

      {/* Upper Concrete Deck (y = 1.80 m, z = 0..+6) */}
      <mesh position={[0, 0.9, 3.0]} receiveShadow>
        <boxGeometry args={[6.4, 1.8, 6.0]} />
        <meshStandardMaterial color="#94a3b8" roughness={0.78} />
      </mesh>
      {/* Crisp lip coping bar at z = 0 */}
      <mesh position={[0, 1.81, 0]}>
        <boxGeometry args={[6.42, 0.06, 0.08]} />
        <meshStandardMaterial
          color="#facc15"
          emissive="#f59e0b"
          emissiveIntensity={0.45}
          roughness={0.35}
        />
      </mesh>

      {/* 10 Concrete Steps */}
      {steps.map((s) => (
        <group key={s.idx}>
          <mesh position={[0, s.y, s.z]}>
            <boxGeometry args={[5.8, s.h, 0.42]} />
            <meshStandardMaterial
              color={s.idx % 2 === 0 ? "#aebbc9" : "#9aa8b8"}
              roughness={0.8}
            />
          </mesh>
          {/* Step edge highlight strip */}
          <mesh position={[0, s.h, s.z - 0.19]}>
            <boxGeometry args={[5.82, 0.025, 0.04]} />
            <meshStandardMaterial color="#e2e8f0" roughness={0.5} />
          </mesh>
        </group>
      ))}

      {/* Side Steel Handrail descending beside stairs */}
      <group position={[2.65, 0, 0]}>
        <mesh position={[0, 1.44, -2.1]} rotation={[1.1659, 0, 0]}>
          <cylinderGeometry args={[0.04, 0.04, 4.57, 12]} />
          <meshStandardMaterial color="#38bdf8" metalness={0.7} roughness={0.25} />
        </mesh>
        <mesh position={[0, 2.07, -0.05]}>
          <cylinderGeometry args={[0.032, 0.032, 0.54, 10]} />
          <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.3} />
        </mesh>
        <mesh position={[0, 0.27, -4.15]}>
          <cylinderGeometry args={[0.032, 0.032, 0.54, 10]} />
          <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.3} />
        </mesh>
      </group>

      {/* Glowing Green Landing Target Pad at z <= -4.20 m */}
      <mesh position={[0, 0.015, -5.45]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[5.8, 2.5]} />
        <meshStandardMaterial
          color="#10b981"
          emissive="#10b981"
          emissiveIntensity={0.45}
          transparent
          opacity={0.72}
        />
      </mesh>
      {/* Exact 4.20 m clearance threshold bar */}
      <mesh position={[0, 0.03, -4.2]}>
        <boxGeometry args={[6.0, 0.04, 0.1]} />
        <meshStandardMaterial
          color="#22c55e"
          emissive="#22c55e"
          emissiveIntensity={1.0}
        />
      </mesh>

      {/* Measurement Guide Pillars: 1.80 m DROP & 4.20 m GAP */}
      <group position={[-3.35, 0, 0]}>
        {/* Vertical 1.80 m Drop Bar */}
        <mesh position={[0, 0.9, 0]}>
          <cylinderGeometry args={[0.035, 0.035, 1.8, 10]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={0.75}
          />
        </mesh>
        {/* Horizontal 4.20 m Gap Bar */}
        <mesh position={[0, 0.06, -2.1]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.035, 0.035, 4.2, 10]} />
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

const SkatePlanetOllieArena: React.FC<{ planetId: PlanetId }> = ({ planetId }) => {
  const groundColor =
    planetId === "moon"
      ? "#64748b"
      : planetId === "mars"
        ? "#b45309"
        : planetId === "jupiter"
          ? "#a16207"
          : "#cbd5e1";

  return (
    <group name="skate-planet-ollie-arena">
      {/* Plaza Floor */}
      <mesh position={[0, -0.1, -1.0]} receiveShadow>
        <boxGeometry args={[26, 0.2, 26]} />
        <meshStandardMaterial color={groundColor} roughness={0.88} />
      </mesh>

      {/* Flatbar Handrail (0.54 m height at z = 0) */}
      <group position={[0, 0, 0]}>
        <mesh position={[0, 0.54, 0]} rotation={[0, 0, Math.PI / 2]}>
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
          <mesh key={idx} position={[xPos, 0.27, 0]}>
            <cylinderGeometry args={[0.03, 0.03, 0.54, 10]} />
            <meshStandardMaterial color="#334155" metalness={0.75} roughness={0.3} />
          </mesh>
        ))}
      </group>

      {/* Height Calibration Pole (0.54 m rail mark + 1.5 m + 3.27 m Moon peak mark!) */}
      <group position={[-2.4, 0, 0]}>
        <mesh position={[0, 2.0, 0]}>
          <cylinderGeometry args={[0.03, 0.03, 4.0, 10]} />
          <meshStandardMaterial color="#e2e8f0" roughness={0.4} />
        </mesh>
        {/* 0.54 m Earth Rail Marker */}
        <mesh position={[0.25, 0.54, 0]}>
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
        {/* 3.27 m Moon Ollie Marker */}
        <mesh position={[0.3, 3.27, 0]}>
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

const SnowSweetSpotArena: React.FC = () => {
  const kickerGeo = useMemo(() => {
    const shape = new THREE.Shape();
    // 2D cross section in (z, y): ramp climbs from z=+4.15,y=0 to z=0,y=2.40 (30°)
    shape.moveTo(0, 0);
    shape.lineTo(4.157, 0);
    shape.lineTo(0, 2.4);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 6.4,
      bevelEnabled: false
    });
    // Map shape X -> world Z, shape Y -> world Y, extrude Z -> world X centered
    geo.translate(0, 0, -3.2);
    geo.rotateY(-Math.PI / 2);
    return geo;
  }, []);

  useEffect(() => {
    return () => {
      kickerGeo.dispose();
    };
  }, [kickerGeo]);

  return (
    <group name="snow-sweet-spot-arena">
      {/* Expansive snowy valley floor */}
      <mesh position={[0, -0.15, -10]} receiveShadow>
        <boxGeometry args={[60, 0.3, 60]} />
        <meshStandardMaterial color="#eef6ff" roughness={0.82} />
      </mesh>

      {/* 30° Snow Kicker Ramp rising to lip (z = 0, y = 2.4 m) */}
      <mesh geometry={kickerGeo} position={[0, 0, 0]}>
        <meshStandardMaterial color="#ffffff" roughness={0.68} />
      </mesh>
      {/* Glowing lip stripe */}
      <mesh position={[0, 2.42, 0]}>
        <boxGeometry args={[6.4, 0.06, 0.14]} />
        <meshStandardMaterial
          color="#38bdf8"
          emissive="#0ea5e9"
          emissiveIntensity={0.8}
        />
      </mesh>

      {/* 18.0 m Level Tabletop Deck (y = 2.40 m, z = 0 to -24 m) */}
      <mesh position={[0, 1.2, -12.0]}>
        <boxGeometry args={[6.4, 2.4, 24.0]} />
        <meshStandardMaterial color="#f1f5f9" roughness={0.78} />
      </mesh>

      {/* Distance markers at 6m, 12m */}
      {[-6, -12].map((zMark) => (
        <mesh key={zMark} position={[0, 2.42, zMark]}>
          <boxGeometry args={[6.2, 0.02, 0.1]} />
          <meshStandardMaterial color="#94a3b8" roughness={0.5} />
        </mesh>
      ))}

      {/* Glowing Emerald SWEET SPOT Landing Zone centered at z = -18.0 m */}
      <mesh position={[0, 2.425, -18.0]} rotation={[-Math.PI / 2, 0, 0]}>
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
        <group key={i} position={[xFlag, 2.4, -18.0]}>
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
      <AlpinePineTree position={[-8.5, 0, -14]} scale={1.45} />
      <AlpinePineTree position={[7.4, 0, -8]} scale={1.3} />
      <AlpinePineTree position={[8.6, 0, -19]} scale={1.5} />
      <AlpinePineTree position={[-6.8, 0, 3]} scale={1.15} />
    </group>
  );
};

const SnowEnergyDropArena: React.FC<{ startDistanceM: number }> = ({
  startDistanceM
}) => {
  const rampGeo = useMemo(() => {
    const maxD = 42;
    const baseZ = maxD * COS30;
    const topY = maxD * SIN30;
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
  }, []);

  useEffect(() => {
    return () => {
      rampGeo.dispose();
    };
  }, [rampGeo]);

  const gateD = clamp(startDistanceM, 5, 40);
  const gateZ = gateD * COS30;
  const gateY = gateD * SIN30;

  return (
    <group name="snow-energy-drop-arena">
      {/* Snowy Alpine Floor */}
      <mesh position={[0, -0.15, 10]} receiveShadow>
        <boxGeometry args={[70, 0.3, 85]} />
        <meshStandardMaterial color="#eef6ff" roughness={0.85} />
      </mesh>

      {/* 30° Snow In-Run Ramp */}
      <mesh geometry={rampGeo}>
        <meshStandardMaterial color="#ffffff" roughness={0.65} />
      </mesh>

      {/* Distance markers at 10m, 20m, 30m along slope */}
      {[10, 20, 30].map((dMark) => (
        <mesh
          key={dMark}
          position={[0, dMark * SIN30 + 0.04, dMark * COS30]}
          rotation={[-DEG30, 0, 0]}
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

      {/* Speed Radar Lip Gate at z = 0, y = 0 (TARGET: 14.0 m/s) */}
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
}> = ({ periodSec, gravity, wavePhase }) => {
  const wave = useMemo(
    () => computeAiryWavePhysics(2.0, periodSec, 2.0, 0.11, gravity),
    [periodSec, gravity]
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

  useEffect(() => {
    const pos = waveGeo.attributes.position as THREE.BufferAttribute;
    const xi = wave.iribarrenNumber;
    // Hollowness peaks nicely around plunging ξ = 1.1..2.4 (target 1.50!)
    const hollowness = clamp((xi - 0.55) / 1.1, 0, 1.35);
    const waveHeight = clamp(1.35 + hollowness * 1.45, 1.2, 3.2);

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
  }, [waveGeo, baseXZ, wave.iribarrenNumber, wavePhase]);

  useEffect(() => {
    return () => {
      waveGeo.dispose();
    };
  }, [waveGeo]);

  // Arching barrel lip cylinder when peeling/plunging
  const curlAmount = clamp((wave.iribarrenNumber - 0.65) / 1.0, 0, 1.25);
  const barrelRadius = clamp(0.85 + curlAmount * 0.8, 0.75, 1.75);
  const arcAngle = clamp(curlAmount * Math.PI * 0.82, 0.08, Math.PI * 0.92);

  return (
    <group name="surf-hollow-barrel-arena">
      {/* Shallow Reef Seabed Floor */}
      <mesh position={[0, -0.5, 0]} rotation={[-Math.PI / 2, 0, 0]}>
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

      {/* Curling Hollow Barrel Lip Hood (grows dramatically at ξ ≈ 1.50!) */}
      {curlAmount > 0.12 && (
        <group position={[0, 1.35 + curlAmount * 0.35, -1.65]}>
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
        position={[0, 1.45 + curlAmount * 1.15, -1.6 - curlAmount * 0.95]}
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
  wavePhase: number;
  predictedPoints: Vec3[];
  actualTrail: Vec3[];
  trailAccum: number;
  forces: ForceEntry[];
  energy: EnergySnapshot;
  outcome: LabRunOutcome | null;
  liveMetrics: { label: string; value: string }[];
  replayNormalized: number;
  isScrubbing: boolean;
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
    wavePhase: 0,
    predictedPoints: [],
    actualTrail: [],
    trailAccum: 0,
    forces: [],
    energy: { ...DEFAULT_ENERGY },
    outcome: null,
    liveMetrics: [],
    replayNormalized: 0,
    isScrubbing: false,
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
      const massKg = getMassForChallenge(nextCfg.challengeId);

      replay.clear();
      reg.clear(massKg);
      sim.status = "ready";
      sim.simTime = 0;
      sim.phase = "approach";
      sim.phaseTimer = 0;
      sim.apexY = 0;
      sim.lipSpeedMs = 0;
      sim.landingZ = 0;
      sim.predictedPoints = [];
      sim.actualTrail = [];
      sim.trailAccum = 0;
      sim.outcome = null;
      sim.replayNormalized = 0;
      sim.isScrubbing = false;

      sim.body.massKg = massKg;
      sim.body.airDensity = planet.rhoKgM3;
      sim.body.dragAreaCdA =
        CHALLENGES[nextCfg.challengeId].sport === "snow" ? 0.42 : 0.35;
      sim.body.vx = 0;
      sim.body.vy = 0;
      sim.body.vz = 0;

      let refY = 0;
      let startX = 0;
      let startY = 0;
      let startZ = 0;
      let pitch = 0;

      switch (nextCfg.challengeId) {
        case "skate-10-stair-gap":
          startY = 1.8;
          startZ = 3.2;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Drop Δy", value: "1.80 m" },
            { label: "Gap Δz", value: "4.20 m" }
          ];
          break;

        case "skate-planet-ollie":
          startY = 0;
          startZ = 2.4;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Planet g", value: `${g.toFixed(2)} m/s²` },
            { label: "Rail Height", value: "0.54 m" }
          ];
          break;

        case "snow-park-sweet-spot":
          startY = 0;
          startZ = 4.15;
          refY = 0;
          computeInclinedPlaneForces(massKg, g, { x: 0, y: 1, z: 0 }, 0, 0, 0, reg);
          sim.liveMetrics = [
            { label: "Kicker Angle", value: "30°" },
            { label: "Target Range", value: "18.0 m" }
          ];
          break;

        case "snow-energy-drop": {
          const d = clamp(nextCfg.userValue, 5, 40);
          startZ = d * COS30;
          startY = d * SIN30;
          pitch = -DEG30;
          refY = 0;
          computeInclinedPlaneForces(
            massKg,
            g,
            { x: 0, y: COS30, z: -SIN30 },
            0,
            0,
            0,
            reg
          );
          sim.liveMetrics = [
            { label: "Start Height", value: `${startY.toFixed(2)} m` },
            { label: "Target Speed", value: "14.0 m/s" }
          ];
          break;
        }

        case "surf-hollow-barrel": {
          const wave = computeAiryWavePhysics(2.0, nextCfg.userValue, 2.0, 0.11, g);
          startX = -3.8;
          startY = 1.05;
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
          const buoy = computeSurfboardBuoyancy(
            nextCfg.userValue,
            massKg,
            SEAWATER_DENSITY_KG_M3,
            g
          );
          startY = clamp((buoy.supportRatio - 0.5) * 0.72, -0.38, 0.35);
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
            substituted: `F_B = 1025 × ${buoy.volumeM3.toFixed(4)} × ${g.toFixed(2)} = ${buoy.buoyantForceN.toFixed(1)} N`
          });
          sim.liveMetrics = [
            { label: "Support %", value: `${buoy.supportPercent.toFixed(1)}%` },
            { label: "Buoyancy F_B", value: `${buoy.buoyantForceN.toFixed(1)} N` },
            { label: "Weight F_g", value: `${buoy.weightN.toFixed(1)} N` }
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
        yaw: nextCfg.challengeId === "surf-hollow-barrel" ? -Math.PI / 2 : 0,
        roll: 0,
        wheelSpin: 0,
        wavePhase: sim.wavePhase,
        airborne: false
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

      sim.status = "running";
      sim.simTime = 0;
      sim.actualTrail = [{ x: sim.body.x, y: sim.body.y, z: sim.body.z }];

      switch (nextCfg.challengeId) {
        case "skate-10-stair-gap": {
          sim.phase = "approach";
          sim.body.vz = -val;
          const pred = predictTrajectory(
            { x: 0, y: 1.8, z: 0 },
            { x: 0, y: 0, z: -val },
            g,
            {
              surfaceHeightFn: (_x, z) => stairSurfaceY(z),
              massKg: 60,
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
          const launchVy = val / 60;
          const pred = predictTrajectory(
            { x: 0, y: 0, z: 0.95 },
            { x: 0, y: launchVy, z: -3.4 },
            g,
            {
              surfaceHeightFn: () => 0,
              massKg: 60,
              dragAreaCdA: 0.35,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "snow-park-sweet-spot": {
          sim.phase = "approach";
          sim.body.vz = -val * COS30;
          sim.body.vy = val * SIN30;
          const pred = predictTrajectory(
            { x: 0, y: 2.4, z: 0 },
            { x: 0, y: val * SIN30, z: -val * COS30 },
            g,
            {
              surfaceHeightFn: () => 2.4,
              massKg: 70,
              dragAreaCdA: 0.42,
              airDensity: planet.rhoKgM3,
              dragEnabled
            }
          );
          sim.predictedPoints = pred.points;
          break;
        }

        case "snow-energy-drop": {
          sim.phase = "approach";
          const d = clamp(val, 5, 40);
          sim.body.z = d * COS30;
          sim.body.y = d * SIN30;
          sim.body.vz = 0;
          sim.body.vy = 0;
          energy.reset({ referenceY: 0 });
          energy.update({
            massKg: 70,
            speedMs: 0,
            heightY: sim.body.y,
            gravityMs2: g
          });
          break;
        }

        case "surf-hollow-barrel": {
          sim.phase = "carve";
          sim.body.x = -5.2;
          sim.body.y = 1.45;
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
      sim.lastSendNonce = cfg.sendNonce;
      sim.lastResetNonce = cfg.resetNonce;
      sim.lastScrubNonce = cfg.scrubNonce;
      resetSimulation(cfg, true);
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
      const massKg = sim.body.massKg;
      const workOut = { dragWorkJ: 0 };

      sim.simTime = stepFixed120Hz(delta, sim.simTime, (dt, simT) => {
        if (sim.status !== "running") return;
        reg.clear(massKg);
        sim.phaseTimer += dt;

        // ------------------------------------------------------------------
        // 1. SKATE 10-STAIR GAP
        // ------------------------------------------------------------------
        if (currentCfg.challengeId === "skate-10-stair-gap") {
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
            sim.body.y = 1.8;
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
            const groundY = stairSurfaceY(sim.body.z);
            sim.pose.pitch = clamp(sim.body.vy * 0.045, -0.35, 0.25);

            if (sim.body.y <= groundY) {
              sim.body.y = groundY;
              sim.landingZ = sim.body.z;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;
              sim.pose.pitch = 0;

              const distM = -sim.landingZ;
              const cleared = distM >= 4.2;
              const evaluation = CHALLENGES["skate-10-stair-gap"].evaluateAnswer(
                currentCfg.userValue
              );
              const clippedStep = Math.min(10, Math.max(1, Math.ceil(distM / 0.42)));

              sim.outcome = {
                challengeId: "skate-10-stair-gap",
                evaluation,
                headline: cleared
                  ? `Landed at ${distM.toFixed(2)} m — Cleared the 4.20 m 10-Stair Gap!`
                  : `Clipped Step ${clippedStep} at ${distM.toFixed(2)} m (short by ${(4.2 - distM).toFixed(2)} m)`,
                detail: evaluation.feedback,
                metricLabel: "Horizontal Jump",
                metricValue: `${distM.toFixed(2)} m`
              };
            }
          } else if (sim.phase === "landed") {
            const cleared = -sim.landingZ >= 4.2;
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
            sim.body.y = stairSurfaceY(sim.body.z);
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
            { label: "Clear Target", value: "4.20 m" }
          ];
        }

        // ------------------------------------------------------------------
        // 2. SKATE PLANET OLLIE
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "skate-planet-ollie") {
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

              const sol = solvePlanetOllie(currentCfg.planetId, massKg, 0.54);
              const evaluation =
                currentCfg.planetId === "earth"
                  ? CHALLENGES["skate-planet-ollie"].evaluateAnswer(J)
                  : buildDynamicEvaluation(
                      J,
                      sol.requiredImpulseNs,
                      Math.max(4.0, sol.requiredImpulseNs * 0.04),
                      "N·s"
                    );
              const clearedRail = sim.apexY >= 0.535;
              const earthCompareH = computeOllieHeight(195.3 / massKg, g);

              sim.outcome = {
                challengeId: "skate-planet-ollie",
                evaluation,
                headline: clearedRail
                  ? `Soared ${sim.apexY.toFixed(2)} m high on ${planet.label} — Cleared the 0.54 m Rail!`
                  : `Reached ${sim.apexY.toFixed(2)} m — Clipped the 0.54 m Handrail`,
                detail:
                  currentCfg.planetId !== "earth"
                    ? `${planet.label} (g=${g} m/s²): needs ${sol.requiredImpulseNs.toFixed(1)} N·s for 0.54 m, while Earth's 195.3 N·s pops ${earthCompareH.toFixed(2)} m!`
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
          const v0 = currentCfg.userValue;
          if (sim.phase === "approach") {
            const rampNormal = { x: 0, y: COS30, z: SIN30 };
            computeInclinedPlaneForces(
              massKg,
              g,
              rampNormal,
              0,
              -v0 * COS30,
              0,
              reg
            );
            sim.body.z -= v0 * COS30 * dt;
            sim.body.y = Math.max(0, (4.157 - sim.body.z) * Math.tan(DEG30));
            sim.body.vz = -v0 * COS30;
            sim.body.vy = v0 * SIN30;
            sim.pose.pitch = DEG30;
            if (sim.body.z <= 0) {
              sim.body.z = 0;
              sim.body.y = 2.4;
              sim.body.vz = -v0 * COS30;
              sim.body.vy = v0 * SIN30;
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

            if (sim.body.y <= 2.4 && sim.body.vy < 0) {
              sim.body.y = 2.4;
              sim.landingZ = sim.body.z;
              sim.phase = "landed";
              sim.phaseTimer = 0;
              sim.pose.airborne = false;
              sim.pose.pitch = 0;

              const rangeM = -sim.landingZ;
              const evaluation = CHALLENGES["snow-park-sweet-spot"].evaluateAnswer(
                v0
              );
              const diff = rangeM - 18.0;
              sim.outcome = {
                challengeId: "snow-park-sweet-spot",
                evaluation,
                headline:
                  Math.abs(diff) <= 0.9
                    ? `Stomped at ${rangeM.toFixed(2)} m — Right on the 18.0 m Sweet Spot!`
                    : diff < 0
                      ? `Knuckled at ${rangeM.toFixed(2)} m (${Math.abs(diff).toFixed(2)} m short of 18.0 m)`
                      : `Overshot to ${rangeM.toFixed(2)} m (${diff.toFixed(2)} m past 18.0 m)`,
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
            { label: "Sweet Spot", value: "18.0 m" }
          ];
        }

        // ------------------------------------------------------------------
        // 4. SNOW START-GATE ENERGY DROP
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "snow-energy-drop") {
          const muK = currentCfg.fidelity === "textbook" ? 0 : 0.04;
          if (sim.phase === "approach") {
            const slopeNormal = { x: 0, y: COS30, z: -SIN30 };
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
            sim.body.y = Math.max(0, sim.body.z * Math.tan(DEG30));
            sim.pose.pitch = -DEG30;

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

              const evaluation = CHALLENGES["snow-energy-drop"].evaluateAnswer(
                currentCfg.userValue
              );
              const diffV = sim.lipSpeedMs - 14.0;
              sim.outcome = {
                challengeId: "snow-energy-drop",
                evaluation,
                headline:
                  Math.abs(diffV) <= 0.35
                    ? `Hit the Lip at ${sim.lipSpeedMs.toFixed(2)} m/s — Target 14.0 m/s Nailed!`
                    : diffV < 0
                      ? `Lip Speed ${sim.lipSpeedMs.toFixed(2)} m/s — Too Slow (Target 14.0 m/s)`
                      : `Lip Speed ${sim.lipSpeedMs.toFixed(2)} m/s — Too Fast (Target 14.0 m/s)`,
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
            { label: "Target Lip v", value: "14.0 m/s" }
          ];
        }

        // ------------------------------------------------------------------
        // 5. SURF HOLLOW BARREL
        // ------------------------------------------------------------------
        else if (currentCfg.challengeId === "surf-hollow-barrel") {
          const T = currentCfg.userValue;
          const wave = computeAiryWavePhysics(2.0, T, 2.0, 0.11, g);
          const carveSpeed = clamp(wave.shallowSpeedMs * 1.15, 4.5, 11.5);
          const duration = 2.6;
          const u = clamp(sim.phaseTimer / duration, 0, 1);

          // Surfer carves smoothly along the turquoise wave face from x=-5.2 to x=+5.2
          const nextX = lerp(-5.2, 5.2, u);
          const carveOsc = Math.sin(u * Math.PI * 2);
          const nextY = 1.05 + 0.45 * Math.sin(u * Math.PI) + 0.18 * carveOsc;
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
            const evaluation = CHALLENGES["surf-hollow-barrel"].evaluateAnswer(T);
            sim.outcome = {
              challengeId: "surf-hollow-barrel",
              evaluation,
              headline:
                wave.breakerType === "plunging" && evaluation.passed
                  ? `Hollow Plunging Barrel Dialed! (ξ = ${wave.iribarrenNumber.toFixed(2)}, L₀ = ${wave.deepWavelengthM.toFixed(0)} m)`
                  : `Wave Classified as ${wave.breakerType.toUpperCase()} (ξ = ${wave.iribarrenNumber.toFixed(2)} vs target 1.50)`,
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
          const volumeL = currentCfg.userValue;
          const buoy = computeSurfboardBuoyancy(
            volumeL,
            massKg,
            SEAWATER_DENSITY_KG_M3,
            g
          );
          const eqY = clamp((buoy.supportRatio - 0.5) * 0.72, -0.38, 0.35);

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
            substituted: `F_B = 1025 × ${buoy.volumeM3.toFixed(4)} × ${g.toFixed(2)} = ${buoy.buoyantForceN.toFixed(1)} N`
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
            const evaluation = CHALLENGES["surf-buoyancy-catch"].evaluateAnswer(
              volumeL
            );
            sim.outcome = {
              challengeId: "surf-buoyancy-catch",
              evaluation,
              headline:
                buoy.supportPercent >= 49.0 && evaluation.passed
                  ? `${volumeL.toFixed(2)} L Board Floats at ${buoy.supportPercent.toFixed(1)}% Support — Easy Wave Catch!`
                  : buoy.supportPercent < 49.0
                    ? `${volumeL.toFixed(2)} L Sinks Too Deep (${buoy.supportPercent.toFixed(1)}% < 50% target)`
                    : `${volumeL.toFixed(2)} L Over-Buoyant (${buoy.supportPercent.toFixed(1)}% support — try closer to 34.15 L)`,
              detail: evaluation.feedback,
              metricLabel: "Buoyant Support",
              metricValue: `${buoy.supportPercent.toFixed(1)}%`
            };
          }
        }

        // Sync pose from ballistic body
        sim.pose.x = sim.body.x;
        sim.pose.y = sim.body.y;
        sim.pose.z = sim.body.z;
        sim.pose.vx = sim.body.vx;
        sim.pose.vy = sim.body.vy;
        sim.pose.vz = sim.body.vz;
        sim.pose.wavePhase = sim.wavePhase;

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

    // Smooth camera orbit follow (ALWAYS runs, even during Freeze-Frame [T]!)
    const desiredTarget = new THREE.Vector3(
      sim.pose.x,
      sim.pose.y + 0.95,
      sim.pose.z
    );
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

    // Emit HUD & render state at ~30 Hz during active runs or ocean animation
    sim.hudEmitAccum += delta;
    const isOceanLive =
      currentCfg.challengeId === "surf-hollow-barrel" && !currentCfg.frozen;
    if (
      (sim.status === "running" && !currentCfg.frozen && sim.hudEmitAccum >= 1 / 30) ||
      (isOceanLive && sim.hudEmitAccum >= 1 / 24)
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
  const sport = CHALLENGES[cfg.challengeId].sport;

  const vectorAnchor = useMemo<Vec3>(
    () => ({
      x: renderFrame.pose.x,
      y: renderFrame.pose.y + (cfg.challengeId === "surf-buoyancy-catch" ? 0.35 : 0.95),
      z: renderFrame.pose.z
    }),
    [renderFrame.pose.x, renderFrame.pose.y, renderFrame.pose.z, cfg.challengeId]
  );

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

      {/* Tailored 3D Arena for Active Challenge */}
      {cfg.challengeId === "skate-10-stair-gap" && <SkateStairsArena />}
      {cfg.challengeId === "skate-planet-ollie" && (
        <SkatePlanetOllieArena planetId={cfg.planetId} />
      )}
      {cfg.challengeId === "snow-park-sweet-spot" && <SnowSweetSpotArena />}
      {cfg.challengeId === "snow-energy-drop" && (
        <SnowEnergyDropArena startDistanceM={cfg.userValue} />
      )}
      {cfg.challengeId === "surf-hollow-barrel" && (
        <SurfBarrelArena
          periodSec={cfg.userValue}
          gravity={planet.gravityMs2}
          wavePhase={renderFrame.pose.wavePhase}
        />
      )}
      {cfg.challengeId === "surf-buoyancy-catch" && <SurfBuoyancyArena />}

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
          cfg.challengeId === "snow-energy-drop"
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
  challengeId,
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
  // Bridge React props & callbacks into external store without re-rendering Canvas
  useEffect(() => {
    labStore.onTelemetry = onTelemetry;
    labStore.onSelectForce = onSelectForce;
  }, [onTelemetry, onSelectForce]);

  useEffect(() => {
    labStore.update({
      challengeId,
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
    challengeId,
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
        <span className="legend-pill">
          <span className="dot-pred" /> Predicted Arc
        </span>
        <span className="legend-pill">
          <span className="dot-actual" /> Actual Path
        </span>
        <span className="legend-pill">🖱️ Drag to Orbit · Scroll to Zoom</span>
      </div>
    </div>
  );
};

export default LabScene;
