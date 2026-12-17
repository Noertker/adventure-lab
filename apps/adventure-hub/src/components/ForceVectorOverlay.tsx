import React, { useMemo } from "react";
import * as THREE from "three/webgpu";
import {
  FORCE_STYLE_META,
  clamp,
  type ForceEntry,
  type Vec3
} from "@adventure-lab/physics";

export interface ForceVectorOverlayProps {
  visible: boolean;
  anchor: Readonly<Vec3>;
  forces: readonly ForceEntry[];
  massKg: number;
  selectedForceId: string | null;
  onSelectForce?: (forceId: string | null) => void;
  predictedPoints?: readonly Vec3[];
  actualTrail?: readonly Vec3[];
  showTrajectory?: boolean;
}

const UP_VEC = new THREE.Vector3(0, 1, 0);

interface ComputedArrow {
  entry: ForceEntry;
  color: string;
  dashed: boolean;
  length: number;
  quaternion: THREE.Quaternion;
  offsetY: number;
}

function downsamplePoints(points: readonly Vec3[], maxCount: number): Vec3[] {
  if (points.length <= maxCount) return points.slice();
  const result: Vec3[] = [];
  const step = (points.length - 1) / (maxCount - 1);
  for (let i = 0; i < maxCount; i++) {
    const idx = Math.min(points.length - 1, Math.round(i * step));
    result.push(points[idx]);
  }
  return result;
}

const ForceArrowMesh: React.FC<{
  arrow: ComputedArrow;
  isSelected: boolean;
  onSelect?: (id: string) => void;
}> = React.memo(({ arrow, isSelected, onSelect }) => {
  const { entry, color, dashed, length, quaternion, offsetY } = arrow;
  const headLength = Math.min(0.32, length * 0.34);
  const shaftLength = Math.max(0.08, length - headLength);
  const baseRadius = isSelected ? 0.056 : 0.04;
  const headRadius = isSelected ? 0.135 : 0.105;
  const emissiveIntensity = isSelected ? 1.15 : 0.42;

  const dashSegments = useMemo(() => {
    if (!dashed) return null;
    const count = Math.max(2, Math.floor(shaftLength / 0.22));
    const stride = shaftLength / count;
    const segLen = stride * 0.58;
    const items: { y: number; len: number }[] = [];
    for (let i = 0; i < count; i++) {
      items.push({ y: i * stride + segLen * 0.5, len: segLen });
    }
    return items;
  }, [dashed, shaftLength]);

  return (
    <group
      position={[0, offsetY, 0]}
      quaternion={[quaternion.x, quaternion.y, quaternion.z, quaternion.w]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect?.(entry.id);
      }}
    >
      {/* Anchor collar */}
      <mesh position={[0, 0.02, 0]}>
        <sphereGeometry args={[baseRadius * 1.45, 12, 12]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={emissiveIntensity}
          roughness={0.25}
          metalness={0.15}
        />
      </mesh>

      {/* Shaft (solid or dashed) */}
      {dashSegments ? (
        dashSegments.map((seg, i) => (
          <mesh key={i} position={[0, seg.y, 0]}>
            <cylinderGeometry args={[baseRadius, baseRadius, seg.len, 12]} />
            <meshStandardMaterial
              color={color}
              emissive={color}
              emissiveIntensity={emissiveIntensity}
              roughness={0.28}
              metalness={0.15}
            />
          </mesh>
        ))
      ) : (
        <mesh position={[0, shaftLength * 0.5, 0]}>
          <cylinderGeometry args={[baseRadius, baseRadius, shaftLength, 14]} />
          <meshStandardMaterial
            color={color}
            emissive={color}
            emissiveIntensity={emissiveIntensity}
            roughness={0.28}
            metalness={0.15}
          />
        </mesh>
      )}

      {/* Arrowhead cone */}
      <mesh position={[0, shaftLength + headLength * 0.5, 0]}>
        <coneGeometry args={[headRadius, headLength, 16]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={emissiveIntensity + 0.15}
          roughness={0.22}
          metalness={0.1}
        />
      </mesh>

      {/* Selection halo ring near tip */}
      {isSelected && (
        <mesh
          position={[0, shaftLength + headLength * 0.25, 0]}
          rotation={[Math.PI / 2, 0, 0]}
        >
          <torusGeometry args={[headRadius * 1.45, 0.022, 10, 24]} />
          <meshStandardMaterial
            color="#ffffff"
            emissive={color}
            emissiveIntensity={1.6}
            roughness={0.15}
          />
        </mesh>
      )}
    </group>
  );
});

export const ForceVectorOverlay: React.FC<ForceVectorOverlayProps> = ({
  visible,
  anchor,
  forces,
  massKg,
  selectedForceId,
  onSelectForce,
  predictedPoints = [],
  actualTrail = [],
  showTrajectory = true
}) => {
  const arrows = useMemo<ComputedArrow[]>(() => {
    if (!visible || forces.length === 0) return [];
    const refWeight = Math.max(1, massKg * 9.81);
    const list: ComputedArrow[] = [];

    for (let i = 0; i < forces.length; i++) {
      const entry = forces[i];
      const mag = entry.magnitudeN;
      if (!(mag > 0.5)) continue;

      const dir = new THREE.Vector3(entry.fx, entry.fy, entry.fz).normalize();
      const quaternion = new THREE.Quaternion().setFromUnitVectors(UP_VEC, dir);
      const length = clamp(
        0.42 + 0.92 * Math.sqrt(mag / refWeight),
        0.35,
        3.2
      );
      const meta = FORCE_STYLE_META[entry.kind];

      list.push({
        entry,
        color: meta.color,
        dashed: Boolean(meta.dashed),
        length,
        quaternion,
        offsetY: entry.anchorOffsetY ?? 0
      });
    }
    return list;
  }, [visible, forces, massKg]);

  const sampledPredicted = useMemo(
    () => (showTrajectory ? downsamplePoints(predictedPoints, 42) : []),
    [showTrajectory, predictedPoints]
  );

  const sampledTrail = useMemo(
    () => (showTrajectory ? downsamplePoints(actualTrail, 64) : []),
    [showTrajectory, actualTrail]
  );

  const predictedLanding =
    sampledPredicted.length > 1
      ? sampledPredicted[sampledPredicted.length - 1]
      : null;

  return (
    <group name="stem-force-vector-overlay">
      {/* Live 3D Force Vectors anchored at rider/board center of mass */}
      {visible && (
        <group position={[anchor.x, anchor.y, anchor.z]}>
          {/* Center-of-mass glowing dot */}
          <mesh>
            <sphereGeometry args={[0.095, 16, 16]} />
            <meshStandardMaterial
              color="#ffffff"
              emissive="#38bdf8"
              emissiveIntensity={0.9}
              roughness={0.2}
            />
          </mesh>

          {arrows.map((arrow) => (
            <ForceArrowMesh
              key={arrow.entry.id}
              arrow={arrow}
              isSelected={selectedForceId === arrow.entry.id}
              onSelect={(id) =>
                onSelectForce?.(selectedForceId === id ? null : id)
              }
            />
          ))}
        </group>
      )}

      {/* Predicted Trajectory Arc (bright glowing cyan dotted markers + landing bullseye) */}
      {showTrajectory && sampledPredicted.length > 1 && (
        <group name="predicted-trajectory-arc">
          {sampledPredicted.map((pt, idx) => (
            <mesh key={`pred-${idx}`} position={[pt.x, pt.y + 0.14, pt.z]}>
              <sphereGeometry
                args={[idx === sampledPredicted.length - 1 ? 0.14 : 0.095, 10, 10]}
              />
              <meshStandardMaterial
                color="#38bdf8"
                emissive="#0284c7"
                emissiveIntensity={1.45}
                transparent
                opacity={0.94}
                roughness={0.18}
              />
            </mesh>
          ))}

          {/* Predicted landing target bullseye ring + vertical pin */}
          {predictedLanding && (
            <group
              position={[
                predictedLanding.x,
                predictedLanding.y + 0.06,
                predictedLanding.z
              ]}
            >
              <mesh rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[0.3, 0.52, 28]} />
                <meshStandardMaterial
                  color="#38bdf8"
                  emissive="#38bdf8"
                  emissiveIntensity={1.5}
                  side={THREE.DoubleSide}
                  transparent
                  opacity={0.92}
                />
              </mesh>
              <mesh position={[0, 0.45, 0]}>
                <cylinderGeometry args={[0.035, 0.035, 0.9, 10]} />
                <meshStandardMaterial
                  color="#7dd3fc"
                  emissive="#38bdf8"
                  emissiveIntensity={1.35}
                />
              </mesh>
            </group>
          )}
        </group>
      )}

      {/* Actual Rider Path Trail (bold glowing amber/gold beads + actual landing ring) */}
      {showTrajectory && sampledTrail.length > 1 && (
        <group name="actual-path-trail">
          {sampledTrail.map((pt, idx) => (
            <mesh key={`trail-${idx}`} position={[pt.x, pt.y + 0.2, pt.z]}>
              <sphereGeometry args={[0.082, 10, 10]} />
              <meshStandardMaterial
                color="#fbbf24"
                emissive="#f59e0b"
                emissiveIntensity={1.3}
                transparent
                opacity={0.92}
                roughness={0.22}
              />
            </mesh>
          ))}

          {/* Actual landing marker ring at end of trail */}
          {sampledTrail.length > 4 && (
            <mesh
              position={[
                sampledTrail[sampledTrail.length - 1].x,
                sampledTrail[sampledTrail.length - 1].y + 0.09,
                sampledTrail[sampledTrail.length - 1].z
              ]}
              rotation={[-Math.PI / 2, 0, 0]}
            >
              <ringGeometry args={[0.2, 0.36, 24]} />
              <meshStandardMaterial
                color="#fbbf24"
                emissive="#f59e0b"
                emissiveIntensity={1.45}
                side={THREE.DoubleSide}
                transparent
                opacity={0.95}
              />
            </mesh>
          )}
        </group>
      )}
    </group>
  );
};

export default ForceVectorOverlay;
