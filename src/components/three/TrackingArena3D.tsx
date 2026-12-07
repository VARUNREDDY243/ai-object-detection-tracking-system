import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Html, Line, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import type { AccentTheme, TrackedObjectRecord } from '../../types/vision';
import { detectSoftwareWebGL, getAccentColors, getCategoryColor } from '../../utils/webgl';
import { StudioEnvironment } from './StudioEnvironment';
import { SceneErrorBoundary } from './SceneErrorBoundary';

export type ArenaCameraPreset = 'perspective' | 'top' | 'side';

const _targetPos = new THREE.Vector3();
const _targetLook = new THREE.Vector3();

/**
 * Projects normalized image coordinates [0..1] + box area into 3D ground-plane space.
 * X: lateral camera axis [-5.5 .. +5.5]
 * Z: depth axis derived from vertical footpoint & relative area [-4.8 .. +4.2]
 */
function projectToArena(xNorm: number, yNorm: number, area: number): [number, number, number] {
  const safeX = Number.isFinite(xNorm) ? xNorm : 0.5;
  const safeY = Number.isFinite(yNorm) ? yNorm : 0.5;
  const safeArea = Number.isFinite(area) ? area : 0.05;
  const x = (safeX - 0.5) * 10.5;
  const clampedArea = Math.min(Math.max(safeArea, 0.005), 0.55);
  const depthFromArea = 4.2 - Math.sqrt(clampedArea) * 11.2;
  const depthFromY = (safeY - 0.5) * 5.2;
  const z = THREE.MathUtils.clamp(depthFromY * 0.6 + depthFromArea * 0.4, -4.8, 4.2);
  return [x, 0, z];
}

function CompositeTrackMarker({
  track,
  selected,
  onSelect,
  showTrajectories,
}: {
  track: TrackedObjectRecord;
  selected: boolean;
  onSelect: (track: TrackedObjectRecord) => void;
  showTrajectories: boolean;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const haloRef = useRef<THREE.Mesh>(null);
  const color = getCategoryColor(track.category);

  const currentPos = useMemo<[number, number, number]>(() => {
    const x1 = Number.isFinite(track.bbox_norm?.x1) ? track.bbox_norm.x1 : 0.45;
    const x2 = Number.isFinite(track.bbox_norm?.x2) ? track.bbox_norm.x2 : 0.55;
    const y1 = Number.isFinite(track.bbox_norm?.y1) ? track.bbox_norm.y1 : 0.45;
    const y2 = Number.isFinite(track.bbox_norm?.y2) ? track.bbox_norm.y2 : 0.55;
    const cx = (x1 + x2) / 2;
    const cy = y2; // ground contact footpoint
    const area = Math.max(0.001, x2 - x1) * Math.max(0.001, y2 - y1);
    return projectToArena(cx, cy, area);
  }, [track.bbox_norm]);

  const trajectoryPoints = useMemo<[number, number, number][]>(() => {
    if (!Array.isArray(track.trajectory) || track.trajectory.length < 2) return [];
    const pts: [number, number, number][] = [];
    for (const pt of track.trajectory) {
      const [x, , z] = projectToArena(pt.x, pt.y, pt.area);
      const prev = pts[pts.length - 1];
      if (!prev || Math.hypot(x - prev[0], z - prev[2]) > 0.005) {
        pts.push([x, 0.08, z]);
      }
    }
    return pts.length >= 2 ? pts : [];
  }, [track.trajectory]);

  useFrame((state, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    if (haloRef.current) {
      haloRef.current.rotation.z += delta * (selected ? 2.4 : 0.9);
      const pulse = selected ? 1 + Math.sin(state.clock.elapsedTime * 5) * 0.08 : 1;
      haloRef.current.scale.set(pulse, pulse, 1);
    }
  });

  const renderCategoryMesh = () => {
    switch (track.category) {
      case 'person':
        return (
          <group>
            {/* Torso pillar */}
            <mesh position={[0, 0.65, 0]} castShadow>
              <cylinderGeometry args={[0.14, 0.2, 0.95, 14]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={selected ? 0.75 : 0.35}
                metalness={0.7}
                roughness={0.28}
              />
            </mesh>
            {/* Head beacon */}
            <mesh position={[0, 1.32, 0]} castShadow>
              <sphereGeometry args={[0.16, 16, 16]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={0.85}
                roughness={0.2}
                metalness={0.4}
              />
            </mesh>
            {/* Shoulder collar accent */}
            <mesh position={[0, 1.05, 0]}>
              <torusGeometry args={[0.21, 0.025, 10, 24]} />
              <meshBasicMaterial color={color} />
            </mesh>
          </group>
        );
      case 'car':
        return (
          <group>
            {/* Lower chassis */}
            <mesh position={[0, 0.28, 0]} castShadow>
              <boxGeometry args={[0.82, 0.3, 1.48]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={selected ? 0.65 : 0.3}
                metalness={0.85}
                roughness={0.2}
              />
            </mesh>
            {/* Cabin greenhouse */}
            <mesh position={[0, 0.54, -0.08]} castShadow>
              <boxGeometry args={[0.68, 0.26, 0.76]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={0.45}
                metalness={0.5}
                roughness={0.18}
              />
            </mesh>
            {/* Headlight bar */}
            <mesh position={[0, 0.3, 0.75]}>
              <boxGeometry args={[0.68, 0.06, 0.03]} />
              <meshBasicMaterial color="#e0f2fe" />
            </mesh>
            {/* 4 Wheels */}
            {[
              [-0.41, 0.14, 0.45],
              [0.41, 0.14, 0.45],
              [-0.41, 0.14, -0.45],
              [0.41, 0.14, -0.45],
            ].map(([wx, wy, wz], idx) => (
              <mesh key={idx} position={[wx, wy, wz]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.14, 0.14, 0.1, 14]} />
                <meshStandardMaterial color="#1e293b" roughness={0.7} metalness={0.3} />
              </mesh>
            ))}
          </group>
        );
      case 'bus':
        return (
          <group>
            <mesh position={[0, 0.58, 0]} castShadow>
              <boxGeometry args={[0.92, 0.9, 2.25]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={selected ? 0.65 : 0.32}
                metalness={0.8}
                roughness={0.24}
              />
            </mesh>
            <mesh position={[0, 0.76, 0]}>
              <boxGeometry args={[0.95, 0.26, 1.92]} />
              <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.55} />
            </mesh>
            <mesh position={[0, 1.06, 0]}>
              <boxGeometry args={[0.62, 0.08, 1.4]} />
              <meshStandardMaterial color="#334155" metalness={0.9} roughness={0.2} />
            </mesh>
          </group>
        );
      case 'truck':
        return (
          <group>
            {/* Cargo trailer */}
            <mesh position={[0, 0.62, -0.35]} castShadow>
              <boxGeometry args={[0.94, 0.96, 1.5]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={selected ? 0.6 : 0.28}
                metalness={0.82}
                roughness={0.28}
              />
            </mesh>
            {/* Tractor cab */}
            <mesh position={[0, 0.48, 0.72]} castShadow>
              <boxGeometry args={[0.84, 0.68, 0.58]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={0.48}
                metalness={0.7}
                roughness={0.2}
              />
            </mesh>
            {/* Windscreen bar */}
            <mesh position={[0, 0.62, 1.02]}>
              <boxGeometry args={[0.7, 0.16, 0.03]} />
              <meshBasicMaterial color="#e0f2fe" />
            </mesh>
          </group>
        );
      case 'bike':
        return (
          <group>
            {/* Front & rear wheel */}
            <mesh position={[0, 0.24, 0.36]} rotation={[0, Math.PI / 2, 0]}>
              <torusGeometry args={[0.22, 0.04, 10, 20]} />
              <meshStandardMaterial color="#1e293b" metalness={0.85} roughness={0.25} />
            </mesh>
            <mesh position={[0, 0.24, -0.36]} rotation={[0, Math.PI / 2, 0]}>
              <torusGeometry args={[0.22, 0.04, 10, 20]} />
              <meshStandardMaterial color="#1e293b" metalness={0.85} roughness={0.25} />
            </mesh>
            {/* Frame core */}
            <mesh position={[0, 0.46, 0]}>
              <boxGeometry args={[0.16, 0.3, 0.78]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={0.65}
                metalness={0.75}
                roughness={0.2}
              />
            </mesh>
          </group>
        );
      case 'animal':
        return (
          <group>
            <mesh position={[0, 0.44, 0]} castShadow>
              <octahedronGeometry args={[0.36, 0]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={0.65}
                metalness={0.6}
                roughness={0.25}
              />
            </mesh>
            <mesh position={[0, 0.44, 0]}>
              <octahedronGeometry args={[0.45, 0]} />
              <meshBasicMaterial color={color} wireframe transparent opacity={0.6} />
            </mesh>
          </group>
        );
      default:
        return (
          <group>
            <mesh position={[0, 0.45, 0]} castShadow>
              <boxGeometry args={[0.56, 0.7, 0.56]} />
              <meshStandardMaterial
                color="#0f172a"
                emissive={color}
                emissiveIntensity={0.4}
                metalness={0.75}
                roughness={0.28}
              />
            </mesh>
            <mesh position={[0, 0.45, 0]}>
              <boxGeometry args={[0.66, 0.8, 0.66]} />
              <meshBasicMaterial color={color} wireframe transparent opacity={0.5} />
            </mesh>
          </group>
        );
    }
  };

  return (
    <group>
      {/* Glowing 3D movement trajectory line */}
      {showTrajectories && trajectoryPoints.length >= 2 && (
        <Line
          points={trajectoryPoints}
          color={color}
          lineWidth={selected ? 3.2 : 1.8}
          transparent
          opacity={selected ? 0.95 : 0.65}
        />
      )}

      {/* Grounded 3D tracked object marker */}
      <group
        ref={groupRef}
        position={currentPos}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(track);
        }}
      >
        {/* Base selection ring */}
        <mesh ref={haloRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.03, 0]}>
          <ringGeometry args={[0.42, selected ? 0.58 : 0.5, 32]} />
          <meshBasicMaterial
            color={color}
            transparent
            opacity={selected ? 0.95 : 0.6}
            side={THREE.DoubleSide}
          />
        </mesh>

        {renderCategoryMesh()}

        {/* Semantic floating ID tag */}
        <Html position={[0, 1.75, 0]} center distanceFactor={11} zIndexRange={[10, 0]}>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onSelect(track);
            }}
            className={`cursor-pointer whitespace-nowrap rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium transition-transform ${
              selected
                ? 'scale-105 border-cyan-300 bg-[#041126]/95 text-white shadow-lg'
                : 'border-slate-700/90 bg-[#050d1e]/90 text-slate-200 hover:border-cyan-400/70'
            }`}
          >
            <span style={{ color }}>#{track.track_id}</span>
            <span className="mx-1 text-slate-500">·</span>
            <span className="capitalize">{track.class_name}</span>
            <span className="mx-1 text-slate-500">·</span>
            <span>{Math.round(track.confidence * 100)}%</span>
          </button>
        </Html>
      </group>
    </group>
  );
}

/**
 * Camera preset smooth interpolator that respects manual OrbitControls interaction
 */
function CameraRigController({
  preset,
  controlsRef,
}: {
  preset: ArenaCameraPreset;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}) {
  const { camera } = useThree();
  const activeTransition = useRef(false);

  useEffect(() => {
    activeTransition.current = true;
  }, [preset]);

  useEffect(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    const stopTransition = () => {
      activeTransition.current = false;
    };
    ctrl.addEventListener('start', stopTransition);
    return () => {
      ctrl.removeEventListener('start', stopTransition);
    };
  }, [controlsRef]);

  useFrame((_, rawDelta) => {
    if (!activeTransition.current) return;
    const delta = Math.min(rawDelta, 0.05);
    if (preset === 'top') {
      _targetPos.set(0, 13.5, 0.6);
      _targetLook.set(0, 0, -0.3);
    } else if (preset === 'side') {
      _targetPos.set(10.5, 3.6, 5.2);
      _targetLook.set(0, 0.5, -0.5);
    } else {
      _targetPos.set(0, 6.2, 9.8);
      _targetLook.set(0, 0.4, -0.6);
    }

    const alpha = 1 - Math.exp(-5.5 * delta);
    camera.position.lerp(_targetPos, alpha);
    if (controlsRef.current) {
      controlsRef.current.target.lerp(_targetLook, alpha);
      controlsRef.current.update();
    }
    if (camera.position.distanceTo(_targetPos) < 0.05) {
      activeTransition.current = false;
    }
  });

  return null;
}

/**
 * Camera Origin Sensor Tower at the rear of the calibrated tracking grid
 */
function OriginSensorBeacon({ primaryColor }: { primaryColor: string }) {
  return (
    <group position={[0, 0, 5.6]}>
      <mesh position={[0, 0.75, 0]} castShadow>
        <cylinderGeometry args={[0.1, 0.22, 1.5, 16]} />
        <meshStandardMaterial color="#1e293b" metalness={0.85} roughness={0.28} />
      </mesh>
      <mesh position={[0, 1.58, 0]}>
        <boxGeometry args={[0.56, 0.34, 0.52]} />
        <meshStandardMaterial color="#0f172a" metalness={0.85} roughness={0.25} />
      </mesh>
      <mesh position={[0, 1.58, -0.28]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.14, 0.16, 0.14, 20]} />
        <meshStandardMaterial
          color={primaryColor}
          emissive={primaryColor}
          emissiveIntensity={1.1}
          metalness={0.7}
          roughness={0.15}
        />
      </mesh>
      {/* FOV calibration guide rays on floor */}
      <Line
        points={[
          [0, 0.05, 0],
          [-5.8, 0.05, -10.8],
        ]}
        color={primaryColor}
        lineWidth={1.2}
        transparent
        opacity={0.35}
      />
      <Line
        points={[
          [0, 0.05, 0],
          [5.8, 0.05, -10.8],
        ]}
        color={primaryColor}
        lineWidth={1.2}
        transparent
        opacity={0.35}
      />
    </group>
  );
}

interface TrackingArena3DProps {
  tracks: TrackedObjectRecord[];
  selectedTrackId: number | null;
  onSelectTrack: (track: TrackedObjectRecord) => void;
  showTrajectories: boolean;
  cameraPreset: ArenaCameraPreset;
  accentTheme: AccentTheme;
}

export function TrackingArena3D({
  tracks,
  selectedTrackId,
  onSelectTrack,
  showTrajectories,
  cameraPreset,
  accentTheme,
}: TrackingArena3DProps) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const contextCleanupRef = useRef<(() => void) | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const isSoftwareGl = useMemo(() => detectSoftwareWebGL(), []);
  const colors = getAccentColors(accentTheme);

  useEffect(() => {
    return () => {
      contextCleanupRef.current?.();
      contextCleanupRef.current = null;
    };
  }, []);

  if (contextLost) {
    return (
      <div className="flex h-full w-full items-center justify-center rounded-xl border border-cyan-500/20 bg-[#030712] p-6 text-center text-xs text-slate-400">
        WebGL tracking viewport paused. Switch tabs or reload to restore 3D rendering.
      </div>
    );
  }

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-cyan-500/20 bg-[#030712]">
      <SceneErrorBoundary fallbackTitle="3D Spatial Tracking Arena">
        <Canvas
        shadows={!isSoftwareGl}
        dpr={isSoftwareGl ? 1 : [1, 1.75]}
        camera={{ position: [0, 6.2, 9.8], fov: 45, near: 0.1, far: 80 }}
        gl={{ antialias: !isSoftwareGl, powerPreference: 'high-performance' }}
        onCreated={({ gl }) => {
          contextCleanupRef.current?.();
          const el = gl.domElement;
          const onLost = (e: Event) => {
            e.preventDefault();
            setContextLost(true);
          };
          const onRestored = () => {
            setContextLost(false);
          };
          el.addEventListener('webglcontextlost', onLost);
          el.addEventListener('webglcontextrestored', onRestored);
          contextCleanupRef.current = () => {
            el.removeEventListener('webglcontextlost', onLost);
            el.removeEventListener('webglcontextrestored', onRestored);
          };
        }}
      >
        <color attach="background" args={['#030712']} />
        <fogExp2 attach="fog" args={['#030712', 0.036]} />

        <StudioEnvironment />

        <hemisphereLight args={['#38bdf8', '#090d1f', 0.65]} />
        <directionalLight
          position={[6, 10, 6]}
          intensity={1.5}
          color="#f8fafc"
          castShadow={!isSoftwareGl}
          shadow-mapSize={[1024, 1024]}
          shadow-bias={-0.0005}
        />
        <pointLight position={[-6, 4, -4]} intensity={1.8} color={colors.primary} />
        <pointLight position={[6, 3, -5]} intensity={1.5} color={colors.tertiary} />

        {/* Ground plane + calibrated spatial radar grid */}
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
          <planeGeometry args={[42, 42]} />
          <meshStandardMaterial color="#040a18" roughness={0.9} metalness={0.15} />
        </mesh>
        <gridHelper args={[16, 16, colors.secondary, '#0e1f3d']} position={[0, 0.005, 0]} />

        {/* Range calibration rings */}
        {[3.2, 6.2].map((r) => (
          <mesh key={r} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.015, 0]}>
            <ringGeometry args={[r - 0.025, r, 64]} />
            <meshBasicMaterial
              color={colors.primary}
              transparent
              opacity={0.22}
              side={THREE.DoubleSide}
            />
          </mesh>
        ))}

        <OriginSensorBeacon primaryColor={colors.primary} />

        {/* Render ONLY real tracked objects from the backend tracker */}
        {tracks.map((track) => (
          <CompositeTrackMarker
            key={track.track_id}
            track={track}
            selected={selectedTrackId === track.track_id}
            onSelect={onSelectTrack}
            showTrajectories={showTrajectories}
          />
        ))}

        <CameraRigController preset={cameraPreset} controlsRef={controlsRef} />
        <OrbitControls
          ref={controlsRef}
          enableDamping={!isSoftwareGl}
          dampingFactor={0.06}
          maxPolarAngle={Math.PI / 2 - 0.06}
          minDistance={3.5}
          maxDistance={22}
        />
      </Canvas>
      </SceneErrorBoundary>
    </div>
  );
}
