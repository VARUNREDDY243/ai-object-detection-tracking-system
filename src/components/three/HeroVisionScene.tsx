import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { AccentTheme } from '../../types/vision';
import { detectSoftwareWebGL, getAccentColors } from '../../utils/webgl';
import { StudioEnvironment } from './StudioEnvironment';
import { SceneErrorBoundary } from './SceneErrorBoundary';

const _dummy = new THREE.Object3D();
const _vecA = new THREE.Vector3();

function ScanningSphereAssembly({
  primaryColor,
  secondaryColor,
  tertiaryColor,
  hovered,
  onHoverChange,
}: {
  primaryColor: string;
  secondaryColor: string;
  tertiaryColor: string;
  hovered: boolean;
  onHoverChange: (val: boolean) => void;
}) {
  const rootRef = useRef<THREE.Group>(null);
  const innerCoreRef = useRef<THREE.Mesh>(null);
  const wireShellRef = useRef<THREE.Mesh>(null);
  const outerRingRef = useRef<THREE.Group>(null);
  const midRingRef = useRef<THREE.Mesh>(null);
  const scanRingRef = useRef<THREE.Mesh>(null);
  const tickMeshRef = useRef<THREE.InstancedMesh>(null);

  const tickCount = 36;

  useEffect(() => {
    const mesh = tickMeshRef.current;
    if (!mesh) return;
    const radius = 2.08;
    for (let i = 0; i < tickCount; i++) {
      const angle = (i / tickCount) * Math.PI * 2;
      _dummy.position.set(Math.cos(angle) * radius, 0, Math.sin(angle) * radius);
      _dummy.rotation.set(0, -angle, 0);
      const isMajor = i % 3 === 0;
      _dummy.scale.set(isMajor ? 1.5 : 0.85, isMajor ? 1.4 : 0.7, 1);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.geometry) mesh.computeBoundingSphere();
  }, []);

  useFrame((state, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    const t = state.clock.getElapsedTime();
    const speedMult = hovered ? 1.9 : 1.0;

    if (rootRef.current) {
      rootRef.current.position.y = 0.25 + Math.sin(t * 1.1) * 0.09;
    }
    if (innerCoreRef.current) {
      innerCoreRef.current.rotation.y += delta * 0.28 * speedMult;
      innerCoreRef.current.rotation.x += delta * 0.12 * speedMult;
    }
    if (wireShellRef.current) {
      wireShellRef.current.rotation.y -= delta * 0.2 * speedMult;
      wireShellRef.current.rotation.z += delta * 0.09 * speedMult;
    }
    if (outerRingRef.current) {
      outerRingRef.current.rotation.y += delta * 0.35 * speedMult;
      outerRingRef.current.rotation.x = Math.sin(t * 0.45) * 0.28 + 0.32;
    }
    if (midRingRef.current) {
      midRingRef.current.rotation.z -= delta * 0.45 * speedMult;
      midRingRef.current.rotation.y += delta * 0.22 * speedMult;
    }
    if (scanRingRef.current) {
      const sweepY = Math.sin(t * 1.55) * 1.38;
      scanRingRef.current.position.y = sweepY;
      const radiusFactor = Math.max(0.22, Math.sqrt(Math.max(0, 1 - (sweepY / 1.45) ** 2)));
      scanRingRef.current.scale.set(radiusFactor, radiusFactor, 1);
    }
  });

  return (
    <group
      ref={rootRef}
      position={[0, 0.25, 0]}
      onPointerOver={() => onHoverChange(true)}
      onPointerOut={() => onHoverChange(false)}
    >
      {/* 1. Primary faceted titanium neural core */}
      <mesh ref={innerCoreRef} castShadow receiveShadow>
        <icosahedronGeometry args={[1.15, 2]} />
        <meshStandardMaterial
          color="#0b172c"
          metalness={0.88}
          roughness={0.22}
          emissive={primaryColor}
          emissiveIntensity={hovered ? 0.36 : 0.2}
        />
      </mesh>

      {/* 2. Geodesic holographic wireframe shell */}
      <mesh ref={wireShellRef}>
        <icosahedronGeometry args={[1.44, 2]} />
        <meshStandardMaterial
          color={primaryColor}
          emissive={primaryColor}
          emissiveIntensity={hovered ? 1.4 : 0.95}
          wireframe
          transparent
          opacity={0.48}
        />
      </mesh>

      {/* 3. Inner luminous energy nucleus */}
      <mesh>
        <octahedronGeometry args={[0.62, 0]} />
        <meshStandardMaterial
          color="#ffffff"
          emissive={secondaryColor}
          emissiveIntensity={1.6}
          roughness={0.1}
          metalness={0.2}
          transparent
          opacity={0.65}
        />
      </mesh>

      {/* 4. Sweeping laser horizon scan ring */}
      <mesh ref={scanRingRef} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[1.52, 0.024, 12, 72]} />
        <meshBasicMaterial color={primaryColor} transparent opacity={0.92} />
      </mesh>

      {/* 5. Articulated primary gimbal assembly with precision tick notches */}
      <group ref={outerRingRef}>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[2.08, 0.032, 16, 96]} />
          <meshStandardMaterial
            color="#1e293b"
            metalness={0.92}
            roughness={0.18}
            emissive={secondaryColor}
            emissiveIntensity={0.35}
          />
        </mesh>
        <instancedMesh ref={tickMeshRef} args={[undefined, undefined, tickCount]} frustumCulled={false}>
          <boxGeometry args={[0.14, 0.025, 0.03]} />
          <meshBasicMaterial color={primaryColor} />
        </instancedMesh>
      </group>

      {/* 6. Counter-rotating tilted telemetry ring */}
      <mesh ref={midRingRef} rotation={[0.9, 0.4, 0]}>
        <torusGeometry args={[1.82, 0.018, 12, 84]} />
        <meshStandardMaterial
          color={tertiaryColor}
          emissive={tertiaryColor}
          emissiveIntensity={0.9}
          metalness={0.75}
          roughness={0.25}
        />
      </mesh>

      {/* 7. Outer fine orbital perimeter ring */}
      <mesh rotation={[-0.65, 0.25, 0]}>
        <torusGeometry args={[2.35, 0.012, 10, 96]} />
        <meshBasicMaterial color={secondaryColor} transparent opacity={0.45} />
      </mesh>
    </group>
  );
}

/**
 * 8-part procedural 3D Optical AI Surveillance Camera Assembly
 * smoothly orbiting and tracking the central scanning core.
 */
function SurveillanceCameraRig({
  primaryColor,
  secondaryColor,
}: {
  primaryColor: string;
  secondaryColor: string;
}) {
  const rigRef = useRef<THREE.Group>(null);
  const headRef = useRef<THREE.Group>(null);
  const irLedsRef = useRef<THREE.InstancedMesh>(null);

  const ledCount = 12;

  useEffect(() => {
    const mesh = irLedsRef.current;
    if (!mesh) return;
    for (let i = 0; i < ledCount; i++) {
      const a = (i / ledCount) * Math.PI * 2;
      _dummy.position.set(Math.cos(a) * 0.22, Math.sin(a) * 0.22, 0.43);
      _dummy.rotation.set(0, 0, 0);
      _dummy.scale.set(1, 1, 1);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.geometry) mesh.computeBoundingSphere();
  }, []);

  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if (rigRef.current) {
      const orbitAngle = -0.58 + Math.sin(t * 0.35) * 0.42;
      rigRef.current.position.set(
        Math.cos(orbitAngle) * 3.75,
        1.15 + Math.sin(t * 0.8) * 0.16,
        Math.sin(orbitAngle) * 2.4 + 1.3,
      );
    }
    if (headRef.current) {
      _vecA.set(0, 0.25, 0);
      headRef.current.lookAt(_vecA);
    }
  });

  return (
    <group ref={rigRef} position={[3.1, 1.15, 2.2]}>
      {/* Articulated yoke base */}
      <mesh position={[0, -0.45, 0]} castShadow>
        <cylinderGeometry args={[0.16, 0.24, 0.22, 20]} />
        <meshStandardMaterial color="#111827" metalness={0.85} roughness={0.3} />
      </mesh>
      <mesh position={[0, -0.22, 0]}>
        <cylinderGeometry args={[0.055, 0.055, 0.32, 14]} />
        <meshStandardMaterial color="#334155" metalness={0.9} roughness={0.2} />
      </mesh>

      {/* Pan-tilt camera head looking continuously at the core */}
      <group ref={headRef}>
        {/* Main anodized optical housing */}
        <mesh castShadow>
          <boxGeometry args={[0.62, 0.44, 0.72]} />
          <meshStandardMaterial color="#0f172a" metalness={0.78} roughness={0.34} />
        </mesh>

        {/* Top machined cooling rail */}
        <mesh position={[0, 0.24, -0.02]}>
          <boxGeometry args={[0.48, 0.06, 0.58]} />
          <meshStandardMaterial color="#1e293b" metalness={0.92} roughness={0.2} />
        </mesh>

        {/* Glowing cyan telemetry strip along side */}
        <mesh position={[0.32, 0.02, 0]}>
          <boxGeometry args={[0.02, 0.07, 0.54]} />
          <meshBasicMaterial color={primaryColor} />
        </mesh>
        <mesh position={[-0.32, 0.02, 0]}>
          <boxGeometry args={[0.02, 0.07, 0.54]} />
          <meshBasicMaterial color={primaryColor} />
        </mesh>

        {/* Precision lens barrel */}
        <mesh position={[0, 0, 0.42]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.26, 0.28, 0.24, 28]} />
          <meshStandardMaterial color="#1e293b" metalness={0.95} roughness={0.14} />
        </mesh>

        {/* Optical glass lens element */}
        <mesh position={[0, 0, 0.52]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.17, 0.17, 0.06, 24]} />
          <meshPhysicalMaterial
            color="#082f49"
            metalness={0.15}
            roughness={0.05}
            clearcoat={1}
            clearcoatRoughness={0.04}
            emissive={secondaryColor}
            emissiveIntensity={0.55}
          />
        </mesh>

        {/* IR sensor LED array */}
        <instancedMesh ref={irLedsRef} args={[undefined, undefined, ledCount]} frustumCulled={false}>
          <sphereGeometry args={[0.018, 8, 8]} />
          <meshBasicMaterial color={primaryColor} />
        </instancedMesh>

        {/* Translucent volumetric detection FOV cone */}
        <mesh position={[0, 0, 1.95]} rotation={[-Math.PI / 2, 0, 0]}>
          <coneGeometry args={[1.05, 2.75, 4, 1, true]} />
          <meshBasicMaterial
            color={primaryColor}
            transparent
            opacity={0.075}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      </group>
    </group>
  );
}

/**
 * 3D AI Neural Network Constellation with InstancedMesh nodes & synapse edges
 */
function NeuralConstellation({
  primaryColor,
  tertiaryColor,
}: {
  primaryColor: string;
  tertiaryColor: string;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const nodesRef = useRef<THREE.InstancedMesh>(null);

  const { nodePositions, segmentPositions } = useMemo(() => {
    const positions: THREE.Vector3[] = [];
    // Create a clean deterministic 3-ring layered neural graph around the perimeter
    const layers = [
      { count: 14, radius: 4.1, ySpread: 1.5, zOffset: -1.8 },
      { count: 18, radius: 5.0, ySpread: 2.2, zOffset: -2.4 },
      { count: 12, radius: 3.4, ySpread: 1.2, zOffset: -3.2 },
    ];
    layers.forEach((layer, li) => {
      for (let i = 0; i < layer.count; i++) {
        const angle = (i / layer.count) * Math.PI * 2 + li * 0.45;
        const y = Math.sin(i * 1.9 + li * 1.1) * layer.ySpread + 0.6;
        positions.push(
          new THREE.Vector3(
            Math.cos(angle) * layer.radius,
            y,
            Math.sin(angle) * (layer.radius * 0.62) + layer.zOffset,
          ),
        );
      }
    });

    const segments: number[] = [];
    for (let i = 0; i < positions.length; i++) {
      for (let j = i + 1; j < positions.length; j++) {
        const dist = positions[i].distanceTo(positions[j]);
        if (dist < 2.25) {
          segments.push(
            positions[i].x,
            positions[i].y,
            positions[i].z,
            positions[j].x,
            positions[j].y,
            positions[j].z,
          );
        }
      }
    }

    return {
      nodePositions: positions,
      segmentPositions: new Float32Array(segments),
    };
  }, []);

  useEffect(() => {
    const mesh = nodesRef.current;
    if (!mesh) return;
    nodePositions.forEach((pos, idx) => {
      _dummy.position.copy(pos);
      const scale = idx % 4 === 0 ? 1.45 : 0.9;
      _dummy.scale.set(scale, scale, scale);
      _dummy.rotation.set(0, 0, 0);
      _dummy.updateMatrix();
      mesh.setMatrixAt(idx, _dummy.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.geometry) mesh.computeBoundingSphere();
  }, [nodePositions]);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.06;
    }
  });

  return (
    <group ref={groupRef}>
      <instancedMesh ref={nodesRef} args={[undefined, undefined, nodePositions.length]} frustumCulled={false}>
        <sphereGeometry args={[0.065, 10, 10]} />
        <meshBasicMaterial color={primaryColor} />
      </instancedMesh>
      <lineSegments>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[segmentPositions, 3]} />
        </bufferGeometry>
        <lineBasicMaterial color={tertiaryColor} transparent opacity={0.28} />
      </lineSegments>
    </group>
  );
}

/**
 * Rotating Digital Radar Grid & Ground Plane with subtle contact grounding
 */
function DigitalLabFloor({
  primaryColor,
  secondaryColor,
}: {
  primaryColor: string;
  secondaryColor: string;
}) {
  const radarRef = useRef<THREE.Group>(null);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    if (radarRef.current) {
      radarRef.current.rotation.y += delta * 0.12;
    }
  });

  return (
    <group position={[0, -2.05, 0]}>
      {/* Ground surface */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <circleGeometry args={[18, 64]} />
        <meshStandardMaterial color="#040a18" roughness={0.85} metalness={0.2} />
      </mesh>

      {/* Main grid */}
      <gridHelper args={[26, 26, secondaryColor, '#0f203f']} position={[0, 0.02, 0]} />

      {/* Rotating concentric radar calibration rings */}
      <group ref={radarRef} position={[0, 0.04, 0]}>
        {[2.4, 3.8, 5.4].map((r, i) => (
          <mesh key={r} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[r - 0.025, r, 64]} />
            <meshBasicMaterial
              color={i === 0 ? primaryColor : secondaryColor}
              transparent
              opacity={i === 0 ? 0.5 : 0.24}
              side={THREE.DoubleSide}
            />
          </mesh>
        ))}
        {/* Crosshair radial lines */}
        <mesh rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[11, 0.025]} />
          <meshBasicMaterial color={primaryColor} transparent opacity={0.35} />
        </mesh>
        <mesh rotation={[-Math.PI / 2, 0, Math.PI / 2]}>
          <planeGeometry args={[11, 0.025]} />
          <meshBasicMaterial color={primaryColor} transparent opacity={0.35} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Floating ambient spatial particle field
 */
function SpatialParticles({ color }: { color: string }) {
  const pointsRef = useRef<THREE.Points>(null);

  const particlePositions = useMemo(() => {
    const count = 260;
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      // Deterministic golden-angle spiral distribution
      const radius = 2.8 + ((i * 37) % 100) * 0.095;
      const angle = i * 2.399963;
      const y = (((i * 53) % 100) / 100 - 0.35) * 6.4;
      arr[i * 3] = Math.cos(angle) * radius;
      arr[i * 3 + 1] = y;
      arr[i * 3 + 2] = Math.sin(angle) * radius;
    }
    return arr;
  }, []);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    if (pointsRef.current) {
      pointsRef.current.rotation.y -= delta * 0.035;
    }
  });

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[particlePositions, 3]} />
      </bufferGeometry>
      <pointsMaterial
        color={color}
        size={0.05}
        transparent
        opacity={0.62}
        sizeAttenuation
        depthWrite={false}
      />
    </points>
  );
}

interface HeroVisionSceneProps {
  accentTheme: AccentTheme;
}

export function HeroVisionScene({ accentTheme }: HeroVisionSceneProps) {
  const [hovered, setHovered] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const contextCleanupRef = useRef<(() => void) | null>(null);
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
      <div className="flex h-full w-full items-center justify-center bg-[#030712] text-sm text-slate-400">
        WebGL context paused. Refresh or resume hardware acceleration to restore the 3D scanner.
      </div>
    );
  }

  return (
    <div className="relative h-full w-full select-none">
      <SceneErrorBoundary fallbackTitle="3D Vision Scanner">
        <Canvas
        shadows={!isSoftwareGl}
        dpr={isSoftwareGl ? 1 : [1, 1.75]}
        camera={{ position: [0.35, 1.35, 7.2], fov: 44, near: 0.1, far: 80 }}
        gl={{
          antialias: !isSoftwareGl,
          powerPreference: 'high-performance',
          alpha: false,
        }}
        onCreated={({ gl }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = 1.15;
          gl.outputColorSpace = THREE.SRGBColorSpace;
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
        <fogExp2 attach="fog" args={['#030712', 0.058]} />

        <StudioEnvironment />

        {/* Balanced 3-point futuristic laboratory lighting */}
        <hemisphereLight args={['#38bdf8', '#090d1f', 0.55]} />
        <directionalLight
          position={[5, 8, 6]}
          intensity={1.55}
          color="#f8fafc"
          castShadow={!isSoftwareGl}
          shadow-mapSize={[1024, 1024]}
          shadow-bias={-0.0005}
        />
        <pointLight position={[-4.5, 2.5, 3]} intensity={2.4} color={colors.primary} distance={15} />
        <pointLight position={[4.5, -0.8, -3]} intensity={2.1} color={colors.tertiary} distance={15} />

        <ScanningSphereAssembly
          primaryColor={colors.primary}
          secondaryColor={colors.secondary}
          tertiaryColor={colors.tertiary}
          hovered={hovered}
          onHoverChange={setHovered}
        />
        <SurveillanceCameraRig
          primaryColor={colors.primary}
          secondaryColor={colors.secondary}
        />
        <NeuralConstellation
          primaryColor={colors.glow}
          tertiaryColor={colors.tertiary}
        />
        <DigitalLabFloor
          primaryColor={colors.primary}
          secondaryColor={colors.secondary}
        />
        <SpatialParticles color={colors.glow} />

        <OrbitControls
          enablePan={false}
          enableZoom={true}
          minDistance={4.8}
          maxDistance={12}
          maxPolarAngle={Math.PI / 2 - 0.06}
          minPolarAngle={0.45}
          enableDamping={!isSoftwareGl}
          dampingFactor={0.05}
          autoRotate={!isSoftwareGl}
          autoRotateSpeed={0.35}
        />
      </Canvas>
      </SceneErrorBoundary>
    </div>
  );
}
