import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { AccentTheme } from '../../types/vision';
import { detectSoftwareWebGL, getAccentColors } from '../../utils/webgl';
import { StudioEnvironment } from './StudioEnvironment';
import { SceneErrorBoundary } from './SceneErrorBoundary';

function TensorCore({
  progress,
  primaryColor,
  secondaryColor,
  tertiaryColor,
}: {
  progress: number;
  primaryColor: string;
  secondaryColor: string;
  tertiaryColor: string;
}) {
  const coreRef = useRef<THREE.Mesh>(null);
  const ringARef = useRef<THREE.Mesh>(null);
  const ringBRef = useRef<THREE.Mesh>(null);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    const speed = 1 + (progress / 100) * 1.4;
    if (coreRef.current) {
      coreRef.current.rotation.y += delta * 1.1 * speed;
      coreRef.current.rotation.x += delta * 0.55 * speed;
    }
    if (ringARef.current) {
      ringARef.current.rotation.z += delta * 1.4 * speed;
      ringARef.current.rotation.x += delta * 0.4;
    }
    if (ringBRef.current) {
      ringBRef.current.rotation.y -= delta * 1.25 * speed;
      ringBRef.current.rotation.z -= delta * 0.35;
    }
  });

  return (
    <group>
      <mesh ref={coreRef}>
        <octahedronGeometry args={[0.92, 1]} />
        <meshStandardMaterial
          color="#0b172c"
          metalness={0.85}
          roughness={0.18}
          emissive={primaryColor}
          emissiveIntensity={0.65}
          wireframe
        />
      </mesh>
      <mesh>
        <icosahedronGeometry args={[0.48, 0]} />
        <meshStandardMaterial
          color="#ffffff"
          emissive={secondaryColor}
          emissiveIntensity={1.25}
          roughness={0.15}
          metalness={0.5}
        />
      </mesh>
      <mesh ref={ringARef}>
        <torusGeometry args={[1.38, 0.03, 12, 64]} />
        <meshStandardMaterial
          color={primaryColor}
          emissive={primaryColor}
          emissiveIntensity={1.1}
          metalness={0.8}
          roughness={0.2}
        />
      </mesh>
      <mesh ref={ringBRef} rotation={[Math.PI / 3, 0.5, 0]}>
        <torusGeometry args={[1.66, 0.022, 12, 64]} />
        <meshStandardMaterial
          color={tertiaryColor}
          emissive={tertiaryColor}
          emissiveIntensity={0.9}
          metalness={0.8}
          roughness={0.2}
        />
      </mesh>
    </group>
  );
}

export function ProcessingCore3D({
  progress,
  accentTheme,
}: {
  progress: number;
  accentTheme: AccentTheme;
}) {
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
      <div className="flex h-56 w-full items-center justify-center rounded-xl border border-cyan-500/20 bg-[#030712] p-4 text-center text-xs text-slate-400">
        Processing frames ({Math.round(progress)}%)...
      </div>
    );
  }

  return (
    <div className="h-56 w-full overflow-hidden rounded-xl border border-cyan-500/20 bg-[#030712]">
      <SceneErrorBoundary fallbackTitle="3D Tensor Core">
        <Canvas
          dpr={isSoftwareGl ? 1 : [1, 1.5]}
          camera={{ position: [0, 0.2, 4.4], fov: 42 }}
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
          <StudioEnvironment />
          <hemisphereLight args={['#38bdf8', '#090d1f', 0.6]} />
          <pointLight position={[3, 3, 4]} intensity={2.2} color={colors.primary} />
          <pointLight position={[-3, -2, 3]} intensity={1.8} color={colors.tertiary} />
          <TensorCore
            progress={progress}
            primaryColor={colors.primary}
            secondaryColor={colors.secondary}
            tertiaryColor={colors.tertiary}
          />
        </Canvas>
      </SceneErrorBoundary>
    </div>
  );
}
