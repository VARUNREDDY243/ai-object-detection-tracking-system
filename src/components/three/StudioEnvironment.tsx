import { useEffect } from 'react';
import { useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

/**
 * Generates a zero-dependency procedural PBR studio environment map via RoomEnvironment.
 * Guarantees crisp metallic and optical lens reflections without external HDR assets.
 */
export function StudioEnvironment() {
  const { gl, scene } = useThree();

  useEffect(() => {
    let pmremGenerator: THREE.PMREMGenerator | null = null;
    let roomEnv: RoomEnvironment | null = null;
    let renderTarget: THREE.WebGLRenderTarget | null = null;
    const prevEnv = scene.environment;

    try {
      pmremGenerator = new THREE.PMREMGenerator(gl);
      roomEnv = new RoomEnvironment();
      renderTarget = pmremGenerator.fromScene(roomEnv, 0.04);
      scene.environment = renderTarget.texture;
    } catch {
      // Fallback gracefully to direct scene lighting if PMREM is unavailable
    }

    return () => {
      scene.environment = prevEnv;
      renderTarget?.dispose();
      roomEnv?.dispose();
      pmremGenerator?.dispose();
    };
  }, [gl, scene]);

  return null;
}
