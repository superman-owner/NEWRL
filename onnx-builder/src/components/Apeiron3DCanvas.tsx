import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

interface Apeiron3DCanvasProps {
  mode: 'network' | 'regime' | 'statarb' | 'risk';
  zScore?: number;
  regime?: number; // 0=Bull, 1=Bear, 2=Chop
  activeSymbol?: string;
}

export const Apeiron3DCanvas: React.FC<Apeiron3DCanvasProps> = ({
  mode,
  zScore = 0.5,
  regime = 2,
  activeSymbol = 'XAUUSD'
}) => {
  const mountRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!mountRef.current) return;

    const container = mountRef.current;
    const width = container.clientWidth;
    const height = container.clientHeight;

    // 1. Scene & Camera Setup
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x020612, 0.025);

    const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 1000);
    camera.position.set(0, 8, 22);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    // 2. Cyberpunk Grid & Lighting
    const grid = new THREE.GridHelper(40, 40, 0x00f0ff, 0x0f2942);
    grid.position.y = -4;
    scene.add(grid);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambientLight);

    const pointLight = new THREE.PointLight(0x00f0ff, 2, 60);
    pointLight.position.set(10, 15, 10);
    scene.add(pointLight);

    const group = new THREE.Group();
    scene.add(group);

    // 3. Render Objects based on Mode
    const symbols = [activeSymbol, 'AUDUSD', 'USDCAD', 'EURUSD', 'USDJPY', 'GBPUSD', 'USDCHF'];
    const nodes: THREE.Mesh[] = [];

    if (mode === 'network') {
      // MODE 1: 3D ASSET NETWORK (MST GRAPH)
      const radius = 9;
      symbols.forEach((sym, i) => {
        const theta = (i / symbols.length) * Math.PI * 2;
        const x = Math.cos(theta) * radius;
        const z = Math.sin(theta) * radius;
        const y = Math.sin(i * 1.5) * 2;

        const isHub = sym === activeSymbol || sym === 'EURUSD';
        const geo = new THREE.SphereGeometry(isHub ? 1.2 : 0.8, 24, 24);
        const mat = new THREE.MeshStandardMaterial({
          color: isHub ? 0xf59e0b : 0x00f0ff,
          emissive: isHub ? 0xd97706 : 0x0284c7,
          emissiveIntensity: 0.8,
          roughness: 0.2,
          metalness: 0.8
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(x, y, z);
        group.add(mesh);
        nodes.push(mesh);
      });

      // Connecting Edges
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          if (i === 0 || j === (i + 1) % nodes.length) {
            const p1 = nodes[i].position;
            const p2 = nodes[j].position;
            const points = [p1, p2];
            const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
            const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45 });
            const line = new THREE.Line(lineGeo, lineMat);
            group.add(line);
          }
        }
      }
    } else if (mode === 'regime') {
      // MODE 2: 3D HMM REGIME ATTRACTORS
      const states = [
        { name: 'Bull', color: 0x10b981, pos: [-6, 3, 0] },
        { name: 'Bear', color: 0xf43f5e, pos: [6, -2, -3] },
        { name: 'Chop', color: 0xa855f7, pos: [0, 1, 5] }
      ];

      states.forEach((st, idx) => {
        const geo = new THREE.IcosahedronGeometry(regime === idx ? 2.2 : 1.4, 2);
        const mat = new THREE.MeshStandardMaterial({
          color: st.color,
          emissive: st.color,
          emissiveIntensity: regime === idx ? 0.9 : 0.3,
          wireframe: regime !== idx
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(st.pos[0], st.pos[1], st.pos[2]);
        group.add(mesh);
      });

      // Swarm particles around active state
      const count = 300;
      const partGeo = new THREE.BufferGeometry();
      const posArray = new Float32Array(count * 3);
      for (let i = 0; i < count * 3; i += 3) {
        posArray[i] = (Math.random() - 0.5) * 16;
        posArray[i + 1] = (Math.random() - 0.5) * 10;
        posArray[i + 2] = (Math.random() - 0.5) * 16;
      }
      partGeo.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
      const partMat = new THREE.PointsMaterial({ size: 0.15, color: 0x00f0ff, transparent: true, opacity: 0.7 });
      const particles = new THREE.Points(partGeo, partMat);
      group.add(particles);
    } else if (mode === 'statarb') {
      // MODE 3: 3D ORNSTEIN-UHLENBECK POTENTIAL WELL
      const wellGeo = new THREE.CylinderGeometry(10, 1, 5, 32, 8, true);
      const wellMat = new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        wireframe: true,
        transparent: true,
        opacity: 0.4
      });
      const well = new THREE.Mesh(wellGeo, wellMat);
      well.position.y = -1;
      group.add(well);

      // Z-Score Energy Particle Ball
      const ballGeo = new THREE.SphereGeometry(1.2, 32, 32);
      const ballMat = new THREE.MeshStandardMaterial({
        color: Math.abs(zScore) >= 1.5 ? 0xf59e0b : 0x10b981,
        emissive: Math.abs(zScore) >= 1.5 ? 0xd97706 : 0x059669,
        emissiveIntensity: 0.8
      });
      const ball = new THREE.Mesh(ballGeo, ballMat);
      // Position based on current Z-score
      ball.position.set(zScore * 3.5, -1 + (zScore ** 2) * 0.4, 0);
      group.add(ball);
    } else {
      // MODE 4: 3D HRP RISK SPHERES
      const riskWeights = [0.28, 0.22, 0.18, 0.14, 0.10, 0.08];
      riskWeights.forEach((w, i) => {
        const geo = new THREE.SphereGeometry(w * 8, 24, 24);
        const mat = new THREE.MeshStandardMaterial({
          color: 0x8b5cf6,
          emissive: 0x6d28d9,
          emissiveIntensity: 0.5,
          roughness: 0.3,
          metalness: 0.7
        });
        const mesh = new THREE.Mesh(geo, mat);
        const theta = (i / riskWeights.length) * Math.PI * 2;
        mesh.position.set(Math.cos(theta) * 7, Math.sin(i) * 2, Math.sin(theta) * 7);
        group.add(mesh);
      });
    }

    // 4. Animation Loop
    let animId: number;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      group.rotation.y += 0.004;
      renderer.render(scene, camera);
    };
    animate();

    // 5. Resize handler
    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', handleResize);
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [mode, zScore, regime, activeSymbol]);

  return <div ref={mountRef} className="w-full h-full relative" />;
};
