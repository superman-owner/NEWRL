import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

export default function ThreeCanvas({ mode, currentBar, metadata, topology }) {
  const containerRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const objectsGroupRef = useRef(null);
  const animationFrameIdRef = useRef(null);
  const particlesRef = useRef([]);

  // Mouse interaction state for Orbit controls
  const isDraggingRef = useRef(false);
  const previousMousePositionRef = useRef({ x: 0, y: 0 });
  const cameraSphericalRef = useRef({ radius: 45, theta: 0.8, phi: 1.1 });

  // Initialize Three.js Scene
  useEffect(() => {
    if (!containerRef.current) return;
    const container = containerRef.current;
    const width = container.clientWidth;
    const height = container.clientHeight;

    // 1. Scene
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x030712, 0.015);
    sceneRef.current = scene;

    // 2. Camera
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 1000);
    cameraRef.current = camera;
    updateCameraPosition();

    // 3. Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // 4. Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x38bdf8, 2.5);
    dirLight1.position.set(20, 40, 20);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xa855f7, 2.0);
    dirLight2.position.set(-20, -20, -20);
    scene.add(dirLight2);

    // 5. Starfield Background
    const starGeo = new THREE.BufferGeometry();
    const starCount = 1500;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount * 3; i += 3) {
      starPos[i] = (Math.random() - 0.5) * 300;
      starPos[i + 1] = (Math.random() - 0.5) * 300;
      starPos[i + 2] = (Math.random() - 0.5) * 300;
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0x38bdf8,
      size: 1.2,
      transparent: true,
      opacity: 0.6
    });
    const starField = new THREE.Points(starGeo, starMat);
    scene.add(starField);

    // 6. Dynamic Objects Container
    const objectsGroup = new THREE.Group();
    scene.add(objectsGroup);
    objectsGroupRef.current = objectsGroup;

    // Resize Handler
    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    // Mouse Drag Rotation
    const onMouseDown = (e) => {
      isDraggingRef.current = true;
      previousMousePositionRef.current = { x: e.clientX, y: e.clientY };
    };
    const onMouseMove = (e) => {
      if (!isDraggingRef.current) return;
      const deltaX = e.clientX - previousMousePositionRef.current.x;
      const deltaY = e.clientY - previousMousePositionRef.current.y;
      
      cameraSphericalRef.current.theta -= deltaX * 0.008;
      cameraSphericalRef.current.phi = Math.max(0.1, Math.min(Math.PI - 0.1, cameraSphericalRef.current.phi - deltaY * 0.008));
      
      previousMousePositionRef.current = { x: e.clientX, y: e.clientY };
      updateCameraPosition();
    };
    const onMouseUp = () => {
      isDraggingRef.current = false;
    };
    const onWheel = (e) => {
      cameraSphericalRef.current.radius = Math.max(15, Math.min(120, cameraSphericalRef.current.radius + e.deltaY * 0.05));
      updateCameraPosition();
    };

    container.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    container.addEventListener('wheel', onWheel, { passive: true });

    // Animation Loop
    let clock = new THREE.Clock();
    const animate = () => {
      animationFrameIdRef.current = requestAnimationFrame(animate);
      const elapsedTime = clock.getElapsedTime();

      // Gentle continuous rotation
      if (!isDraggingRef.current && objectsGroupRef.current) {
        objectsGroupRef.current.rotation.y = elapsedTime * 0.06;
      }

      // Animate Lead-Lag Particle Pulses
      if (particlesRef.current && particlesRef.current.length > 0) {
        particlesRef.current.forEach((p) => {
          p.progress = (p.progress + p.speed) % 1.0;
          p.mesh.position.lerpVectors(p.start, p.end, p.progress);
        });
      }

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.removeEventListener('resize', handleResize);
      container.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      container.removeEventListener('wheel', onWheel);
      cancelAnimationFrame(animationFrameIdRef.current);
      if (renderer.domElement && container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
      renderer.dispose();
    };
  }, []);

  const updateCameraPosition = () => {
    if (!cameraRef.current) return;
    const { radius, theta, phi } = cameraSphericalRef.current;
    const x = radius * Math.sin(phi) * Math.sin(theta);
    const y = radius * Math.cos(phi);
    const z = radius * Math.sin(phi) * Math.cos(theta);
    cameraRef.current.position.set(x, y, z);
    cameraRef.current.lookAt(0, 0, 0);
  };

  // Helper to create 2D Text Sprites in 3D space
  const createTextSprite = (text, color = '#ffffff', fontSize = 32) => {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'rgba(0,0,0,0)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = `bold ${fontSize}px Orbitron, sans-serif`;
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    ctx.fillText(text, 128, 70);

    const texture = new THREE.CanvasTexture(canvas);
    const spriteMat = new THREE.SpriteMaterial({ map: texture, transparent: true });
    const sprite = new THREE.Sprite(spriteMat);
    sprite.scale.set(6, 3, 1);
    return sprite;
  };

  // Re-build 3D Scene when Mode or CurrentBar changes
  useEffect(() => {
    if (!objectsGroupRef.current || !currentBar) return;
    const group = objectsGroupRef.current;
    
    // Clear previous dynamic meshes
    while (group.children.length > 0) {
      const obj = group.children[0];
      group.remove(obj);
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    }
    particlesRef.current = [];

    // -------------------------------------------------------------
    // MODE 1: 3D GRAPH TOPOLOGY & MST (Phase 4)
    // -------------------------------------------------------------
    if (mode === 'network') {
      const symbols = metadata?.symbols || ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'USDCHF', 'XAUUSD'];
      const n = symbols.length;
      const radius = 18;

      const nodePositions = {};
      symbols.forEach((sym, idx) => {
        const angle = (idx / n) * Math.PI * 2;
        const elevation = (idx % 2 === 0 ? 3 : -3);
        const pos = new THREE.Vector3(Math.cos(angle) * radius, elevation, Math.sin(angle) * radius);
        nodePositions[sym] = pos;

        const isHub = sym === metadata?.hub_asset;
        const isLeader = sym === metadata?.leader_asset;
        const isFollower = sym === metadata?.follower_asset;

        let nodeColor = 0x38bdf8; // Default Cyan
        let nodeSize = 1.6;
        if (isHub) {
          nodeColor = 0xf59e0b; // Amber Gold Hub
          nodeSize = 2.4;
        } else if (isLeader) {
          nodeColor = 0x10b981; // Emerald Leader
          nodeSize = 2.2;
        } else if (isFollower) {
          nodeColor = 0xa855f7; // Violet Follower
          nodeSize = 1.8;
        }

        // Node Sphere
        const geo = new THREE.SphereGeometry(nodeSize, 32, 32);
        const mat = new THREE.MeshStandardMaterial({
          color: nodeColor,
          emissive: nodeColor,
          emissiveIntensity: 0.6,
          roughness: 0.2,
          metalness: 0.8
        });
        const sphere = new THREE.Mesh(geo, mat);
        sphere.position.copy(pos);
        group.add(sphere);

        // Outer Glow Wireframe
        const wireGeo = new THREE.SphereGeometry(nodeSize * 1.35, 16, 16);
        const wireMat = new THREE.MeshBasicMaterial({
          color: nodeColor,
          wireframe: true,
          transparent: true,
          opacity: 0.35
        });
        const wireSphere = new THREE.Mesh(wireGeo, wireMat);
        wireSphere.position.copy(pos);
        group.add(wireSphere);

        // Sprite Label
        const priceVal = currentBar.prices?.[sym]?.toFixed(sym.includes('JPY') ? 2 : (sym.includes('XAU') ? 1 : 4)) || '';
        const sprite = createTextSprite(`${sym}\n${priceVal}`, isHub ? '#f59e0b' : '#38bdf8', 26);
        sprite.position.copy(pos.clone().add(new THREE.Vector3(0, nodeSize + 2.5, 0)));
        group.add(sprite);
      });

      // Render MST Edges (Solid Glowing Lines)
      const mstEdges = topology?.mst_edges || [];
      mstEdges.forEach((edge) => {
        const p1 = nodePositions[edge.source];
        const p2 = nodePositions[edge.target];
        if (p1 && p2) {
          const lineGeo = new THREE.BufferGeometry().setFromPoints([p1, p2]);
          const lineMat = new THREE.LineBasicMaterial({
            color: 0x06b6d4,
            transparent: true,
            opacity: 0.75,
            linewidth: 2
          });
          const line = new THREE.Line(lineGeo, lineMat);
          group.add(line);
        }
      });

      // Render Directed Lead-Lag Channels & Particle Photons
      const channels = topology?.lead_lag_channels || [];
      channels.forEach((ch, idx) => {
        const start = nodePositions[ch.leader];
        const end = nodePositions[ch.follower];
        if (start && end) {
          // Curved dashed arc
          const curve = new THREE.QuadraticBezierCurve3(
            start,
            new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5).add(new THREE.Vector3(0, 6, 0)),
            end
          );
          const arcPoints = curve.getPoints(30);
          const arcGeo = new THREE.BufferGeometry().setFromPoints(arcPoints);
          const arcMat = new THREE.LineDashedMaterial({
            color: 0xec4899,
            dashSize: 1,
            gapSize: 0.5,
            transparent: true,
            opacity: 0.5
          });
          const arcLine = new THREE.Line(arcGeo, arcMat);
          arcLine.computeLineDistances();
          group.add(arcLine);

          // Moving photon particle
          const particleGeo = new THREE.SphereGeometry(0.45, 12, 12);
          const particleMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
          const particleMesh = new THREE.Mesh(particleGeo, particleMat);
          group.add(particleMesh);

          particlesRef.current.push({
            mesh: particleMesh,
            start,
            end,
            progress: (idx * 0.25) % 1.0,
            speed: 0.008 + (ch.strength || 0.01) * 0.15
          });
        }
      });
    }

    // -------------------------------------------------------------
    // MODE 2: 3D META-REGIME PHASE SPACE (Phase 1)
    // -------------------------------------------------------------
    else if (mode === 'regime') {
      // 3D Axis Grid
      const grid = new THREE.GridHelper(30, 15, 0x06b6d4, 0x1e293b);
      grid.position.y = -10;
      group.add(grid);

      // 3 Regime Attractor Centers
      // Bull: (+Return, Low Vol, Hurst > 0.55)
      // Bear: (-Return, High Vol, Hurst ~ 0.50)
      // Chop: (~0 Return, Med Vol, Hurst < 0.45)
      const attractors = [
        { name: 'Bull Regime (0)', pos: new THREE.Vector3(10, -5, 10), color: 0x10b981 },
        { name: 'Bear Regime (1)', pos: new THREE.Vector3(-10, 12, -8), color: 0xf43f5e },
        { name: 'Chop Regime (2)', pos: new THREE.Vector3(0, -2, -10), color: 0x8b5cf6 }
      ];

      attractors.forEach((att) => {
        const geo = new THREE.SphereGeometry(3.5, 24, 24);
        const mat = new THREE.MeshStandardMaterial({
          color: att.color,
          transparent: true,
          opacity: 0.35,
          wireframe: true
        });
        const sphere = new THREE.Mesh(geo, mat);
        sphere.position.copy(att.pos);
        group.add(sphere);

        const sprite = createTextSprite(att.name, att.color === 0x10b981 ? '#10b981' : (att.color === 0xf43f5e ? '#f43f5e' : '#a855f7'), 24);
        sprite.position.copy(att.pos.clone().add(new THREE.Vector3(0, 5, 0)));
        group.add(sprite);
      });

      // Current Trajectory State Marker
      const ps = currentBar.phase_space || { return_drift: 0, volatility: 5, hurst: 0.5 };
      const currentX = THREE.MathUtils.clamp(ps.return_drift * 15, -15, 15);
      const currentY = THREE.MathUtils.clamp((ps.volatility - 10) * 1.2, -10, 15);
      const currentZ = THREE.MathUtils.clamp((ps.hurst - 0.5) * 40, -15, 15);

      const markerGeo = new THREE.SphereGeometry(1.8, 32, 32);
      const activeColor = currentBar.regime.dominant === 0 ? 0x10b981 : (currentBar.regime.dominant === 1 ? 0xf43f5e : 0x8b5cf6);
      const markerMat = new THREE.MeshStandardMaterial({
        color: activeColor,
        emissive: activeColor,
        emissiveIntensity: 0.9
      });
      const marker = new THREE.Mesh(markerGeo, markerMat);
      marker.position.set(currentX, currentY, currentZ);
      group.add(marker);

      const trailSprite = createTextSprite(`LIVE STATE\nP(Bull): ${(currentBar.regime.p_bull*100).toFixed(0)}%`, '#38bdf8', 22);
      trailSprite.position.set(currentX, currentY + 3.5, currentZ);
      group.add(trailSprite);
    }

    // -------------------------------------------------------------
    // MODE 3: 3D ORNSTEIN-UHLENBECK POTENTIAL WELL (Phase 2)
    // -------------------------------------------------------------
    else if (mode === 'statarb') {
      // Create 3D Parabolic Potential Well Mesh: V(x, z) = a * (x^2 + 0.1 * z^2)
      const widthSegments = 40;
      const heightSegments = 40;
      const wellGeo = new THREE.PlaneGeometry(30, 20, widthSegments, heightSegments);
      wellGeo.rotateX(-Math.PI / 2);

      const posAttr = wellGeo.attributes.position;
      for (let i = 0; i < posAttr.count; i++) {
        const x = posAttr.getX(i);
        const z = posAttr.getZ(i);
        const y = 0.08 * (x ** 2) - 8; // Parabolic bowl
        posAttr.setY(i, y);
      }
      wellGeo.computeVertexNormals();

      const wellMat = new THREE.MeshStandardMaterial({
        color: 0x0284c7,
        wireframe: true,
        transparent: true,
        opacity: 0.4
      });
      const wellMesh = new THREE.Mesh(wellGeo, wellMat);
      group.add(wellMesh);

      // Entry Barrier Rings
      const ringGeo = new THREE.TorusGeometry(8, 0.15, 8, 40);
      ringGeo.rotateX(Math.PI / 2);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.6 });
      const upperRing = new THREE.Mesh(ringGeo, ringMat);
      upperRing.position.set(0, -2.8, 0);
      group.add(upperRing);

      // Spread Ball inside Potential Well
      const zScore = currentBar.statarb?.z_score || 0.0;
      const ballX = THREE.MathUtils.clamp(zScore * 4.0, -12, 12);
      const ballY = 0.08 * (ballX ** 2) - 6.5;

      const ballGeo = new THREE.SphereGeometry(1.5, 32, 32);
      const ballColor = Math.abs(zScore) >= 1.5 ? (zScore > 0 ? 0xf43f5e : 0x10b981) : 0x38bdf8;
      const ballMat = new THREE.MeshStandardMaterial({
        color: ballColor,
        emissive: ballColor,
        emissiveIntensity: 0.8,
        metalness: 0.9,
        roughness: 0.1
      });
      const ballMesh = new THREE.Mesh(ballGeo, ballMat);
      ballMesh.position.set(ballX, ballY, 0);
      group.add(ballMesh);

      const zSprite = createTextSprite(`Z-SCORE: ${zScore.toFixed(2)}σ\nBeta: ${currentBar.statarb?.kalman_beta}`, '#38bdf8', 26);
      zSprite.position.set(ballX, ballY + 3.5, 0);
      group.add(zSprite);
    }

    // -------------------------------------------------------------
    // MODE 4: 3D HRP RISK SPHERES & CVaR (Phase 3)
    // -------------------------------------------------------------
    else if (mode === 'risk') {
      const weights = topology?.hrp_weights || { EURUSD: 0.2, GBPUSD: 0.2, USDJPY: 0.15, USDCAD: 0.35, XAUUSD: 0.1 };
      const symbols = Object.keys(weights);
      const n = symbols.length;

      symbols.forEach((sym, idx) => {
        const w = weights[sym] || 0.1;
        const angle = (idx / n) * Math.PI * 2;
        const dist = 14;
        const pos = new THREE.Vector3(Math.cos(angle) * dist, 0, Math.sin(angle) * dist);

        // Sphere radius scaled by HRP weight
        const radius = Math.max(1.0, w * 18);
        const geo = new THREE.SphereGeometry(radius, 32, 32);
        const mat = new THREE.MeshStandardMaterial({
          color: 0x8b5cf6,
          emissive: 0x8b5cf6,
          emissiveIntensity: 0.4,
          transparent: true,
          opacity: 0.75,
          roughness: 0.3
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.copy(pos);
        group.add(mesh);

        const sprite = createTextSprite(`${sym}\n${(w * 100).toFixed(1)}%`, '#c084fc', 24);
        sprite.position.copy(pos.clone().add(new THREE.Vector3(0, radius + 2.0, 0)));
        group.add(sprite);
      });

      // Center CVaR Shockwave Rings
      const cvarVal = currentBar.risk?.cvar_99 || 0.05;
      const shockwaveGeo = new THREE.RingGeometry(2, 2.5 + cvarVal * 50, 32);
      shockwaveGeo.rotateX(-Math.PI / 2);
      const shockwaveMat = new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.5
      });
      const shockwave = new THREE.Mesh(shockwaveGeo, shockwaveMat);
      shockwave.position.set(0, -6, 0);
      group.add(shockwave);

      const centerSprite = createTextSprite(`CVaR 99%: ${(cvarVal * 100).toFixed(2)}%\nCircuit: ${currentBar.risk?.circuit_breaker}`, '#f43f5e', 24);
      centerSprite.position.set(0, -2, 0);
      group.add(centerSprite);
    }
  }, [mode, currentBar, metadata, topology]);

  return (
    <div className="relative w-full h-full">
      <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />
      {/* Visual Navigation Compass */}
      <div className="absolute bottom-6 right-6 text-[10px] text-slate-500 font-mono flex items-center gap-2 bg-slate-950/80 px-3 py-1.5 rounded-md border border-slate-800 backdrop-blur-md pointer-events-none">
        <span className="inline-block w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
        <span>3D Orbit: Left-Click + Drag | Zoom: Scroll</span>
      </div>
    </div>
  );
}
