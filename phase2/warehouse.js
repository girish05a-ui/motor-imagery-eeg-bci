/**
 * NEUROPILOT — 3D Planetary Environment, 6-Wheeled Rover & Camera Engine
 *
 * Uses locally vendored Three.js r170 (no external CDN, no OrbitControls dependency).
 * Exports createWorld(canvas) with clean lifecycle, kinematic rover simulation,
 * terrain heightfield, collision detection, mission checkpoints, and 4 camera modes.
 */
import * as THREE from "./three.module.min.js";

// ============================================================================
// 1. CONSTANTS & MISSION MAP
// ============================================================================

export const WORLD_RADIUS = 46;
export const TERRAIN_SIZE = 180;
export const TERRAIN_SEGMENTS = 120;
export const ROVER_RADIUS = 1.55;
export const WHEEL_RADIUS = 0.36;

export const CHECKPOINT_DEFS = [
  {
    id: "alpha",
    code: "ALPHA",
    title: "Geological Survey",
    description: "Stratified basalt-hematite outcrop",
    surveyLog: "Core scan: vesicular basalt with oxidized iron veins (Fe2O3 rich). Sample indexed.",
    x: -6.2,
    z: -16.5,
    radius: 4.5,
    color: 0x5ef0c6,
  },
  {
    id: "beta",
    code: "BETA",
    title: "Environmental Scan",
    description: "Atmospheric telemetry tripod",
    surveyLog: "Atm. reading: 0.72 kPa CO2-dominant haze, wind 4.1 m/s NW, surface -48°C.",
    x: 9,
    z: -28,
    radius: 4.5,
    color: 0x66c2ff,
  },
  {
    id: "gamma",
    code: "GAMMA",
    title: "Final Transmission",
    description: "High-gain orbital relay station",
    surveyLog: "Uplink locked: telemetry packet queued for orbital relay. Protocol 01 complete.",
    x: 0,
    z: -42,
    radius: 4.9,
    color: 0xf5a54a,
  },
];

const CRATERS = [
  { x: 16, z: -9, radius: 6.2, depth: 1.55, rim: 0.62 },
  { x: -18, z: -29, radius: 7.4, depth: 1.85, rim: 0.72 },
  { x: 20, z: -38, radius: 6.0, depth: 1.45, rim: 0.55 },
  { x: -24, z: -6, radius: 5.0, depth: 1.1, rim: 0.45 },
];

const HERO_ROCKS = [
  { x: -15.5, z: -10, s: 1.85, h: 1.35 },
  { x: -4.2, z: -22.5, s: 1.55, h: 1.1 },
  { x: 14.5, z: -21, s: 2.0, h: 1.45 },
  { x: 1.8, z: -33.5, s: 1.45, h: 1.05 },
  { x: -9.5, z: -37, s: 1.9, h: 1.55 },
  { x: 11.2, z: -41, s: 2.1, h: 1.5 },
  { x: 6.2, z: -11.5, s: 1.35, h: 0.95 },
  { x: -10.5, z: -4.5, s: 1.65, h: 1.2 },
  { x: 22, z: -24, s: 2.4, h: 1.8 },
  { x: -24, z: -18, s: 2.3, h: 1.7 },
  { x: 18, z: -3, s: 1.9, h: 1.3 },
  { x: -17, z: -42, s: 2.6, h: 2.0 },
];

const COMMAND_COLORS = {
  idle: 0x7ea2be,
  forward: 0x5ef0c6,
  left: 0x66c2ff,
  right: 0x66c2ff,
  stop: 0xf5a54a,
  scan: 0xffd166,
  complete: 0x5ef0c6,
};

// ============================================================================
// 2. DETERMINISTIC NOISE & TERRAIN HEIGHTFIELD
// ============================================================================

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(ix, iz) {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function smoothNoise(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm(x, z) {
  let v = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    v += amp * (smoothNoise(x * freq, z * freq) * 2 - 1);
    freq *= 2.04;
    amp *= 0.48;
  }
  return v;
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function terrainHeight(x, z) {
  const r = Math.hypot(x, z);

  // Base undulating planetary dunes
  let h = fbm(x * 0.036 + 2.1, z * 0.036 - 1.4) * 1.45;
  h += fbm(x * 0.11 - 4.3, z * 0.11 + 3.7) * 0.24;

  // Sculpted craters with depressed bowl + raised ejecta rim
  for (let i = 0; i < CRATERS.length; i++) {
    const c = CRATERS[i];
    const d = Math.hypot(x - c.x, z - c.z) / c.radius;
    if (d < 1.75) {
      if (d < 0.85) {
        const bowl = Math.cos((d / 0.85) * (Math.PI * 0.5));
        h -= c.depth * bowl * bowl;
      }
      const rimDist = d - 0.96;
      h += c.rim * Math.exp(-(rimDist * rimDist) / 0.075);
    }
  }

  // Subtle rise toward Gamma ridge (gives scenic elevation climb)
  h += smoothstep(-28, -48, z) * 1.1;

  // Outer canyon / mountain ridge ring enclosing the horizon
  if (r > 47) {
    const ring = smoothstep(47, 84, r);
    const peaks = 0.6 + 0.55 * (fbm(x * 0.052 + 8.2, z * 0.052 + 1.9) * 0.5 + 0.5);
    h += ring * ring * 12.8 * peaks;
  }

  // Flatten landing pad and checkpoint pads gently so structures sit cleanly
  const landingBlend = 1 - smoothstep(4.2, 10.5, Math.hypot(x, z));
  h = h * (1 - landingBlend) + 0.0 * landingBlend;

  for (let i = 0; i < CHECKPOINT_DEFS.length; i++) {
    const cp = CHECKPOINT_DEFS[i];
    const cpDist = Math.hypot(x - cp.x, z - cp.z);
    const blend = 1 - smoothstep(3.2, 7.8, cpDist);
    const targetH = cp.id === "gamma" ? 0.85 : cp.id === "beta" ? 0.25 : 0.05;
    h = h * (1 - blend) + targetH * blend;
  }

  return h;
}

// ============================================================================
// 3. PROCEDURAL PBR TEXTURES (OFFSCREEN CANVAS, ZERO EXTERNAL FILES)
// ============================================================================

function createRegolithTextures() {
  const size = 512;
  const rng = mulberry32(4207);

  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext("2d");

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext("2d");

  // Warm neutral base (vertex colors tint ochre/basalt strata)
  aCtx.fillStyle = "#c8b7a5";
  aCtx.fillRect(0, 0, size, size);
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, size, size);

  // Subtle wind-blown ripple streaks
  for (let i = 0; i < 64; i++) {
    const y = (i / 64) * size;
    const alpha = 0.03 + rng() * 0.04;
    aCtx.fillStyle = i % 2 === 0 ? `rgba(255,235,212,${alpha})` : `rgba(82,58,42,${alpha})`;
    aCtx.beginPath();
    aCtx.moveTo(0, y);
    for (let x = 0; x <= size; x += 32) {
      aCtx.lineTo(x, y + Math.sin((x / size) * Math.PI * 2 + i * 0.35) * 6);
    }
    aCtx.lineTo(size, y + 6);
    aCtx.lineTo(0, y + 6);
    aCtx.closePath();
    aCtx.fill();

    bCtx.fillStyle = i % 2 === 0 ? "rgba(210,210,210,0.06)" : "rgba(50,50,50,0.06)";
    bCtx.fillRect(0, y, size, 3);
  }

  // Fine mineral grain & pebbles
  for (let i = 0; i < 6500; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const rad = rng() < 0.92 ? 0.7 + rng() * 1.4 : 1.8 + rng() * 3.2;
    const shade = 110 + Math.floor(rng() * 120);
    aCtx.fillStyle = `rgba(${shade + 12},${shade - 6},${shade - 22},${0.16 + rng() * 0.22})`;
    aCtx.beginPath();
    aCtx.arc(x, y, rad, 0, Math.PI * 2);
    aCtx.fill();

    const bv = Math.floor(85 + rng() * 135);
    bCtx.fillStyle = `rgba(${bv},${bv},${bv},0.28)`;
    bCtx.beginPath();
    bCtx.arc(x, y, rad * 0.95, 0, Math.PI * 2);
    bCtx.fill();
  }

  const albedo = new THREE.CanvasTexture(albedoCanvas);
  albedo.wrapS = albedo.wrapT = THREE.RepeatWrapping;
  albedo.repeat.set(16, 16);
  albedo.colorSpace = THREE.SRGBColorSpace;

  const bump = new THREE.CanvasTexture(bumpCanvas);
  bump.wrapS = bump.wrapT = THREE.RepeatWrapping;
  bump.repeat.set(16, 16);

  return { albedo, bump };
}

function createPlanetTexture() {
  const w = 512;
  const h = 256;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const rng = mulberry32(9911);

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0.0, "#4e627a");
  grad.addColorStop(0.22, "#7f8ea3");
  grad.addColorStop(0.45, "#a99284");
  grad.addColorStop(0.65, "#7e6865");
  grad.addColorStop(0.85, "#4c5468");
  grad.addColorStop(1.0, "#2f384a");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Atmospheric cloud bands
  for (let i = 0; i < 42; i++) {
    const y = rng() * h;
    const bandH = 2 + rng() * 11;
    const alpha = 0.06 + rng() * 0.14;
    ctx.fillStyle = rng() > 0.45 ? `rgba(225,212,202,${alpha})` : `rgba(48,58,78,${alpha})`;
    ctx.fillRect(0, y, w, bandH);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRingTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 16;
  const ctx = c.getContext("2d");
  const rng = mulberry32(3312);
  for (let x = 0; x < 256; x++) {
    const t = x / 255;
    const env = Math.sin(t * Math.PI);
    const gap = Math.abs(t - 0.56) < 0.045 ? 0.15 : 1.0;
    const alpha = Math.max(0, Math.min(1, env * gap * (0.28 + 0.52 * rng())));
    ctx.fillStyle = `rgba(226, 200, 178, ${alpha.toFixed(3)})`;
    ctx.fillRect(x, 0, 1, 16);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createDustSpriteTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, "rgba(228, 175, 132, 0.85)");
  g.addColorStop(0.45, "rgba(198, 138, 98, 0.35)");
  g.addColorStop(1, "rgba(160, 108, 78, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function createLabelTexture(text, subtext, accentHex = "#5ef0c6") {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgba(8, 16, 26, 0.86)";
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 4;
  roundRect(ctx, 8, 8, 496, 112, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = accentHex;
  ctx.font = "700 44px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(text, 256, 62);

  ctx.fillStyle = "#d9e6f2";
  ctx.font = "500 24px system-ui, -apple-system, sans-serif";
  ctx.fillText(subtext, 256, 98);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// ============================================================================
// 4. SKY DOME, PLANET, TERRAIN & PROPS
// ============================================================================

function buildSkyAndPlanet(scene, sunDir) {
  const skyGeo = new THREE.SphereGeometry(165, 32, 18);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uSunDir: { value: sunDir.clone().normalize() },
      uZenith: { value: new THREE.Color(0x0d1b2f) },
      uMid: { value: new THREE.Color(0x3a4f6b) },
      uHorizon: { value: new THREE.Color(0x9a6d56) },
      uSunColor: { value: new THREE.Color(0xffdfa8) },
    },
    vertexShader: `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      uniform vec3 uSunColor;
      varying vec3 vWorldDir;
      void main() {
        vec3 d = normalize(vWorldDir);
        float h = clamp(d.y, 0.0, 1.0);
        vec3 col = mix(uHorizon, uMid, smoothstep(0.0, 0.28, h));
        col = mix(col, uZenith, smoothstep(0.24, 0.85, h));
        float sunAmt = max(dot(d, uSunDir), 0.0);
        col += uSunColor * pow(sunAmt, 14.0) * 0.42;
        col += uSunColor * smoothstep(0.9965, 0.9994, sunAmt) * 1.1;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const sky = new THREE.Mesh(skyGeo, skyMat);
  scene.add(sky);

  // Subtle upper-sky starfield
  const starRng = mulberry32(8123);
  const starCount = 420;
  const starPositions = new Float32Array(starCount * 3);
  for (let i = 0; i < starCount; i++) {
    const theta = starRng() * Math.PI * 2;
    const phi = Math.acos(0.18 + starRng() * 0.82);
    const rad = 152;
    starPositions[i * 3] = Math.sin(phi) * Math.cos(theta) * rad;
    starPositions[i * 3 + 1] = Math.cos(phi) * rad;
    starPositions[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * rad;
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
  const starMat = new THREE.PointsMaterial({
    color: 0xdceaff,
    size: 0.75,
    transparent: true,
    opacity: 0.65,
    fog: false,
    depthWrite: false,
  });
  scene.add(new THREE.Points(starGeo, starMat));

  // Distant ringed exoplanet framed cleanly in the upper-left sky above the ridge
  const planetGroup = new THREE.Group();
  planetGroup.position.set(-18, 29, -122);
  const planetTex = createPlanetTexture();
  const planetMesh = new THREE.Mesh(
    new THREE.SphereGeometry(18, 28, 20),
    new THREE.MeshStandardMaterial({
      map: planetTex,
      roughness: 0.88,
      metalness: 0.0,
      fog: false,
      emissive: 0x2a3b52,
      emissiveIntensity: 0.52,
    })
  );
  planetGroup.add(planetMesh);

  const ringTex = createRingTexture();
  const ringGeo = new THREE.RingGeometry(23, 35, 56);
  // Radial UV mapping for concentric ring texture
  const uv = ringGeo.attributes.uv;
  const pos = ringGeo.attributes.position;
  for (let i = 0; i < uv.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const rad = Math.hypot(px, py);
    uv.setXY(i, (rad - 23) / 12, 0.5);
  }
  const ringMesh = new THREE.Mesh(
    ringGeo,
    new THREE.MeshBasicMaterial({
      map: ringTex,
      transparent: true,
      opacity: 0.7,
      side: THREE.DoubleSide,
      fog: false,
      depthWrite: false,
    })
  );
  ringMesh.rotation.x = Math.PI * 0.41;
  ringMesh.rotation.y = 0.24;
  planetGroup.add(ringMesh);
  scene.add(planetGroup);

  return { sky, planetGroup, textures: [planetTex, ringTex] };
}

function buildTerrain(scene) {
  const geo = new THREE.PlaneGeometry(TERRAIN_SIZE, TERRAIN_SIZE, TERRAIN_SEGMENTS, TERRAIN_SEGMENTS);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const cFlat = new THREE.Color(0xc28056);
  const cDust = new THREE.Color(0xd6976c);
  const cBasalt = new THREE.Color(0x7c5f4e);
  const cRidge = new THREE.Color(0x96654d);
  const cPad = new THREE.Color(0x6e737a);
  const tmp = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const h = terrainHeight(x, z);
    pos.setY(i, h);
  }
  geo.computeVertexNormals();
  const norm = geo.attributes.normal;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const y = pos.getY(i);
    const ny = norm.getY(i);
    const slope = 1 - Math.max(0, Math.min(1, ny));

    const noiseVal = smoothNoise(x * 0.09 + 12, z * 0.09 - 7);
    tmp.copy(cFlat).lerp(cDust, noiseVal * 0.65);
    tmp.lerp(cRidge, smoothstep(1.2, 8.5, y) * 0.65);
    tmp.lerp(cBasalt, smoothstep(0.08, 0.34, slope) * 0.85);

    // Scorched landing site pad tint
    const landingDist = Math.hypot(x, z);
    if (landingDist < 5.2) {
      tmp.lerp(cPad, (1 - smoothstep(2.6, 5.2, landingDist)) * 0.62);
    }

    colors[i * 3] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const { albedo, bump } = createRegolithTextures();
  const mat = new THREE.MeshStandardMaterial({
    map: albedo,
    bumpMap: bump,
    bumpScale: 0.18,
    vertexColors: true,
    roughness: 0.93,
    metalness: 0.04,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = true;
  scene.add(mesh);

  return { mesh, textures: [albedo, bump] };
}

function makeRockGeometry(seed) {
  const geo = new THREE.IcosahedronGeometry(1, 1);
  const pos = geo.attributes.position;
  const rng = mulberry32(seed);
  const ox = rng() * 10;
  const oy = rng() * 10;
  const oz = rng() * 10;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const n = 0.72 + 0.42 * smoothNoise(vx * 1.9 + ox, vz * 1.9 + oz) + 0.14 * Math.sin(vy * 3.1 + oy);
    pos.setXYZ(i, vx * n, vy * n * 0.72, vz * n);
  }
  geo.computeVertexNormals();
  return geo;
}

function isNearClearZone(x, z, padExtra = 0) {
  if (Math.hypot(x, z) < 7.2 + padExtra) return true;
  for (const cp of CHECKPOINT_DEFS) {
    if (Math.hypot(x - cp.x, z - cp.z) < cp.radius + 2.4 + padExtra) return true;
  }
  return false;
}

function buildRocksAndObstacles(scene) {
  const rockGeo = makeRockGeometry(5519);
  const rockMat = new THREE.MeshStandardMaterial({
    color: 0xa67658,
    roughness: 0.84,
    metalness: 0.06,
  });
  const darkRockMat = new THREE.MeshStandardMaterial({
    color: 0x7a5f52,
    roughness: 0.8,
    metalness: 0.1,
  });

  const obstacles = [];

  // Hero boulders (physical collision hazards)
  HERO_ROCKS.forEach((rk, i) => {
    const m = new THREE.Mesh(rockGeo, i % 3 === 0 ? darkRockMat : rockMat);
    const y = terrainHeight(rk.x, rk.z);
    m.position.set(rk.x, y + rk.h * 0.34, rk.z);
    m.scale.set(rk.s, rk.h, rk.s * (0.85 + (i % 3) * 0.12));
    m.rotation.y = i * 1.17;
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
    obstacles.push({
      x: rk.x,
      z: rk.z,
      radius: rk.s * 0.92,
      label: "Boulders",
    });
  });

  // Add crater interior hazard zones (rover can climb rim edge, blocked from plunging in)
  CRATERS.forEach((cr, i) => {
    obstacles.push({
      x: cr.x,
      z: cr.z,
      radius: cr.radius * 0.72,
      label: `Crater ${i + 1}`,
    });
  });

  // Instanced decorative rocks & pebbles (zero collision overhead, 1 draw call!)
  const rng = mulberry32(2026);
  const count = 135;
  const inst = new THREE.InstancedMesh(rockGeo, rockMat, count);
  inst.receiveShadow = true;
  inst.castShadow = false;
  const dummy = new THREE.Object3D();
  const tint = new THREE.Color();
  let placed = 0;
  let attempts = 0;
  while (placed < count && attempts < 900) {
    attempts++;
    const angle = rng() * Math.PI * 2;
    const dist = 6.5 + Math.pow(rng(), 0.78) * 56;
    const x = Math.cos(angle) * dist;
    const z = Math.sin(angle) * dist;
    if (isNearClearZone(x, z, -0.5)) continue;
    const sc = 0.22 + Math.pow(rng(), 2.2) * 1.2;
    const y = terrainHeight(x, z);
    dummy.position.set(x, y + sc * 0.2, z);
    dummy.rotation.set(rng() * 0.3, rng() * Math.PI * 2, rng() * 0.3);
    dummy.scale.set(sc * (0.8 + rng() * 0.5), sc * (0.55 + rng() * 0.45), sc * (0.8 + rng() * 0.5));
    dummy.updateMatrix();
    inst.setMatrixAt(placed, dummy.matrix);
    const tone = 0.78 + rng() * 0.34;
    tint.setRGB(0.68 * tone, 0.47 * tone, 0.36 * tone);
    inst.setColorAt(placed, tint);
    placed++;
  }
  inst.count = placed;
  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  scene.add(inst);

  return { obstacles };
}

function buildLandingSite(scene) {
  const g = new THREE.Group();
  const baseY = terrainHeight(0, 0);
  g.position.set(0, baseY, 0);

  const metalMat = new THREE.MeshStandardMaterial({ color: 0x4b5c6e, roughness: 0.48, metalness: 0.62 });
  const padMat = new THREE.MeshStandardMaterial({ color: 0x3b4754, roughness: 0.78, metalness: 0.2 });
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x5ef0c6, transparent: true, opacity: 0.5 });

  // Hexagonal landing deck plate
  const deck = new THREE.Mesh(new THREE.CylinderGeometry(3.4, 3.85, 0.14, 8), padMat);
  deck.position.y = 0.05;
  deck.receiveShadow = true;
  g.add(deck);

  // Subtle perimeter target ring
  const ring = new THREE.Mesh(new THREE.RingGeometry(3.55, 3.78, 32), ringMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.06;
  g.add(ring);

  // Four low perimeter marker pylons
  const beaconMat = new THREE.MeshStandardMaterial({
    color: 0x5ef0c6,
    emissive: 0x5ef0c6,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  });
  const beacons = [];
  for (let i = 0; i < 4; i++) {
    const a = Math.PI / 4 + (i * Math.PI) / 2;
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.09, 0.58, 8), metalMat);
    post.position.set(Math.cos(a) * 3.8, 0.29, Math.sin(a) * 3.8);
    post.castShadow = true;
    g.add(post);

    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 8), beaconMat);
    bulb.position.set(Math.cos(a) * 3.8, 0.62, Math.sin(a) * 3.8);
    g.add(bulb);
    beacons.push(bulb);
  }

  // Ground direction chevron pointing North (-Z) toward Mission route
  const arrowGeo = new THREE.ConeGeometry(0.32, 0.72, 3);
  arrowGeo.rotateX(-Math.PI / 2);
  const arrow = new THREE.Mesh(
    arrowGeo,
    new THREE.MeshBasicMaterial({ color: 0x5ef0c6, transparent: true, opacity: 0.65 })
  );
  arrow.position.set(0, 0.14, -4.45);
  g.add(arrow);

  scene.add(g);
  return { group: g, beacons, beaconMat };
}

function buildCheckpoints(scene) {
  const metalMat = new THREE.MeshStandardMaterial({ color: 0x5d6d80, roughness: 0.46, metalness: 0.65 });
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xe6edf5, roughness: 0.4, metalness: 0.18 });
  const basaltMat = new THREE.MeshStandardMaterial({ color: 0x7b6357, roughness: 0.82, metalness: 0.1 });

  const entries = [];
  const disposableTextures = [];

  CHECKPOINT_DEFS.forEach((def) => {
    const g = new THREE.Group();
    const y = terrainHeight(def.x, def.z);
    g.position.set(def.x, y, def.z);

    // Ground zone ring
    const ringMat = new THREE.MeshBasicMaterial({
      color: def.color,
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
    });
    const zoneRing = new THREE.Mesh(new THREE.RingGeometry(def.radius - 0.28, def.radius, 48), ringMat);
    zoneRing.rotation.x = -Math.PI / 2;
    zoneRing.position.y = 0.08;
    g.add(zoneRing);

    // Animated expanding scan pulse ring
    const pulseMat = new THREE.MeshBasicMaterial({
      color: def.color,
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const pulseRing = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.25, 40), pulseMat);
    pulseRing.rotation.x = -Math.PI / 2;
    pulseRing.position.y = 0.12;
    g.add(pulseRing);

    const glowMat = new THREE.MeshStandardMaterial({
      color: def.color,
      emissive: def.color,
      emissiveIntensity: 0.9,
      roughness: 0.25,
    });

    let animatedPart = null;
    let beamMesh = null;

    if (def.id === "alpha") {
      // Stratified mineral spire formation + marker beacon
      const spireA = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 1.15, 2.9, 7), basaltMat);
      spireA.position.set(-0.9, 1.35, -0.7);
      spireA.rotation.z = 0.12;
      spireA.castShadow = true;
      spireA.receiveShadow = true;
      g.add(spireA);

      const spireB = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.85, 2.0, 6), basaltMat);
      spireB.position.set(0.35, 0.9, -1.1);
      spireB.rotation.z = -0.18;
      spireB.castShadow = true;
      g.add(spireB);

      const crystal = new THREE.Mesh(new THREE.OctahedronGeometry(0.34, 0), glowMat);
      crystal.position.set(-0.2, 1.15, -0.35);
      g.add(crystal);
      animatedPart = crystal;
    } else if (def.id === "beta") {
      // Environmental weather tripod + spinning anemometer rotor
      for (let i = 0; i < 3; i++) {
        const a = (i * Math.PI * 2) / 3;
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.06, 2.35, 8), metalMat);
        leg.position.set(Math.cos(a) * 0.55, 1.05, Math.sin(a) * 0.55);
        leg.rotation.z = Math.cos(a) * 0.38;
        leg.rotation.x = -Math.sin(a) * 0.38;
        leg.castShadow = true;
        g.add(leg);
      }
      const pod = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.32, 0.45, 10), whiteMat);
      pod.position.y = 2.15;
      pod.castShadow = true;
      g.add(pod);

      const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.05, 1.15, 8), metalMat);
      mast.position.y = 2.9;
      g.add(mast);

      const rotor = new THREE.Group();
      rotor.position.y = 3.48;
      for (let i = 0; i < 3; i++) {
        const a = (i * Math.PI * 2) / 3;
        const arm = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.04, 0.04), metalMat);
        arm.position.set(Math.cos(a) * 0.28, 0, Math.sin(a) * 0.28);
        arm.rotation.y = -a;
        rotor.add(arm);
        const cup = new THREE.Mesh(new THREE.SphereGeometry(0.09, 8, 6), glowMat);
        cup.position.set(Math.cos(a) * 0.58, 0, Math.sin(a) * 0.58);
        rotor.add(cup);
      }
      g.add(rotor);
      animatedPart = rotor;
    } else {
      // High-gain communications relay station + skyward transmission beam
      const plinth = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 2.1, 0.45, 8), metalMat);
      plinth.position.y = 0.2;
      plinth.receiveShadow = true;
      g.add(plinth);

      const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.34, 4.4, 8), metalMat);
      tower.position.set(0, 2.4, -0.4);
      tower.castShadow = true;
      g.add(tower);

      // Smooth parabolic dish via LatheGeometry
      const dishPts = [];
      for (let i = 0; i <= 8; i++) {
        const t = i / 8;
        dishPts.push(new THREE.Vector2(t * 1.45, t * t * 0.48));
      }
      const dishGeo = new THREE.LatheGeometry(dishPts, 20);
      const dish = new THREE.Mesh(
        dishGeo,
        new THREE.MeshStandardMaterial({
          color: 0xe6edf5,
          roughness: 0.36,
          metalness: 0.28,
          side: THREE.DoubleSide,
        })
      );
      dish.position.set(0, 4.65, -0.4);
      dish.rotation.x = Math.PI * 0.32;
      dish.castShadow = true;
      g.add(dish);
      animatedPart = dish;

      const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.2, 12, 10), glowMat);
      emitter.position.set(0, 5.2, 0.15);
      g.add(emitter);

      // Tall subtle vertical relay beam (illuminated strongly on completion)
      beamMesh = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.42, 42, 12, 1, true),
        new THREE.MeshBasicMaterial({
          color: def.color,
          transparent: true,
          opacity: 0.12,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      beamMesh.position.set(0, 23, -0.4);
      g.add(beamMesh);
    }

    // Floating holographic checkpoint billboard sign
    const hexStr = "#" + def.color.toString(16).padStart(6, "0");
    const labelTex = createLabelTexture(`CP ${def.code}`, def.title.toUpperCase(), hexStr);
    disposableTextures.push(labelTex);
    const labelMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(3.4, 0.85),
      new THREE.MeshBasicMaterial({
        map: labelTex,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    labelMesh.position.y = def.id === "gamma" ? 6.6 : 4.55;
    g.add(labelMesh);

    scene.add(g);
    entries.push({
      ...def,
      group: g,
      zoneRing,
      ringMat,
      pulseRing,
      pulseMat,
      glowMat,
      animatedPart,
      beamMesh,
      labelMesh,
      status: "pending", // pending | active | scanning | complete
      scanProgress: 0,
      pulsePhase: 0,
    });
  });

  return { entries, textures: disposableTextures };
}

// ============================================================================
// 5. DETAILED 6-WHEELED ROCKER-BOGIE EXPLORATION ROVER
// ============================================================================

function buildRover(scene) {
  const root = new THREE.Group();
  const body = new THREE.Group();
  root.add(body);

  // Materials
  const whiteShell = new THREE.MeshStandardMaterial({ color: 0xedf3f7, roughness: 0.34, metalness: 0.2 });
  const darkMetal = new THREE.MeshStandardMaterial({ color: 0x455464, roughness: 0.44, metalness: 0.62 });
  const strutMetal = new THREE.MeshStandardMaterial({ color: 0xaab9c8, roughness: 0.34, metalness: 0.78 });
  const goldFoil = new THREE.MeshStandardMaterial({ color: 0xe0b24f, roughness: 0.3, metalness: 0.84 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x323d4a, roughness: 0.72, metalness: 0.32 });
  const lensMat = new THREE.MeshStandardMaterial({
    color: 0x0b1c2c,
    emissive: 0x2c6e8a,
    emissiveIntensity: 0.75,
    roughness: 0.12,
    metalness: 0.9,
  });
  const headlightMat = new THREE.MeshStandardMaterial({
    color: 0xfff5dc,
    emissive: 0xffebc2,
    emissiveIntensity: 1.8,
    roughness: 0.1,
  });
  const statusMat = new THREE.MeshStandardMaterial({
    color: COMMAND_COLORS.idle,
    emissive: COMMAND_COLORS.idle,
    emissiveIntensity: 1.5,
    roughness: 0.2,
  });

  // Main chassis belly pan (gold thermal foil wrapped lower hull)
  const belly = new THREE.Mesh(new THREE.BoxGeometry(1.36, 0.34, 2.02), goldFoil);
  belly.position.set(0, 0.86, 0);
  belly.castShadow = true;
  belly.receiveShadow = true;
  body.add(belly);

  // Upper composite electronics deck
  const deck = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.24, 2.16), whiteShell);
  deck.position.set(0, 1.12, 0.04);
  deck.castShadow = true;
  deck.receiveShadow = true;
  body.add(deck);

  // Front chamfered nose & bumper bar
  const nose = new THREE.Mesh(new THREE.BoxGeometry(1.38, 0.2, 0.36), darkMetal);
  nose.position.set(0, 0.98, -1.08);
  nose.rotation.x = 0.24;
  nose.castShadow = true;
  body.add(nose);

  // Side accent trim rails
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.09, 2.12), darkMetal);
    rail.position.set(side * 0.77, 1.07, 0.04);
    body.add(rail);

    const statusStrip = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.06, 0.88), statusMat);
    statusStrip.position.set(side * 0.79, 1.17, 0.02);
    body.add(statusStrip);
  }

  // Rear RTG nuclear power source (angled cylinder + cooling fins)
  const rtg = new THREE.Group();
  rtg.position.set(0, 1.24, 1.08);
  rtg.rotation.x = 0.45;
  const rtgCore = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.21, 0.72, 12), darkMetal);
  rtgCore.rotation.x = Math.PI / 2;
  rtgCore.castShadow = true;
  rtg.add(rtgCore);
  for (let i = 0; i < 6; i++) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.03, 0.62), whiteShell);
    fin.rotation.z = (i * Math.PI) / 3;
    rtg.add(fin);
  }
  body.add(rtg);

  // Top solar / radiator panel module
  const panel = new THREE.Mesh(new THREE.BoxGeometry(1.22, 0.05, 0.92), darkMetal);
  panel.position.set(0, 1.27, 0.28);
  panel.castShadow = true;
  body.add(panel);
  const cellMat = new THREE.MeshStandardMaterial({ color: 0x16314c, roughness: 0.28, metalness: 0.72 });
  const cell = new THREE.Mesh(new THREE.BoxGeometry(1.12, 0.02, 0.82), cellMat);
  cell.position.set(0, 1.305, 0.28);
  body.add(cell);

  // Front headlights
  for (const side of [-1, 1]) {
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.11, 0.12), darkMetal);
    housing.position.set(side * 0.44, 1.05, -1.16);
    body.add(housing);
    const bulb = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.07, 0.04), headlightMat);
    bulb.position.set(side * 0.44, 1.05, -1.22);
    body.add(bulb);
  }

  // Rear status / brake LED bar
  const brakeBar = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.08, 0.06), statusMat);
  brakeBar.position.set(0, 1.14, 1.14);
  body.add(brakeBar);

  // Real forward headlight pool (single lightweight SpotLight)
  const headLight = new THREE.SpotLight(0xffe9c4, 14, 22, Math.PI * 0.22, 0.65, 1.4);
  headLight.position.set(0, 1.25, -1.0);
  headLight.target.position.set(0, 0.15, -8.5);
  body.add(headLight);
  body.add(headLight.target);

  // High-gain parabolic comms dish
  const dishMount = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.07, 0.45, 8), strutMetal);
  dishMount.position.set(0.42, 1.45, 0.42);
  body.add(dishMount);
  const dishPts = [];
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    dishPts.push(new THREE.Vector2(t * 0.34, t * t * 0.14));
  }
  const dish = new THREE.Mesh(new THREE.LatheGeometry(dishPts, 16), whiteShell);
  dish.position.set(0.42, 1.66, 0.42);
  dish.rotation.x = -0.35;
  dish.rotation.z = -0.18;
  dish.castShadow = true;
  body.add(dish);

  // Whip antenna
  const whip = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.02, 1.15, 6), strutMetal);
  whip.position.set(-0.56, 1.8, 0.78);
  whip.rotation.x = 0.08;
  body.add(whip);

  // Articulated stereo camera mast
  const mastBase = new THREE.Group();
  mastBase.position.set(-0.34, 1.24, -0.68);
  body.add(mastBase);

  const mastPost = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.075, 0.88, 10), whiteShell);
  mastPost.position.y = 0.44;
  mastPost.castShadow = true;
  mastBase.add(mastPost);

  const head = new THREE.Group();
  head.position.y = 0.92;
  mastBase.add(head);

  const headBox = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.2, 0.26), whiteShell);
  headBox.castShadow = true;
  head.add(headBox);

  const visor = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.11, 0.06), darkMetal);
  visor.position.set(0, 0.0, -0.13);
  head.add(visor);

  for (const side of [-1, 1]) {
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.05, 12), lensMat);
    lens.rotation.x = Math.PI / 2;
    lens.position.set(side * 0.13, 0.0, -0.16);
    head.add(lens);
  }
  const laserEye = new THREE.Mesh(new THREE.SphereGeometry(0.045, 10, 8), statusMat);
  laserEye.position.set(0, 0.13, -0.02);
  head.add(laserEye);

  // Differential cross-bar on top deck
  const diffBar = new THREE.Mesh(new THREE.BoxGeometry(1.58, 0.06, 0.08), strutMetal);
  diffBar.position.set(0, 1.25, -0.15);
  body.add(diffBar);

  // Rocker-bogie suspension struts & 6 independently visible wheels
  const wheelZ = [-0.95, 0.0, 0.95];
  const wheels = [];
  const steerPivots = { front: [], rear: [] };

  const treadGeo = new THREE.BoxGeometry(0.28, 0.045, 0.055);
  const wheelCylGeo = new THREE.CylinderGeometry(WHEEL_RADIUS, WHEEL_RADIUS, 0.27, 18);
  wheelCylGeo.rotateZ(Math.PI / 2);
  const rimGeo = new THREE.CylinderGeometry(WHEEL_RADIUS * 0.62, WHEEL_RADIUS * 0.62, 0.29, 12);
  rimGeo.rotateZ(Math.PI / 2);
  const hubGeo = new THREE.CylinderGeometry(0.09, 0.09, 0.32, 10);
  hubGeo.rotateZ(Math.PI / 2);

  function addStrut(a, b) {
    const va = new THREE.Vector3(...a);
    const vb = new THREE.Vector3(...b);
    const len = va.distanceTo(vb);
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, len, 8), strutMetal);
    strut.position.copy(va).add(vb).multiplyScalar(0.5);
    strut.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
    strut.castShadow = true;
    body.add(strut);
  }

  for (const side of [-1, 1]) {
    const sx = side * 0.96;
    const pivot = [side * 0.72, 0.96, -0.12];
    const bogiePivot = [side * 0.88, 0.72, 0.45];

    // Rocker-bogie tubes connecting chassis to wheel knuckles
    addStrut(pivot, [sx, 0.56, -0.95]);
    addStrut(pivot, bogiePivot);
    addStrut(bogiePivot, [sx, 0.54, 0.0]);
    addStrut(bogiePivot, [sx, 0.54, 0.95]);

    wheelZ.forEach((z, idx) => {
      const steerGroup = new THREE.Group();
      steerGroup.position.set(sx, WHEEL_RADIUS, z);
      body.add(steerGroup);

      if (idx === 0) steerPivots.front.push(steerGroup);
      if (idx === 2) steerPivots.rear.push(steerGroup);

      const spinGroup = new THREE.Group();
      steerGroup.add(spinGroup);

      const tire = new THREE.Mesh(wheelCylGeo, tireMat);
      tire.castShadow = true;
      tire.receiveShadow = true;
      spinGroup.add(tire);

      const rim = new THREE.Mesh(rimGeo, strutMetal);
      spinGroup.add(rim);

      const hub = new THREE.Mesh(hubGeo, goldFoil);
      spinGroup.add(hub);

      // Grooved treads around tire
      for (let t = 0; t < 10; t++) {
        const angle = (t / 10) * Math.PI * 2;
        const cleat = new THREE.Mesh(treadGeo, darkMetal);
        cleat.position.set(0, Math.cos(angle) * WHEEL_RADIUS, Math.sin(angle) * WHEEL_RADIUS);
        cleat.rotation.x = angle;
        spinGroup.add(cleat);
      }

      wheels.push(spinGroup);
    });
  }

  // Subtle ground direction indicator ring under rover
  const underRingMat = new THREE.MeshBasicMaterial({
    color: COMMAND_COLORS.idle,
    transparent: true,
    opacity: 0.28,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const underRing = new THREE.Mesh(new THREE.RingGeometry(1.42, 1.54, 32), underRingMat);
  underRing.rotation.x = -Math.PI / 2;
  underRing.position.y = 0.05;
  root.add(underRing);

  scene.add(root);

  return {
    root,
    body,
    wheels,
    steerPivots,
    mastHead: head,
    statusMat,
    underRingMat,
    headLight,
  };
}

// ============================================================================
// 6. AMBIENT DUST, WHEEL PLUME & ROVER TRAIL
// ============================================================================

function buildParticles(scene) {
  const dustTex = createDustSpriteTexture();
  const rng = mulberry32(7711);

  // Ambient drifting dust motes
  const ambientCount = 200;
  const ambientPos = new Float32Array(ambientCount * 3);
  for (let i = 0; i < ambientCount; i++) {
    ambientPos[i * 3] = (rng() - 0.5) * 64;
    ambientPos[i * 3 + 1] = 0.4 + rng() * 9.0;
    ambientPos[i * 3 + 2] = (rng() - 0.5) * 64;
  }
  const ambientGeo = new THREE.BufferGeometry();
  ambientGeo.setAttribute("position", new THREE.BufferAttribute(ambientPos, 3));
  const ambientMat = new THREE.PointsMaterial({
    map: dustTex,
    size: 0.65,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  });
  const ambient = new THREE.Points(ambientGeo, ambientMat);
  scene.add(ambient);

  // Recycled wheel dust plume particles
  const plumeCount = 64;
  const plumePos = new Float32Array(plumeCount * 3);
  const plumeVel = new Float32Array(plumeCount * 3);
  const plumeLife = new Float32Array(plumeCount);
  for (let i = 0; i < plumeCount; i++) {
    plumePos[i * 3 + 1] = -50;
  }
  const plumeGeo = new THREE.BufferGeometry();
  plumeGeo.setAttribute("position", new THREE.BufferAttribute(plumePos, 3));
  const plumeMat = new THREE.PointsMaterial({
    map: dustTex,
    size: 1.15,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  const plume = new THREE.Points(plumeGeo, plumeMat);
  scene.add(plume);

  // Ground path trail dots
  const trailMax = 160;
  const trailGeo = new THREE.PlaneGeometry(0.28, 0.28);
  trailGeo.rotateX(-Math.PI / 2);
  const trailMat = new THREE.MeshBasicMaterial({
    color: 0x5ef0c6,
    transparent: true,
    opacity: 0.38,
    depthWrite: false,
  });
  const trailInst = new THREE.InstancedMesh(trailGeo, trailMat, trailMax);
  trailInst.count = 0;
  scene.add(trailInst);

  let plumeCursor = 0;
  let trailCursor = 0;
  let trailCount = 0;
  const lastTrailPos = new THREE.Vector3(999, 0, 999);
  const dummy = new THREE.Object3D();

  function spawnPlume(x, y, z, backX, backZ) {
    const i = plumeCursor;
    plumeCursor = (plumeCursor + 1) % plumeCount;
    plumePos[i * 3] = x + (Math.random() - 0.5) * 0.4;
    plumePos[i * 3 + 1] = y + 0.14;
    plumePos[i * 3 + 2] = z + (Math.random() - 0.5) * 0.4;
    plumeVel[i * 3] = backX * (0.8 + Math.random() * 1.1) + (Math.random() - 0.5) * 0.45;
    plumeVel[i * 3 + 1] = 0.55 + Math.random() * 0.65;
    plumeVel[i * 3 + 2] = backZ * (0.8 + Math.random() * 1.1) + (Math.random() - 0.5) * 0.45;
    plumeLife[i] = 1.0;
  }

  function addTrailPoint(x, z) {
    if (Math.hypot(x - lastTrailPos.x, z - lastTrailPos.z) < 0.85) return;
    lastTrailPos.set(x, 0, z);
    const y = terrainHeight(x, z) + 0.06;
    dummy.position.set(x, y, z);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    trailInst.setMatrixAt(trailCursor, dummy.matrix);
    trailCursor = (trailCursor + 1) % trailMax;
    trailCount = Math.min(trailMax, trailCount + 1);
    trailInst.count = trailCount;
    trailInst.instanceMatrix.needsUpdate = true;
  }

  function clearTrail() {
    trailCursor = 0;
    trailCount = 0;
    trailInst.count = 0;
    lastTrailPos.set(999, 0, 999);
  }

  let particleClock = 0;
  function update(dt, roverX, roverY, roverZ, yaw, speed) {
    particleClock += dt;
    // Drift ambient dust slowly around rover
    const ap = ambientGeo.attributes.position.array;
    for (let i = 0; i < ambientCount; i++) {
      let x = ap[i * 3] + dt * 0.9;
      let y = ap[i * 3 + 1] + Math.sin(particleClock * 0.5 + i) * dt * 0.12;
      let z = ap[i * 3 + 2] + dt * 0.35;
      if (x - roverX > 32) x -= 64;
      if (x - roverX < -32) x += 64;
      if (z - roverZ > 32) z -= 64;
      if (z - roverZ < -32) z += 64;
      ap[i * 3] = x;
      ap[i * 3 + 1] = y;
      ap[i * 3 + 2] = z;
    }
    ambientGeo.attributes.position.needsUpdate = true;

    // Emit wheel dust when moving
    if (Math.abs(speed) > 0.35 && Math.random() < Math.min(1, Math.abs(speed) * 0.25)) {
      const backX = Math.sin(yaw);
      const backZ = Math.cos(yaw);
      const rightX = Math.cos(yaw);
      const rightZ = -Math.sin(yaw);
      for (const s of [-1, 1]) {
        spawnPlume(
          roverX + backX * 0.95 + rightX * s * 0.95,
          roverY,
          roverZ + backZ * 0.95 + rightZ * s * 0.95,
          backX,
          backZ
        );
      }
    }

    // Integrate plume particles
    for (let i = 0; i < plumeCount; i++) {
      if (plumeLife[i] <= 0) continue;
      plumeLife[i] -= dt * 0.95;
      if (plumeLife[i] <= 0) {
        plumePos[i * 3 + 1] = -50;
      } else {
        plumePos[i * 3] += plumeVel[i * 3] * dt;
        plumePos[i * 3 + 1] += plumeVel[i * 3 + 1] * dt;
        plumePos[i * 3 + 2] += plumeVel[i * 3 + 2] * dt;
        plumeVel[i * 3] *= 0.96;
        plumeVel[i * 3 + 2] *= 0.96;
        plumeVel[i * 3 + 1] *= 0.94;
      }
    }
    plumeGeo.attributes.position.needsUpdate = true;
  }

  return { update, addTrailPoint, clearTrail, textures: [dustTex] };
}

// ============================================================================
// 7. MAIN WORLD CONTROLLER (PUBLIC API)
// ============================================================================

export function createWorld(canvas, callbacks = {}) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: "high-performance",
  });
  let quality = "high";
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x78594a);
  scene.fog = new THREE.FogExp2(0x886352, 0.0068);

  const camera = new THREE.PerspectiveCamera(52, 1, 0.2, 240);

  // Lighting rig (balanced warm key + strong cool rear fill so wheels/chassis stay crisp)
  const sunDir = new THREE.Vector3(-0.62, 0.34, -0.71).normalize();
  const sun = new THREE.DirectionalLight(0xffe1be, 2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.near = 2;
  sun.shadow.camera.far = 90;
  const sBound = 24;
  sun.shadow.camera.left = -sBound;
  sun.shadow.camera.right = sBound;
  sun.shadow.camera.top = sBound;
  sun.shadow.camera.bottom = -sBound;
  sun.shadow.bias = -0.0008;
  scene.add(sun);
  scene.add(sun.target);

  const hemi = new THREE.HemisphereLight(0xa3bfd9, 0x8f6246, 1.38);
  scene.add(hemi);

  const rim = new THREE.DirectionalLight(0xa9c9eb, 1.25);
  rim.position.set(10, 11, 24);
  scene.add(rim);

  // Build world modules
  const skyBundle = buildSkyAndPlanet(scene, sunDir);
  const terrainBundle = buildTerrain(scene);
  const { obstacles } = buildRocksAndObstacles(scene);
  const landing = buildLandingSite(scene);
  const checkpointBundle = buildCheckpoints(scene);
  const rover = buildRover(scene);
  const particles = buildParticles(scene);

  // Rover kinematic state
  const state = {
    x: 0,
    z: 0,
    yaw: 0, // 0 = facing -Z (North)
    pitch: 0,
    roll: 0,
    speed: 0,
    steerAngle: 0,
    wheelSpin: 0,
    movementLabel: "STANDBY",
    activeAction: null, // null | 0 | 1 | 2 | 3
    actionTimer: 0,
    actionDuration: 0,
    actionProgress: 0,
    actionDistance: 0,
    actionTurn: 0,
    actionSpeed: 1,
    actionPaused: false,
    remainingTurn: 0,
    targetSpeed: 0,
    targetSteer: 0,
    collisionWarning: "",
    collisionTimer: 0,
    totalDistance: 0,
    missionComplete: false,
    scanningCheckpoint: null,
    mastScanPhase: 0,
  };

  // Camera state
  let cameraMode = "follow"; // follow | cinematic | top | free
  const camPos = new THREE.Vector3(0, 2.85, 8.0);
  const camTarget = new THREE.Vector3(0, 1.4, -4.5);
  const orbit = {
    yaw: 0.45,
    pitch: 0.36,
    distance: 11.5,
    panX: 0,
    panZ: 0,
    dragging: false,
    panning: false,
    lastX: 0,
    lastY: 0,
  };

  // Pointer controls for orbit/zoom/pan
  function onPointerDown(e) {
    orbit.dragging = true;
    orbit.panning = e.button === 2 || e.shiftKey;
    orbit.lastX = e.clientX;
    orbit.lastY = e.clientY;
    canvas.setPointerCapture?.(e.pointerId);
  }
  function onPointerMove(e) {
    if (!orbit.dragging) return;
    const dx = e.clientX - orbit.lastX;
    const dy = e.clientY - orbit.lastY;
    orbit.lastX = e.clientX;
    orbit.lastY = e.clientY;
    if (cameraMode !== "free") {
      // Seamlessly inherit current camera angle when entering Free orbit by dragging
      const targetY = terrainHeight(state.x, state.z) + 1.05;
      const dxC = camPos.x - state.x;
      const dyC = camPos.y - targetY;
      const dzC = camPos.z - state.z;
      const horiz = Math.max(0.01, Math.hypot(dxC, dzC));
      orbit.yaw = Math.atan2(dxC, dzC);
      orbit.pitch = Math.max(0.08, Math.min(1.42, Math.atan2(dyC, horiz)));
      orbit.distance = Math.max(4.5, Math.min(54, Math.hypot(dxC, dyC, dzC)));
      orbit.panX = 0;
      orbit.panZ = 0;
      cameraMode = "free";
      callbacks.onCameraModeChange?.(cameraMode);
    }
    if (orbit.panning) {
      const panScale = orbit.distance * 0.0014;
      orbit.panX -= (Math.cos(orbit.yaw) * dx - Math.sin(orbit.yaw) * dy) * panScale;
      orbit.panZ -= (-Math.sin(orbit.yaw) * dx - Math.cos(orbit.yaw) * dy) * panScale;
    } else {
      orbit.yaw -= dx * 0.0065;
      orbit.pitch = Math.max(0.08, Math.min(1.42, orbit.pitch + dy * 0.0055));
    }
  }
  function onPointerUp(e) {
    orbit.dragging = false;
    orbit.panning = false;
    canvas.releasePointerCapture?.(e.pointerId);
  }
  function onWheel(e) {
    e.preventDefault();
    orbit.distance = Math.max(4.5, Math.min(54, orbit.distance + e.deltaY * 0.012));
  }
  function onContextMenu(e) {
    e.preventDefault();
  }

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("contextmenu", onContextMenu);

  // Resize handling
  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    const pr = renderer.getPixelRatio();
    const targetW = Math.floor(w * pr);
    const targetH = Math.floor(h * pr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      renderer.setSize(w, h, false);
    }
    camera.aspect = Math.max(0.2, w / Math.max(1, h));
    camera.updateProjectionMatrix();
  }
  resize();

  // Collision check against world boundary, hero rocks, and craters
  function resolveCollisions() {
    let hitLabel = "";
    const distFromOrigin = Math.hypot(state.x, state.z);
    if (distFromOrigin > WORLD_RADIUS) {
      const s = WORLD_RADIUS / distFromOrigin;
      state.x *= s;
      state.z *= s;
      state.speed *= 0.25;
      hitLabel = "Perimeter boundary reached";
    }
    for (let i = 0; i < obstacles.length; i++) {
      const ob = obstacles[i];
      const dx = state.x - ob.x;
      const dz = state.z - ob.z;
      const d = Math.hypot(dx, dz);
      const minD = ob.radius + ROVER_RADIUS;
      if (d < minD && d > 0.0001) {
        const push = minD - d;
        state.x += (dx / d) * push;
        state.z += (dz / d) * push;
        state.speed *= 0.3;
        hitLabel = `Obstacle deflected (${ob.label})`;
      }
    }
    if (hitLabel) {
      state.collisionWarning = hitLabel;
      state.collisionTimer = 2.0;
    }
  }

  // Align rover vertically and pitch/roll to terrain under its wheels
  function updateRoverPose(dt) {
    const fwdX = -Math.sin(state.yaw);
    const fwdZ = -Math.cos(state.yaw);
    const rightX = Math.cos(state.yaw);
    const rightZ = -Math.sin(state.yaw);

    const hF = terrainHeight(state.x + fwdX * 0.95, state.z + fwdZ * 0.95);
    const hB = terrainHeight(state.x - fwdX * 0.95, state.z - fwdZ * 0.95);
    const hR = terrainHeight(state.x + rightX * 0.95, state.z + rightZ * 0.95);
    const hL = terrainHeight(state.x - rightX * 0.95, state.z - rightZ * 0.95);
    const hC = terrainHeight(state.x, state.z);

    const targetY = (hF + hB + hR + hL + hC) / 5;
    const targetPitch = Math.atan2(hF - hB, 1.9);
    const lerp = Math.min(1, dt * 10);
    const targetRoll = Math.atan2(hR - hL, 1.9);
    state.pitch += (targetPitch - state.pitch) * lerp;
    state.roll += (targetRoll - state.roll) * lerp;

    rover.root.position.set(state.x, targetY, state.z);
    rover.root.rotation.order = "YXZ";
    rover.root.rotation.set(state.pitch, state.yaw, state.roll);

    // Subtle body bounce with terrain travel
    rover.body.position.y = Math.sin(state.wheelSpin * 2.2) * Math.min(0.018, Math.abs(state.speed) * 0.004);

    // Wheel spin & steering angles
    rover.wheels.forEach((w) => {
      w.rotation.x = -state.wheelSpin;
    });
    rover.steerPivots.front.forEach((p) => {
      p.rotation.y = state.steerAngle;
    });
    rover.steerPivots.rear.forEach((p) => {
      p.rotation.y = -state.steerAngle * 0.7;
    });

    // Camera mast scan animation
    if (state.scanningCheckpoint) {
      state.mastScanPhase += dt * 2.6;
      rover.mastHead.rotation.y = Math.sin(state.mastScanPhase) * 0.65;
      rover.mastHead.rotation.x = -0.18 + Math.cos(state.mastScanPhase * 0.7) * 0.08;
    } else {
      const targetLook = state.steerAngle * 0.8;
      rover.mastHead.rotation.y += (targetLook - rover.mastHead.rotation.y) * Math.min(1, dt * 6);
      rover.mastHead.rotation.x += (0 - rover.mastHead.rotation.x) * Math.min(1, dt * 6);
    }

    // Status LEDs color
    let col = COMMAND_COLORS.idle;
    if (state.missionComplete) col = COMMAND_COLORS.complete;
    else if (state.scanningCheckpoint) col = COMMAND_COLORS.scan;
    else if (state.activeAction === 2) col = COMMAND_COLORS.forward;
    else if (state.activeAction === 0 || state.activeAction === 1) col = COMMAND_COLORS.left;
    else if (state.activeAction === 3) col = COMMAND_COLORS.stop;

    rover.statusMat.color.setHex(col);
    rover.statusMat.emissive.setHex(col);
    rover.underRingMat.color.setHex(col);
  }

  const _cpWorldPos = new THREE.Vector3();
  function updateCheckpoints(dt, elapsed) {
    let nextActive = checkpointBundle.entries.find((c) => c.status !== "complete") || null;

    checkpointBundle.entries.forEach((cp) => {
      // Billboard faces camera horizontally (reuses vector to avoid per-frame GC)
      cp.labelMesh.getWorldPosition(_cpWorldPos);
      cp.labelMesh.lookAt(camera.position.x, _cpWorldPos.y, camera.position.z);

      const d = Math.hypot(state.x - cp.x, state.z - cp.z);

      if (cp.id === "alpha" && cp.animatedPart) {
        cp.animatedPart.rotation.y += dt * 1.1;
        cp.animatedPart.position.y = 1.18 + Math.sin(elapsed * 2.2) * 0.14;
      } else if (cp.id === "beta" && cp.animatedPart) {
        cp.animatedPart.rotation.y += dt * (cp.status === "scanning" ? 6.0 : 2.1);
      } else if (cp.id === "gamma" && cp.animatedPart) {
        cp.animatedPart.rotation.y = Math.sin(elapsed * 0.4) * 0.25;
      }

      if (cp.status === "complete") {
        cp.ringMat.opacity = 0.7;
        cp.pulseMat.opacity = 0.0;
        if (cp.beamMesh) {
          cp.beamMesh.material.opacity = 0.28 + Math.sin(elapsed * 3.0) * 0.1;
        }
        return;
      }

      const isNext = cp === nextActive;
      if (isNext) {
        // Promote the next pending checkpoint to "active" so its badge updates QUEUED -> NEXT
        if (cp.status === "pending") cp.status = "active";
        // Gentle guiding pulse on the next objective
        cp.pulsePhase = (cp.pulsePhase + dt * (cp.status === "scanning" ? 1.4 : 0.65)) % 1;
        const sc = 1 + cp.pulsePhase * (cp.radius - 0.5);
        cp.pulseRing.scale.set(sc, sc, 1);
        cp.pulseMat.opacity = (1 - cp.pulsePhase) * (cp.status === "scanning" ? 0.72 : 0.36);
        cp.ringMat.opacity = 0.6 + Math.sin(elapsed * 2.8) * 0.18;
      } else {
        cp.pulseMat.opacity = 0.0;
        cp.ringMat.opacity = 0.24;
      }

      // Trigger scan strictly when rover physically reaches checkpoint radius
      if (isNext && d <= cp.radius) {
        if (cp.status !== "scanning") {
          cp.status = "scanning";
          state.scanningCheckpoint = cp;
          callbacks.onCheckpointEvent?.("scanning", cp);
        }
        const scanRate = state.activeAction === 3 ? 0.95 : 0.55; // Tongue/Stop interacts faster
        cp.scanProgress = Math.min(1, cp.scanProgress + dt * scanRate);
        if (cp.scanProgress >= 1) {
          cp.status = "complete";
          state.scanningCheckpoint = null;
          callbacks.onCheckpointEvent?.("complete", cp);
          if (checkpointBundle.entries.every((e) => e.status === "complete")) {
            state.missionComplete = true;
            callbacks.onMissionComplete?.();
          }
        }
      } else if (cp.status === "scanning" && d > cp.radius + 0.5) {
        cp.status = "active";
        state.scanningCheckpoint = null;
      }
    });
  }

  function updateCamera(dt, elapsed) {
    const roverY = rover.root.position.y;
    const fwdX = -Math.sin(state.yaw);
    const fwdZ = -Math.cos(state.yaw);
    const desiredPos = new THREE.Vector3();
    const desiredTarget = new THREE.Vector3(state.x, roverY + 1.15, state.z);

    if (cameraMode === "follow") {
      const dist = 8.0;
      const height = 2.85;
      desiredPos.set(state.x - fwdX * dist, roverY + height, state.z - fwdZ * dist);
      desiredTarget.set(state.x + fwdX * 4.5, roverY + 1.4, state.z + fwdZ * 4.5);
    } else if (cameraMode === "cinematic") {
      const angle = elapsed * 0.14 + 0.85;
      desiredPos.set(
        state.x + Math.sin(angle) * 14.5,
        roverY + 4.8 + Math.sin(elapsed * 0.25) * 0.7,
        state.z + Math.cos(angle) * 14.5
      );
      desiredTarget.set(state.x, roverY + 1.2, state.z - 2.0);
    } else if (cameraMode === "top") {
      desiredPos.set(state.x, roverY + 34, state.z + 6.5);
      desiredTarget.set(state.x, roverY, state.z - 2.5);
    } else {
      // free orbit mode
      const cp = Math.cos(orbit.pitch);
      const sp = Math.sin(orbit.pitch);
      const tx = state.x + orbit.panX;
      const tz = state.z + orbit.panZ;
      desiredTarget.set(tx, terrainHeight(tx, tz) + 1.05, tz);
      desiredPos.set(
        tx + Math.sin(orbit.yaw) * cp * orbit.distance,
        desiredTarget.y + sp * orbit.distance,
        tz + Math.cos(orbit.yaw) * cp * orbit.distance
      );
    }

    // Never let camera sink beneath terrain
    const minCamY = terrainHeight(desiredPos.x, desiredPos.z) + 1.4;
    if (desiredPos.y < minCamY) desiredPos.y = minCamY;

    const k = Math.min(1, dt * 5.2);
    camPos.lerp(desiredPos, k);
    camTarget.lerp(desiredTarget, k);
    camera.position.copy(camPos);
    camera.lookAt(camTarget);
  }

  // Smooth raised-cosine S-curve: exact 0 -> 1 displacement with zero start/end velocity
  function smoothEase(u) {
    const c = Math.max(0, Math.min(1, u));
    return 0.5 - 0.5 * Math.cos(Math.PI * c);
  }

  let commandResolve = null;
  function resolveActiveCommand() {
    if (commandResolve) {
      const done = commandResolve;
      commandResolve = null;
      done();
    }
  }

  /**
   * Execute one genuine BCI command (0=Left, 1=Right, 2=Forward, 3=Stop).
   * Speed-invariant kinematics: identical travel distance and turn angle at every speed
   * (0.5x, 1x, 2x, Fast). Speed changes execution duration ONLY.
   * Returns a Promise that resolves once the rover has fully decelerated and stopped.
   */
  function issueCommand(actionId, speedMultiplier = 1) {
    resolveActiveCommand();
    state.activeAction = actionId;
    state.actionTimer = 0;
    state.actionProgress = 0;
    state.actionSpeed = Math.max(0.25, speedMultiplier);
    state.actionPaused = false;
    state.speed = 0;
    state.steerAngle = 0;

    if (actionId === 0) {
      // Left hand -> Exact +34° steering arc, 3.20 m travel at all speeds
      state.actionDuration = 1.75;
      state.actionTurn = (34 * Math.PI) / 180;
      state.actionDistance = 3.2;
      state.movementLabel = "STEERING LEFT";
    } else if (actionId === 1) {
      // Right hand -> Exact -34° steering arc, 3.20 m travel at all speeds
      state.actionDuration = 1.75;
      state.actionTurn = (-34 * Math.PI) / 180;
      state.actionDistance = 3.2;
      state.movementLabel = "STEERING RIGHT";
    } else if (actionId === 2) {
      // Both feet -> Exact 6.40 m forward burst at all speeds
      state.actionDuration = 2.1;
      state.actionTurn = 0;
      state.actionDistance = 6.4;
      state.movementLabel = "DRIVING FORWARD";
    } else if (actionId === 3) {
      // Tongue -> Safe brake / interact (0.0 m travel)
      state.actionDuration = 1.0;
      state.actionTurn = 0;
      state.actionDistance = 0;
      state.movementLabel = state.scanningCheckpoint ? "SCANNING" : "BRAKING / STOP";
    }

    return new Promise((resolve) => {
      commandResolve = resolve;
    });
  }

  function setCommandPaused(paused) {
    state.actionPaused = Boolean(paused);
  }

  function stopMotion() {
    state.activeAction = null;
    state.speed = 0;
    state.steerAngle = 0;
    state.targetSpeed = 0;
    state.targetSteer = 0;
    state.remainingTurn = 0;
    state.actionTimer = 0;
    state.actionProgress = 0;
    state.actionPaused = false;
    state.movementLabel = state.scanningCheckpoint ? "SCANNING" : "STANDBY";
    resolveActiveCommand();
  }

  function resetMission() {
    resolveActiveCommand();
    state.x = 0;
    state.z = 0;
    state.yaw = 0;
    state.speed = 0;
    state.steerAngle = 0;
    state.remainingTurn = 0;
    state.targetSpeed = 0;
    state.targetSteer = 0;
    state.activeAction = null;
    state.actionTimer = 0;
    state.actionProgress = 0;
    state.actionDistance = 0;
    state.actionTurn = 0;
    state.actionPaused = false;
    state.movementLabel = "STANDBY";
    state.collisionWarning = "";
    state.collisionTimer = 0;
    state.totalDistance = 0;
    state.missionComplete = false;
    state.scanningCheckpoint = null;
    orbit.panX = 0;
    orbit.panZ = 0;
    particles.clearTrail();
    checkpointBundle.entries.forEach((cp, idx) => {
      cp.status = idx === 0 ? "active" : "pending";
      cp.scanProgress = 0;
      if (cp.beamMesh) cp.beamMesh.material.opacity = 0.12;
    });
    updateRoverPose(1);
  }

  function setCameraMode(mode) {
    if (["follow", "cinematic", "top", "free"].includes(mode)) {
      cameraMode = mode;
      if (mode === "free") {
        orbit.panX = 0;
        orbit.panZ = 0;
      }
      callbacks.onCameraModeChange?.(mode);
    }
  }

  function resetCamera() {
    orbit.yaw = 0.45;
    orbit.pitch = 0.36;
    orbit.distance = 11.5;
    orbit.panX = 0;
    orbit.panZ = 0;
    setCameraMode("follow");
  }

  function setQuality(q) {
    quality = q === "balanced" ? "balanced" : "high";
    renderer.setPixelRatio(quality === "high" ? Math.min(window.devicePixelRatio || 1, 1.5) : 1.0);
    sun.castShadow = quality === "high";
    rover.headLight.visible = quality === "high";
    resize();
  }

  function getTelemetry() {
    const nextCp = checkpointBundle.entries.find((c) => c.status !== "complete") || null;
    const distToNext = nextCp ? Math.hypot(state.x - nextCp.x, state.z - nextCp.z) : 0;
    const completed = checkpointBundle.entries.filter((c) => c.status === "complete").length;
    const headingDeg = ((-state.yaw * 180) / Math.PI % 360 + 360) % 360;
    return {
      x: state.x,
      z: state.z,
      headingDeg,
      speed: state.speed,
      movementLabel: state.movementLabel,
      collisionWarning: state.collisionWarning,
      totalDistance: state.totalDistance,
      completedCount: completed,
      totalCheckpoints: checkpointBundle.entries.length,
      missionComplete: state.missionComplete,
      nextCheckpoint: nextCp
        ? {
            id: nextCp.id,
            code: nextCp.code,
            title: nextCp.title,
            distance: distToNext,
            status: nextCp.status,
            scanProgress: nextCp.scanProgress,
            surveyLog: nextCp.surveyLog,
          }
        : null,
      checkpoints: checkpointBundle.entries.map((c) => ({
        id: c.id,
        code: c.code,
        title: c.title,
        status: c.status,
        scanProgress: c.scanProgress,
      })),
      cameraMode,
    };
  }

  // Main per-frame update
  let elapsed = 0;
  function update(dt) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    elapsed += safeDt;

    if (state.collisionTimer > 0) {
      state.collisionTimer -= safeDt;
      if (state.collisionTimer <= 0) state.collisionWarning = "";
    }

    // Speed-invariant command kinematics using scaled virtual simulation time
    if (state.activeAction !== null && !state.actionPaused) {
      const simDt = safeDt * state.actionSpeed;
      const prevU = state.actionProgress;
      state.actionTimer = Math.min(state.actionDuration, state.actionTimer + simDt);
      const u = state.actionDuration > 0 ? state.actionTimer / state.actionDuration : 1;
      state.actionProgress = u;

      const dS = smoothEase(u) - smoothEase(prevU);
      const dTurn = state.actionTurn * dS;
      const dDist = state.actionDistance * dS;

      // Midpoint heading integration ensures identical final (x, z) arc across all frame rates & speeds
      const midYaw = state.yaw + dTurn * 0.5;
      state.yaw += dTurn;

      if (Math.abs(dDist) > 1e-6) {
        const preX = state.x;
        const preZ = state.z;
        state.x += -Math.sin(midYaw) * dDist;
        state.z += -Math.cos(midYaw) * dDist;
        resolveCollisions();
        const actualMove = Math.hypot(state.x - preX, state.z - preZ);
        state.wheelSpin += actualMove / WHEEL_RADIUS;
        state.totalDistance += actualMove;
        state.speed = simDt > 0 ? (actualMove / simDt) : 0;
        particles.addTrailPoint(state.x, state.z);
      } else {
        state.speed = 0;
      }

      // Smooth front/rear wheel visual steer returning cleanly to 0° at u = 1
      if (state.activeAction === 0) {
        state.steerAngle = Math.sin(Math.PI * u) * 0.44;
      } else if (state.activeAction === 1) {
        state.steerAngle = -Math.sin(Math.PI * u) * 0.44;
      } else {
        state.steerAngle = 0;
      }

      if (u >= 1) {
        // Guaranteed full stop before resolving command completion Promise (zero drift before cue reveal)
        state.activeAction = null;
        state.speed = 0;
        state.steerAngle = 0;
        state.targetSpeed = 0;
        state.targetSteer = 0;
        state.remainingTurn = 0;
        state.movementLabel = state.scanningCheckpoint ? "SCANNING" : "STANDBY";
        resolveActiveCommand();
      }
    } else if (state.activeAction === null) {
      state.speed = 0;
      state.steerAngle *= Math.max(0, 1 - safeDt * 10);
      state.movementLabel = state.scanningCheckpoint ? "SCANNING" : "STANDBY";
    }

    // Keep shadow frustum locked smoothly around rover
    sun.position.set(
      state.x + sunDir.x * 38,
      sunDir.y * 38,
      state.z + sunDir.z * 38
    );
    sun.target.position.set(state.x, terrainHeight(state.x, state.z), state.z);

    // Subtle landing beacon pulse
    landing.beaconMat.emissiveIntensity = 1.0 + Math.sin(elapsed * 3.2) * 0.55;

    updateRoverPose(safeDt);
    updateCheckpoints(safeDt, elapsed);
    particles.update(safeDt, state.x, rover.root.position.y, state.z, state.yaw, state.speed);
    updateCamera(safeDt, elapsed);

    renderer.render(scene, camera);
  }

  function dispose() {
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", onPointerUp);
    canvas.removeEventListener("pointercancel", onPointerUp);
    canvas.removeEventListener("wheel", onWheel);
    canvas.removeEventListener("contextmenu", onContextMenu);

    const allTex = [
      ...skyBundle.textures,
      ...terrainBundle.textures,
      ...checkpointBundle.textures,
      ...particles.textures,
    ];
    allTex.forEach((t) => t.dispose());
    renderer.dispose();
  }

  // Initialize first frame and activate Checkpoint Alpha immediately
  checkpointBundle.entries.forEach((cp, idx) => {
    cp.status = idx === 0 ? "active" : "pending";
  });
  updateRoverPose(1);
  updateCamera(1, 0);
  renderer.render(scene, camera);

  return {
    update,
    resize,
    issueCommand,
    setCommandPaused,
    stopMotion,
    resetMission,
    setCameraMode,
    resetCamera,
    setQuality,
    getTelemetry,
    dispose,
  };
}
