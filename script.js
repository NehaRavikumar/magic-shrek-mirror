// Tweakable constants.
const MAX_TILT_DEG = 12;
const EASE = 0.08;
const MESH_SUBDIVS = 200;
const DEPTH_STRENGTH = 0.22;

const mirrorEl = document.getElementById("mirror");
const loadingEl = document.getElementById("loading");
const captureUIEl = document.getElementById("captureUI");
const webcamEl = document.getElementById("webcam");
const captureBtnEl = document.getElementById("captureBtn");
const ovalMaskEl = document.getElementById("ovalMask");
const canvasEl = document.getElementById("mirrorCanvas");

const pointer = {
  targetX: 0,
  targetY: 0,
  currentX: 0,
  currentY: 0,
};

let renderer;
let scene;
let camera;
let mesh;
let webcamStream;

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function showLoading(message) {
  loadingEl.textContent = message;
  loadingEl.classList.remove("is-hidden");
}

function hideLoading() {
  loadingEl.classList.add("is-hidden");
}

function stopWebcam() {
  if (!webcamStream) return;
  webcamStream.getTracks().forEach((track) => track.stop());
  webcamStream = null;
}

async function setupDepthBackend() {
  try {
    await tf.setBackend("webgl");
  } catch (_err) {
    await tf.setBackend("cpu");
  }
  await tf.ready();
}

async function buildDepthArray(imageSource) {
  const model = depthEstimation.SupportedModels.ARPortraitDepth;
  const estimator = await depthEstimation.createEstimator(model);

  const depthMap = await estimator.estimateDepth(imageSource, {
    minDepth: 0,
    maxDepth: 1,
  });

  let raw;
  if (depthMap && typeof depthMap.toArray === "function") {
    raw = await depthMap.toArray();
  } else if (depthMap && typeof depthMap.toTensor === "function") {
    raw = await depthMap.toTensor().array();
  } else {
    throw new Error("Depth output format unsupported.");
  }

  if (!Array.isArray(raw) || !Array.isArray(raw[0])) {
    throw new Error("Depth map shape unsupported.");
  }

  const height = raw.length;
  const width = raw[0].length;

  const getValue = (x, y) => {
    const cell = raw[y][x];
    if (Array.isArray(cell)) return Number(cell[0] ?? 0);
    return Number(cell);
  };

  let min = Infinity;
  let max = -Infinity;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const value = getValue(x, y);
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }

  const range = Math.max(max - min, 1e-6);
  const normalized = new Array(height);
  for (let y = 0; y < height; y += 1) {
    normalized[y] = new Float32Array(width);
    for (let x = 0; x < width; x += 1) {
      normalized[y][x] = (getValue(x, y) - min) / range;
    }
  }

  if (typeof estimator.dispose === "function") {
    estimator.dispose();
  }

  return { depth: normalized, width, height };
}

function sampleDepth(depthData, u, v) {
  const x = clamp(Math.round(u * (depthData.width - 1)), 0, depthData.width - 1);
  const y = clamp(Math.round((1 - v) * (depthData.height - 1)), 0, depthData.height - 1);
  return depthData.depth[y][x];
}

function createMesh(textureSource, depthData, aspectRatio) {
  if (mesh) {
    scene.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
  }

  const texture = new THREE.Texture(textureSource);
  texture.needsUpdate = true;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;

  const planeWidth = 2;
  const planeHeight = planeWidth / Math.max(aspectRatio, 0.1);
  const geometry = new THREE.PlaneGeometry(planeWidth, planeHeight, MESH_SUBDIVS, MESH_SUBDIVS);
  const positions = geometry.attributes.position;
  const uvs = geometry.attributes.uv;

  for (let i = 0; i < positions.count; i += 1) {
    const u = uvs.getX(i);
    const v = uvs.getY(i);
    const depth = sampleDepth(depthData, u, v);
    const centered = (depth - 0.5) * 2;
    positions.setZ(i, centered * DEPTH_STRENGTH);
  }

  positions.needsUpdate = true;
  geometry.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({
    map: texture,
    roughness: 0.9,
    metalness: 0.0,
  });

  mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);
}

function capturePortraitFrame(videoEl) {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) {
    throw new Error("Webcam frame not ready.");
  }

  const maskW = Math.max(ovalMaskEl.clientWidth, 1);
  const maskH = Math.max(ovalMaskEl.clientHeight, 1);
  const targetAspect = maskW / maskH;

  const targetW = 720;
  const targetH = Math.round(targetW / targetAspect);

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d", { alpha: false });

  const srcAspect = vw / vh;
  let sx = 0;
  let sy = 0;
  let sw = vw;
  let sh = vh;

  if (srcAspect > targetAspect) {
    sw = vh * targetAspect;
    sx = (vw - sw) * 0.5;
  } else {
    sh = vw / targetAspect;
    sy = (vh - sh) * 0.5;
  }

  // Mirror preview feels natural for webcam capture.
  ctx.save();
  ctx.translate(targetW, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, targetW, targetH);
  ctx.restore();

  return canvas;
}

function onPointerMove(event) {
  const rect = mirrorEl.getBoundingClientRect();
  const nx = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
  const ny = ((event.clientY - rect.top) / rect.height - 0.5) * 2;

  pointer.targetY = clamp(nx * MAX_TILT_DEG, -MAX_TILT_DEG, MAX_TILT_DEG);
  pointer.targetX = clamp(-ny * MAX_TILT_DEG, -MAX_TILT_DEG, MAX_TILT_DEG);
}

function onPointerLeave() {
  pointer.targetX = 0;
  pointer.targetY = 0;
}

function resizeRendererToDisplaySize() {
  if (!renderer || !camera) return;

  const width = Math.max(ovalMaskEl.clientWidth, 2);
  const height = Math.max(ovalMaskEl.clientHeight, 2);

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height, false);

  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

function animate() {
  pointer.currentX = lerp(pointer.currentX, pointer.targetX, EASE);
  pointer.currentY = lerp(pointer.currentY, pointer.targetY, EASE);

  if (mesh) {
    mesh.rotation.x = THREE.MathUtils.degToRad(pointer.currentX);
    mesh.rotation.y = THREE.MathUtils.degToRad(pointer.currentY);
  }

  resizeRendererToDisplaySize();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

async function initThree() {
  renderer = new THREE.WebGLRenderer({
    canvas: canvasEl,
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });

  scene = new THREE.Scene();

  camera = new THREE.PerspectiveCamera(36, 1, 0.01, 20);
  camera.position.set(0, 0, 3.6);

  const ambient = new THREE.AmbientLight(0xffffff, 0.65);
  scene.add(ambient);

  const key = new THREE.DirectionalLight(0xffffff, 0.7);
  key.position.set(0.6, 0.5, 1.8);
  scene.add(key);

  requestAnimationFrame(animate);
}

async function startWebcamPreview() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("This browser does not support webcam access.");
  }

  webcamStream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
    audio: false,
  });

  webcamEl.srcObject = webcamStream;
  await webcamEl.play();
}

async function handleCapture() {
  captureBtnEl.disabled = true;
  showLoading("Generating mirror...");

  try {
    const capturedCanvas = capturePortraitFrame(webcamEl);
    const depthData = await buildDepthArray(capturedCanvas);
    const aspect = capturedCanvas.width / capturedCanvas.height;
    createMesh(capturedCanvas, depthData, aspect);

    stopWebcam();
    captureUIEl.classList.add("is-hidden");
    mirrorEl.classList.add("is-ready");
    hideLoading();
  } catch (error) {
    const message = error && error.message ? error.message : "Unknown error";
    showLoading(`Unable to generate depth mirror: ${message}`);
    console.error(error);
    captureBtnEl.disabled = false;
  }
}

async function init() {
  try {
    showLoading("Preparing camera...");
    await setupDepthBackend();
    await initThree();
    await startWebcamPreview();
    hideLoading();

    captureBtnEl.addEventListener("click", handleCapture);
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerleave", onPointerLeave);
    window.addEventListener("blur", onPointerLeave);
    window.addEventListener("resize", resizeRendererToDisplaySize);
  } catch (error) {
    const message = error && error.message ? error.message : "Unknown error";
    showLoading(`Camera setup failed: ${message}`);
    console.error(error);
  }
}

window.addEventListener("beforeunload", stopWebcam);

init();
