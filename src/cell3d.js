import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { GTAOPass } from "three/examples/jsm/postprocessing/GTAOPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { Pass } from "three/examples/jsm/postprocessing/Pass.js";
import { P } from "./palette.js";
import { buildDetails } from "./detail3d.js";
import { placeInstances } from "./organelles.js";
import { clay, glassSkin } from "./clay.js";
import { buildNucleusBowl } from "./nucleusbowl.js";
import { GeneDots, placeText } from "./genedots.js";
import { compShort, CHROM_LEN, genomeSummary } from "./locations.js";
import { LAYOUT, membraneGeometry, nucleusGeometry, nucleusBowlGeometry, chromosomeStrands, erGeometry, tubeGeometry, golgiGeometry, mitoGeometry, vesicleSpots } from "./cellmodel.js";

// ?px=0.4 renders at a fraction of the screen resolution. Used by the browser tests, which run on a software GL driver.
const PX = Math.min(2, Math.max(0, parseFloat(new URLSearchParams(location.search).get("px")) || 0));

// The Predict page follows the system theme in CSS; the cell's studio backdrop follows it too, so the canvas
// never sits as a bright square on a dark page. Other pages keep the light studio.
const LIGHT_STAGE_BG = new THREE.Color().setRGB(1.1153 / 0.92, 1.1153 / 0.92, 1.1153 / 0.92, THREE.LinearSRGBColorSpace);
const DARK_STAGE_BG = new THREE.Color().setRGB(0.015, 0.016, 0.019, THREE.LinearSRGBColorSpace);
const DARK_LENS_BG = new THREE.Color().setRGB(0.02, 0.022, 0.026, THREE.LinearSRGBColorSpace);
const LIGHT_LENS_BG = new THREE.Color().setRGB(1.22, 1.22, 1.24, THREE.LinearSRGBColorSpace);
const prefersDark = () => document.body?.dataset.page === "app" && !!window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches;

// A solid, cut-open 3D cell in a light studio. One accent colour (coral) marks the thing that is changing:
// the markers on the membrane and the genes that switch on. Everything else is a calm, saturated palette.

const TAU = Math.PI * 2;
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
const wobJS = (x, y, z, t) => Math.sin(x * 3.1 + t * 0.8) * Math.sin(y * 2.7 - t * 0.6) * Math.sin(z * 3.3 + t * 0.7);

const ACCENT = new THREE.Color(P.accent);
const DNA = new THREE.Color(P.dna);
const DOWN = new THREE.Color("#1F8A7A"), MUTED = new THREE.Color("#9AA3B2");
const POKE_COL = { drug: "#FFC93C", cytokine: "#2FB5A0", clinical: "#0F8F7E" };

// Views: how much of the cell is cut away, which layers show, how close the camera sits.
// distance that frames each dissected part at about two thirds of the stage
const FOCUS_DIST = { mito: 5.6, er: 6.2, golgi: 6.0, lyso: 4.8, nucleus: 5.2, dna: 6.6, membrane: 5.4 };
const NUC_CUT = 0.3; // how far up the nucleus the cut is, as a share of its radius
const SICK = new THREE.Color("#BDB3AE");
const FOCUS_POLAR = { nucleus: 0.95, mito: 0.7, er: 0.8, golgi: 0.8, lyso: 0.9, dna: 1.2, membrane: 1.0 };
const PIN_COLOR = { mito: P.mito, er: P.er, golgi: P.golgi, lyso: P.lyso, nucleus: P.nucleus, dna: P.dna, membrane: "#8FB0D8" };
const VIEWS = {
  whole: { cut: 1.4, open: 0, polar: 0.66, op: { membrane: 1, cytoplasm: 1, nucleus: 1, genes: 1, detail: 0 }, dist: 5.6 },
  cut: { cut: 1.4, open: 1, polar: 0.84, op: { membrane: 1, cytoplasm: 1, nucleus: 1, genes: 1, detail: 0 }, dist: 5.4 },
  dna: { cut: 1.4, open: 1, polar: 0.8, op: { membrane: 0.1, cytoplasm: 0.16, nucleus: 1, genes: 1, detail: 0 }, dist: 3.4 },
  focus: { cut: -0.1, open: 0, op: { membrane: 0, cytoplasm: 0, nucleus: 0, genes: 0, detail: 1 }, dist: 5.2 },
};

function noiseTexture(size, dots, seed) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d");
  g.fillStyle = "rgb(128,128,128)"; g.fillRect(0, 0, size, size);
  const r = rng(seed);
  for (let i = 0; i < dots; i++) {
    const x = r() * size, y = r() * size, rad = 2 + r() * 10, v = r() < 0.5 ? 40 : 220;
    const gr = g.createRadialGradient(x, y, 0, x, y, rad);
    gr.addColorStop(0, `rgba(${v},${v},${v},0.5)`); gr.addColorStop(1, `rgba(${v},${v},${v},0)`);
    g.fillStyle = gr; g.beginPath(); g.arc(x, y, rad, 0, TAU); g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
function stripeTexture() {
  const c = document.createElement("canvas");
  c.width = 64; c.height = 256;
  const g = c.getContext("2d");
  g.fillStyle = "#808080"; g.fillRect(0, 0, 64, 256);
  for (let y = 8; y < 256; y += 28) {
    const gr = g.createLinearGradient(0, y, 0, y + 14);
    gr.addColorStop(0, "#202020"); gr.addColorStop(0.5, "#e8e8e8"); gr.addColorStop(1, "#202020");
    g.fillStyle = gr; g.fillRect(0, y, 64, 14);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
function dotTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 32;
  const g = c.getContext("2d");
  const gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.7, "rgba(255,255,255,0.9)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
}
function bgTexture() {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 512;
  const g = c.getContext("2d");
  const gr = g.createRadialGradient(256, 240, 20, 256, 256, 380);
  gr.addColorStop(0, "#FAFCFF"); gr.addColorStop(0.55, "#EEF4FD"); gr.addColorStop(1, "#DCE7F8");
  g.fillStyle = gr; g.fillRect(0, 0, 512, 512);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
function shadowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  gr.addColorStop(0, "rgba(60,66,78,0.30)"); gr.addColorStop(0.5, "rgba(60,66,78,0.10)"); gr.addColorStop(1, "rgba(60,66,78,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}

// A bright studio for the surfaces to catch: a big top softbox, two side strips and a warm kicker (the teardown recipe).
function studioEnvironment(renderer) {
  const env = new THREE.Scene();
  env.background = new THREE.Color("#E6E8EC");
  const box = (w, h, pos, k, tint = "#FFFFFF") => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(tint).multiplyScalar(k), side: THREE.DoubleSide }));
    m.position.copy(pos); m.lookAt(0, 0, 0); env.add(m);
  };
  box(12, 12, new THREE.Vector3(0, 14, 2), 2.6);
  box(3, 14, new THREE.Vector3(-12, 4, 6), 3.2);
  box(3, 14, new THREE.Vector3(12, 4, -4), 2.0, "#EAF1FF");
  box(18, 2, new THREE.Vector3(0, 2, 14), 1.5, "#F2F7FF");
  const g = new THREE.Mesh(new THREE.CircleGeometry(40, 32), new THREE.MeshBasicMaterial({ color: "#D6D8DC", side: THREE.DoubleSide }));
  g.rotation.x = -Math.PI / 2; g.position.y = -2; env.add(g);
  const pm = new THREE.PMREMGenerator(renderer);
  const tex = pm.fromScene(env, 0.02).texture;
  pm.dispose();
  return tex;
}
class Toggle extends Pass {
  constructor(fn) { super(); this.needsSwap = false; this.fn = fn; }
  render() { this.fn(); }
}

export class CellScene {
  constructor(canvas, pinsEl, opts = {}) {
    this.canvas = canvas;
    this.pinsEl = pinsEl;
    this.onPick = opts.onPick || (() => {});
    this.onInteract = opts.onInteract || (() => {});
    this.onGeneDot = opts.onGeneDot || null;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
    this.pr = PX || Math.min(window.devicePixelRatio || 1, 1.5);
    this.renderer.setPixelRatio(this.pr);
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 0.92;
    // No real-time shadows: they cost more than everything else in the frame together, and the design's shade is faint. Ambient occlusion
    // darkens the folds and crevices, and a soft pool of shade under the cell stands in for the cast shadow.
    this.renderer.shadowMap.enabled = false;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.localClippingEnabled = true;

    this.scene = new THREE.Scene();
    // the page is #F3F3F3 (or the dark workspace); this is the linear value that comes out as exactly that after the neutral tone mapping
    this.bgTex = (prefersDark() ? DARK_STAGE_BG : LIGHT_STAGE_BG).clone();
    this.scene.background = this.bgTex;
    this.scene.environment = studioEnvironment(this.renderer);
    this.scene.environmentIntensity = 0.42;
    // follow the system setting live, without a reload
    this.themeQuery = window.matchMedia ? matchMedia("(prefers-color-scheme: dark)") : null;
    this.themeQuery?.addEventListener?.("change", () => {
      this.bgTex = (prefersDark() ? DARK_STAGE_BG : LIGHT_STAGE_BG).clone();
      if (this.scene.background) this.scene.background = this.bgTex;
      if (this.lens?.scenes) {
        for (const S of Object.values(this.lens.scenes)) S.background = (prefersDark() ? DARK_LENS_BG : LIGHT_LENS_BG).clone();
        this.lens.drawn = false;
      }
      this.wake();
    });

    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
    this.camera.position.setFromSphericalCoords(VIEWS.whole.dist, VIEWS.whole.polar, 0.12);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false; this.controls.minDistance = 1.6; this.controls.maxDistance = 9;
    this.swayT = 0; this.swayUntil = 0; this.onDemand = false; this.wakeFrames = 3; this.lastSig = "";
    this.sway = true; // until the visitor touches it, the cell turns gently back and forth so the cut stays in view
    this.controls.addEventListener("start", () => { this.sway = false; this.userMoved = true; this.wake(); this.onInteract(); });
    // (not "change": the slow turn itself makes the controls report a change every frame, which would keep it awake for ever)

    // the key light shines in through the cut-away corner, so the inside is lit and the organelles cast shadows
    // a large soft key from above left, as in the renders: shadows fall to the right and back, short and soft
    const key = new THREE.DirectionalLight("#FFFFFF", 3.0); key.position.set(-2.0, 4.6, 2.2);
    key.castShadow = false;
    Object.assign(key.shadow.camera, { left: -1.3, right: 1.3, top: 1.3, bottom: -1.3, near: 1, far: 10 });
    key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 4; key.shadow.blurSamples = 12;
    key.shadow.bias = -0.0005; key.shadow.normalBias = 0.006;
    key.shadow.intensity = 0.18; // the renders have only a faint, soft shade under each part
    this.key = key;
    const rim = new THREE.DirectionalLight("#EAF1FF", 0.45); rim.position.set(4, 2, -5);
    this.scene.add(key, rim, new THREE.HemisphereLight("#FFFFFF", "#BFC5D2", 0.22));

    this.uniforms = { uTime: { value: 0 }, uAmp: { value: 0.03 } };
    this.time = 0;
    this.view = "cut";
    this.layerOpacity = { membrane: 1, cytoplasm: 1, nucleus: 1, genes: 1, detail: 0 };
    this.fadeables = { membrane: [], cytoplasm: [], nucleus: [], genes: [], detail: [] };
    this.pickables = [];
    this.pins = [];
    this.cutCur = VIEWS.cut.cut;
    // Clip an octant: a fragment is cut when x, y and z are all above the plane constant.
    this.clip = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), this.cutCur), new THREE.Plane(new THREE.Vector3(0, -1, 0), this.cutCur), new THREE.Plane(new THREE.Vector3(0, 0, -1), this.cutCur)];
    this.T = { marker: 0.3, attach: 0, health: 1 };
    this.C = { marker: 0.3, attach: 0, health: 1 };
    this.size = { cur: 1, target: 1 };
    this.nucRatio = { cur: 0.42, target: 0.42 };
    this.style = {};
    this.hl = { part: null, t0: 0 };
    this.glow = { strands: [], level: 0 };
    this.camTween = null;

    this.cell = new THREE.Group();
    this.scene.add(this.cell);
    this.buildShells();
    this.buildMarkers();
    this.buildCytoplasm();
    this.buildNucleus();
    this.buildTCells();
    this.buildPoke();
    this.buildShadow();
    this.buildDots();
    this.buildPins();
    this.setStyle({ tint: "#9DD2C5", deep: "#4A9A89", cyto: "#E3E0F6", nucleus: 0.42, size: 1 });
    this.bindPicking();
    this.finishRender();

    this.clock = new THREE.Clock();
    this.running = true;
    this.loop = this.loop.bind(this);
    this.resize();
    requestAnimationFrame(this.loop);
  }

  // ---------- render pipeline: multisampled target, ambient occlusion, then tone-mapped output ----------
  finishRender() {
    this.cell.traverse((o) => {
      if (!o.isMesh) return;
      o.receiveShadow = true;
      const lit = o.material && !o.material.isMeshBasicMaterial;
      o.castShadow = lit && o !== this.heads && o !== this.stalks && !o.userData.noCast && (o.userData.casts || !o.material.userData.layer || o.material.userData.layer === "cytoplasm" || o.material.userData.layer === "nucleus");
    });
    this.heads.castShadow = this.stalks.castShadow = false;
    this.tcellGroup.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    this.strands.forEach((st) => { st.hm.castShadow = false; });

    const w = this.canvas.clientWidth || 800, h = this.canvas.clientHeight || 600;
    this.rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(this.renderer, this.rt);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.gtao = new GTAOPass(this.scene, this.camera, w, h);
    this.gtao.output = GTAOPass.OUTPUT.Default;
    this.gtao.blendIntensity = 0.62; // soft shading in the folds keeps the form now that there are no cast shadows
    this.gtao.updateGtaoMaterial({ radius: 0.22, distanceExponent: 1.4, thickness: 1.0, scale: 1.8, samples: 10, distanceFallOff: 1.0, screenSpaceRadius: false });
    this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 12 });
    const gtaoSetSize = this.gtao.setSize.bind(this.gtao);
    this.gtao.setSize = (w, h) => gtaoSetSize(Math.max(2, Math.round(w * 0.6)), Math.max(2, Math.round(h * 0.6)));
    this.gtao.setSize(w, h);
    // the cut-away corner has to be cut in the AO pass too, or it comes back as a pale ghost
    this.gtao.normalMaterial.clippingPlanes = this.clip; this.gtao.normalMaterial.clipIntersection = true;
    this.gtao.normalMaterial.needsUpdate = true;
    const skipAO = (on) => {
      this.shadow.visible = on && this.renderer.shadowMap.enabled;
      // a texture background is drawn as a plane that the clip planes would cut and the AO pass would read as geometry
      this.scene.background = on ? this.bgTex : null;
      if (!this.layerObjs) {
        this.layerObjs = [];
        this.cell.traverse((o) => { if (o.isMesh && o.material?.userData?.layer) this.layerObjs.push(o); });
        this.layerObjs.push(...this.caps);
      }
      for (const o of this.layerObjs) {
        const u = o.material.userData, l = u.layer;
        // the glass skin and faded layers are not geometry for ambient occlusion; afterwards each goes back to how it was
        if (!on) { o.userData.vis = o.visible; if ((l === "membrane" && u.part !== "marker") || this.layerOpacity[l] < 0.5) o.visible = false; }
        else if (o.userData.vis !== undefined) o.visible = o.userData.vis;
      }
    };
    this.composer.addPass(new Toggle(() => skipAO(false)));
    this.composer.addPass(this.gtao);
    this.composer.addPass(new Toggle(() => skipAO(true)));
    this.composer.addPass(new OutputPass());
    this.q = { level: 3, locked: /[?&]q=/.test(location.search), slow: 0 };
    if (/[?&]q=lo/.test(location.search)) this.setQuality(1);
    else if (/[?&]q=mid/.test(location.search)) this.setQuality(2);
  }
  // 3 = everything (ambient occlusion, 4x multisampling, up to 1.5x pixels), 2 = lighter (2x multisampling, up to 1.25x pixels), 1 = lightest (no occlusion, no multisampling, 1x)
  setQuality(level) {
    if (this.q.level === level && this.q.applied) return;
    this.q.level = level; this.q.applied = true;
    this.gtao.enabled = level >= 2;
    this.shadow.visible = true;
    const ms = level >= 3 ? 4 : level === 2 ? 2 : 0;
    this.rt.samples = ms; this.rt.dispose();
    for (const t of [this.composer.renderTarget1, this.composer.renderTarget2]) { t.samples = ms; t.dispose(); }
    this.pr = PX || Math.min(window.devicePixelRatio || 1, level >= 3 ? 1.5 : level === 2 ? 1.25 : 1);
    this.scene.traverse((o) => { if (o.material) { (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.needsUpdate = true; }); } });
    this.resize();
  }
  watchSpeed(dt) {
    if (this.q.locked || this.q.level <= 1 || dt > 0.25) return; // a very long frame means a hidden or throttled tab, not a slow GPU
    this.q.slow = dt > 0.042 ? this.q.slow + 1 : Math.max(0, this.q.slow - 2);
    if (this.q.slow > 70) { this.q.slow = 0; this.setQuality(this.q.level - 1); }
  }

  register(layer, mat, opts = {}) {
    mat.clippingPlanes = this.clip;
    mat.clipIntersection = true;
    mat.clipShadows = true;
    mat.userData.layer = layer;
    mat.userData.base = { opacity: mat.opacity ?? 1 };
    mat.userData.noDepth = !!opts.noDepth;
    mat.userData.part = opts.part || null;
    mat.userData.emi0 = mat.emissiveIntensity ?? 0;
    mat.userData.emiCol0 = mat.emissive ? mat.emissive.clone() : null;
    this.fadeables[layer].push(mat);
    return mat;
  }
  pick(mesh, part) { mesh.userData.part = part; this.pickables.push(mesh); return mesh; }

  patchWobble(mat, k = 1, rim = 0) {
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uTime = this.uniforms.uTime; sh.uniforms.uAmp = this.uniforms.uAmp;
      sh.vertexShader = `uniform float uTime; uniform float uAmp;
float wob(vec3 p, float t){ return sin(p.x*3.1+t*0.8)*sin(p.y*2.7-t*0.6)*sin(p.z*3.3+t*0.7); }\n` +
        sh.vertexShader.replace("#include <begin_vertex>", `#include <begin_vertex>\ntransformed += normal * wob(position, uTime) * uAmp * ${k.toFixed(2)};`);
      if (rim > 0) {
        // a soft light edge where the surface turns away: it separates the cell from the backdrop
        sh.fragmentShader = sh.fragmentShader.replace("#include <opaque_fragment>",
          `float fr = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewPosition))), 2.8) * clamp(opacity / ${(mat.userData.base?.opacity || 0.1).toFixed(3)}, 0.0, 1.0);\ndiffuseColor.a = clamp(diffuseColor.a + fr * ${(rim * 0.8).toFixed(2)}, 0.0, 1.0);\noutgoingLight += vec3(0.80, 0.90, 1.0) * fr * ${rim.toFixed(2)};\n#include <opaque_fragment>`);
      }
    };
  }
  // the shadow pass needs the same wobble, or the shadows drift off the surface
  wobbleDepth(k) {
    const d = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
    d.clippingPlanes = this.clip; d.clipIntersection = true;
    d.onBeforeCompile = (sh) => {
      sh.uniforms.uTime = this.uniforms.uTime; sh.uniforms.uAmp = this.uniforms.uAmp;
      sh.vertexShader = `uniform float uTime; uniform float uAmp;
float wob(vec3 p, float t){ return sin(p.x*3.1+t*0.8)*sin(p.y*2.7-t*0.6)*sin(p.z*3.3+t*0.7); }\n` +
        sh.vertexShader.replace("#include <begin_vertex>", `#include <begin_vertex>\ntransformed += normal * wob(position, uTime) * uAmp * ${k.toFixed(2)};`);
    };
    return d;
  }

  // ---------- the glass skin: a whole ball, or a bowl with its lid lifted off; the cytoplasm fills the bowl ----------
  buildShells() {
    const G = membraneGeometry();
    this.mats = {};
    const g = this.register("membrane", glassSkin({ side: THREE.DoubleSide }), { part: "membrane", noDepth: true });
    const gLid = this.register("membrane", glassSkin({ side: THREE.DoubleSide }), { part: "membrane", noDepth: true });
    const fill = this.register("cytoplasm", clay("#E3EAF5", { grain: 0.0015, freq: 40, lump: 0.004, roughness: 0.55, sheen: 0.5, emissive: "#C9D6EC", emissiveIntensity: 0.35 }), { part: "fill" });
    this.mats.glass = g; this.mats.lid = gLid; this.mats.fill = fill;
    this.full = new THREE.Mesh(G.full, g);
    this.bowl = new THREE.Mesh(G.bowl, g);
    this.lid = new THREE.Mesh(G.lid, gLid);
    this.fill = new THREE.Mesh(G.fill, fill);
    for (const m of [this.full, this.bowl, this.lid]) { m.userData.noCast = true; this.pick(m, "membrane"); }
    this.fill.userData.noCast = true;
    this.shell = this.full;
    this.cell.add(this.full, this.bowl, this.lid, this.fill);
    this.open = { cur: 0, target: 0 };
    this.caps = [];
  }
  updateCaps() {}

  // ---------- gene dots: each predicted gene as a bead on the part of the cell where its protein works ----------
  buildDots() {
    this.tintMats.cytosol.push(this.mats.fill);
    this.dots = new GeneDots({ cell: this.cell, nucRoot: this.nucRoot, curves: this.chromCurves, floor: LAYOUT.floor, ER: this.erMesh, golgi: this.golMesh, mitoMeshes: this.mitoMeshes, nucleus: this.nucOpen, vesicles: this.vesSpots, tint: this.tintMats });
    this.dotsOn = false; this.dotsReady = false;
  }
  /** Place the run's genes on the cell. Returns { analysis } so the page can say what stands out. */
  setGeneDots(table, up, down, dataset, mode = "genes") {
    this.cell.updateMatrixWorld(true);
    const wasNuc = [this.nucOpen.visible, this.nucWhole.visible]; this.nucOpen.visible = true; this.nucOpen.updateMatrixWorld(true);
    this.dotRun = { table, up, down, dataset };
    const a = this.dots.set(table, up, down, this.time, mode, dataset);
    this.nucOpen.visible = wasNuc[0]; this.nucWhole.visible = wasNuc[1];
    this.dotsReady = true; return a;
  }
  /** "genes": each gene as a dot on its chromosome in the nucleus. "proteins": each gene's protein where it works. */
  setDotMode(mode) { if (this.dotRun && this.dots.mode !== mode) { const r = this.dotRun; const a = this.setGeneDots(r.table, r.up, r.down, r.dataset, mode); if (this.focusGene) this.showGene(this.focusGene.sym); return a; } return this.dots.analysis; }
  clearGeneDots() { this.dots?.clear(); this.dotsReady = false; this.focusGene = null; }
  dotWorld(gene, out) { const lp = this.dots?.localPos(gene); return lp ? out.copy(lp).applyMatrix4(this.cell.matrixWorld) : null; }

  // ---------- surface markers (the thing the examples change) ----------
  buildMarkers() {
    const N = 170;
    this.N = N;
    const stalkG = new THREE.CylinderGeometry(0.008, 0.012, 0.1, 8); stalkG.translate(0, 0.05, 0);
    const headG = new THREE.SphereGeometry(0.03, 14, 10); headG.translate(0, 0.118, 0);
    const sm = this.register("membrane", new THREE.MeshStandardMaterial({ color: "#C9514A", roughness: 0.7, emissive: "#000000", emissiveIntensity: 0 }), { part: "marker" });
    const hm = this.register("membrane", new THREE.MeshPhysicalMaterial({ color: "#D4574E", roughness: 0.7, clearcoat: 0.1, emissive: "#000000", emissiveIntensity: 0 }), { part: "marker" });
    this.stalks = new THREE.InstancedMesh(stalkG, sm, N);
    this.heads = new THREE.InstancedMesh(headG, hm, N);
    this.stalks.instanceMatrix.setUsage(THREE.DynamicDrawUsage); this.heads.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.pick(this.heads, "marker");
    this.pts = [];
    for (let i = 0; i < N; i++) {
      const y = 1 - (i / (N - 1)) * 2, r = Math.sqrt(1 - y * y), th = i * Math.PI * (3 - Math.sqrt(5));
      this.pts.push(new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r));
    }
    this.cell.add(this.stalks, this.heads);
    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion(); this._s = new THREE.Vector3(); this._p = new THREE.Vector3();
  }
  updateMarkers() {
    if (this.markersOff) {
      if (!this.zeroed) { const z = new THREE.Matrix4().makeScale(0, 0, 0); for (let i = 0; i < this.N; i++) { this.stalks.setMatrixAt(i, z); this.heads.setMatrixAt(i, z); } this.stalks.instanceMatrix.needsUpdate = true; this.heads.instanceMatrix.needsUpdate = true; this.zeroed = true; }
      return;
    }
    const lvl = this.C.marker, up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < this.N; i++) {
      const n = this.pts[i];
      const f = clamp(lvl * this.N * 1.1 - i * 0.95 + (i % 7) * 0.4, 0, 1);
      const e = f * f * (3 - 2 * f);
      const w = wobJS(n.x, n.y, n.z, this.time) * this.uniforms.uAmp.value;
      this._p.copy(n).multiplyScalar(1 + w - 0.012);
      this._q.setFromUnitVectors(up, n);
      this._s.setScalar(Math.max(0.0001, e));
      this._m.compose(this._p, this._q, this._s);
      this.stalks.setMatrixAt(i, this._m); this.heads.setMatrixAt(i, this._m);
    }
    this.stalks.instanceMatrix.needsUpdate = true; this.heads.instanceMatrix.needsUpdate = true;
  }

  // ---------- organelles: matte clay forms, modelled as solids after the design renders ----------
  buildCytoplasm() {
    const g = new THREE.Group();
    const Y = new THREE.Vector3(0, 1, 0);

    // mitochondria: cut open lengthwise, green wall, cream inside with one meandering fold
    const M = mitoGeometry();
    const wallMat = this.register("cytoplasm", clay(P.mito, { lump: 0.003 }), { part: "mito" });
    const creamMat = this.register("cytoplasm", clay(P.mitoMatrix, { grain: 0.0025 }), { part: "mito" });
    this.mitos = []; this.tintMats = { mito: [wallMat, creamMat], er: [], golgi: [], vesicles: [], nucleus: [], cytosol: [] }; this.mitoMeshes = [];
    LAYOUT.mitos.forEach((d, i) => {
      const m = new THREE.Group();
      m.add(this.pick(new THREE.Mesh(M.shell, wallMat), "mito"), this.pick(new THREE.Mesh(M.inner, creamMat), "mito"));
      m.children.forEach((c) => { c.userData.casts = true; });
      m.scale.setScalar(d.s * 1.22); m.rotation.y = -d.yaw; m.position.copy(d.p);
      m.userData = { base: d.p.clone(), speed: 0.1 + i * 0.05, off: i * 2.1 };
      this.mitos.push(m); g.add(m); this.mitoMeshes.push(m.children[0], m.children[1]);
    });

    // rough ER: folded ribbons round the nucleus, ribosomes on them; smooth ER: short open tubes
    const E = erGeometry();
    const erMat = this.register("cytoplasm", clay(P.er, { grain: 0.0009, lump: 0.0008, roughness: 0.6 }), { part: "er" });
    this.erMesh = this.pick(new THREE.Mesh(E.walls, erMat), "er"); g.add(this.erMesh); this.tintMats.er.push(erMat);
    const riboMat = this.register("cytoplasm", clay(P.ribo, { grain: 0 }), { part: "er" });
    const ribos = new THREE.InstancedMesh(new THREE.SphereGeometry(0.0095, 10, 8), riboMat, E.ribo.length);
    placeInstances(ribos, E.ribo.map((p) => ({ p })));
    ribos.userData.noCast = true;
    g.add(ribos);
    const tube = tubeGeometry();
    for (const t of E.tubes) {
      const c = new THREE.Mesh(tube, erMat);
      c.scale.set(t.r, t.h / 1.5 + 0.03, t.r); c.position.copy(t.p).setY(LAYOUT.floor + t.h * 0.35); c.rotation.z = t.tilt;
      g.add(this.pick(c, "er"));
    }

    // Golgi: swollen curved sacs stacked round the nucleus at the front right, vesicles budding off their ends
    const Gg = golgiGeometry();
    const golMat = this.register("cytoplasm", clay(P.golgi, { lump: 0.003 }), { part: "golgi" });
    this.golMesh = this.pick(new THREE.Mesh(Gg.walls, golMat), "golgi"); g.add(this.golMesh); this.tintMats.golgi.push(golMat);
    this.vesSpots = Gg.ves.map((v) => ({ p: v.p.clone(), s: v.s }));
    const gv = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 24, 18), this.register("cytoplasm", clay(P.vesSage, { scale: 0.03 }), { part: "golgi" }), Gg.ves.length);
    placeInstances(gv, Gg.ves);
    g.add(this.pick(gv, "golgi"));

    // loose vesicles: cream, blue and sage
    const V = vesicleSpots();
    for (const [key, col] of [["cream", P.cream], ["blue", P.vesBlue], ["sage", P.vesSage]]) {
      const items = [...V[key], ...V.deep.filter((d) => ["cream", "blue", "sage"][d[4]] === key)].map(([x, y, z, s]) => ({ p: new THREE.Vector3(x, y, z), s }));
      this.vesSpots.push(...items.filter((it) => it.p.y > -0.3).map((it) => ({ p: it.p.clone(), s: it.s })));
      const vmat = this.register("cytoplasm", clay(col, { lump: 0.004, scale: 0.06 }), { part: "lyso" }); this.tintMats.vesicles.push(vmat);
      const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 32, 24), vmat, items.length);
      placeInstances(inst, items);
      g.add(this.pick(inst, "lyso"));
    }
    this.cell.add(g);
    this.cyto = g;
  }

  buildNucleus() {
    const root = new THREE.Group();
    this.nucRoot = root;
    root.position.copy(LAYOUT.nucleus.c);
    const N = nucleusGeometry(), R = N.r;
    const envMat = this.register("nucleus", clay(P.nucleus, { pits: 0.012, lump: 0.004, specularIntensity: 0.12, emissive: "#000000", emissiveIntensity: 0 }), { part: "nucleus" });
    const openMat = this.register("nucleus", clay("#FFFFFF", { pits: 0.012, lump: 0.004, vertexColors: true, emissive: "#000000", emissiveIntensity: 0 }), { part: "nucleus" });
    this.envMat = envMat;
    this.nucWhole = this.pick(new THREE.Mesh(N.outer, envMat), "nucleus");
    // opened like a bowl: the genes inside can be seen from above. The 24 chromosomes lie inside it, each a strand in its own region.
    this.nucOpen = this.pick(new THREE.Mesh(nucleusBowlGeometry({ outer: P.nucleus, inner: "#6F7DC4" }, NUC_CUT), openMat), "nucleus");
    this.nucOpen.visible = false; this.tintMats.nucleus.push(envMat, openMat);
    const CS = chromosomeStrands(CHROM_LEN, NUC_CUT);
    this.chromCurves = CS.curves;
    this.chroms = new THREE.Mesh(CS.geometry, this.register("nucleus", clay("#FFFFFF", { vertexColors: true, lump: 0.002, grain: 0.002, side: THREE.FrontSide }), { part: "nucleus" }));
    this.chroms.visible = false; this.chroms.userData.noCast = true; this.pick(this.chroms, "nucleus");
    const nuMat = this.register("nucleus", clay(P.nucleolus, { lump: 0.004 }), { part: "nucleus" });
    this.nuMat = nuMat;
    const nucleolus = this.pick(new THREE.Mesh(N.nucleolus, nuMat), "nucleus");
    nucleolus.position.set(0.02, -0.06, 0.03);
    root.add(this.nucWhole, this.nucOpen, this.chroms, nucleolus);
    // chromatin strands: the genes
    const r = rng(77);
    this.strands = [];
    for (let i = 0; i < 64; i++) {
      let c;
      do { c = new THREE.Vector3(r() * 2 - 1, r() * 2 - 1, r() * 2 - 1).multiplyScalar(R * 0.78); } while (c.length() > R * 0.74 || c.distanceTo(nucleolus.position) < R * 0.4);
      const pts = [];
      const pp = c.clone(), d = new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).normalize();
      for (let k = 0; k < 7; k++) {
        pts.push(pp.clone());
        d.add(new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).multiplyScalar(0.9)).normalize();
        pp.addScaledVector(d, 0.048);
        if (pp.length() > R * 0.8) pp.multiplyScalar(0.8 * R / pp.length());
      }
      const curve = new THREE.CatmullRomCurve3(pts);
      const centroid = new THREE.Vector3(); pts.forEach((v) => centroid.add(v)); centroid.multiplyScalar(1 / pts.length);
      const geo = new THREE.TubeGeometry(curve, 28, 0.0105, 7); geo.translate(-centroid.x, -centroid.y, -centroid.z);
      const hgeo = new THREE.TubeGeometry(curve, 28, 0.028, 7); hgeo.translate(-centroid.x, -centroid.y, -centroid.z);
      const mat = this.register("genes", new THREE.MeshStandardMaterial({ color: DNA, emissive: "#000000", emissiveIntensity: 0, roughness: 0.7 }), { part: "dna" });
      const halo = this.register("genes", new THREE.MeshBasicMaterial({ color: ACCENT, transparent: true, opacity: 0, depthWrite: false }));
      halo.userData.base.opacity = 1;
      const mesh = this.pick(new THREE.Mesh(geo, mat), "dna"), hm = new THREE.Mesh(hgeo, halo);
      mesh.position.copy(centroid); hm.position.copy(centroid);
      root.add(mesh, hm);
      this.strands.push({ mesh, hm, mat, halo, v: 0, a: 0, centroid, named: null });
    }
    this.cell.add(root);
  }

  buildTCells() {
    const g = new THREE.Group();
    this.tcells = [];
    const mat = new THREE.MeshPhysicalMaterial({ color: P.tcell, roughness: 0.42, clearcoat: 0.5 });
    const nuc = new THREE.MeshStandardMaterial({ color: P.tcellNuc, roughness: 0.5 });
    for (let i = 0; i < 6; i++) {
      const t = new THREE.Group();
      t.add(new THREE.Mesh(new THREE.SphereGeometry(0.17, 40, 30), mat));
      const n = new THREE.Mesh(new THREE.SphereGeometry(0.1, 24, 18), nuc); n.position.set(0.04, 0, 0.06);
      t.add(n);
      t.userData = { base: (i / 6) * TAU + 0.4, lat: (i % 3 - 1) * 0.4 + (i % 2) * 0.08, speed: 0.1 + (i % 3) * 0.03 };
      g.add(t); this.tcells.push(t);
    }
    g.visible = false; this.tcellGroup = g; this.scene.add(g);
  }
  // ---------- the poke: what is done to the cell, shown before the answer arrives ----------
  buildPoke() {
    this.pk = null;
    this.PN = 44;
    const mat = new THREE.MeshStandardMaterial({ color: POKE_COL.drug, emissive: "#000000", emissiveIntensity: 0, roughness: 0.6 });
    this.pokeMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.05, 14, 10), mat, this.PN);
    this.pokeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.pokeMesh.frustumCulled = false; this.pokeMesh.visible = false;
    this.pokeDirs = [];
    for (let i = 0; i < this.PN; i++) {
      const y = 1 - (i / (this.PN - 1)) * 2, r = Math.sqrt(1 - y * y), th = i * Math.PI * (3 - Math.sqrt(5)) + 0.7;
      this.pokeDirs.push(new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r));
    }
    this.pokeShell = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), new THREE.MeshBasicMaterial({ color: POKE_COL.clinical, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
    this.pokeShell.visible = false; this.pokeShell.frustumCulled = false;
    this.scene.add(this.pokeMesh, this.pokeShell);
  }
  /** Show one kind of poke: "drug", "cytokine" or "clinical" play a short motion around the cell. null stops it. `secs` ends it by itself. */
  poke(kind, secs = 0) {
    if (!kind || !POKE_COL[kind]) { this.pk = null; return; }
    this.pk = { kind, t0: this.time, until: secs ? this.time + secs : Infinity };
    this.pokeMesh.material.color.set(POKE_COL[kind]); this.pokeMesh.material.emissive.set(POKE_COL[kind]);
  }
  updatePoke() {
    const pk = this.pk;
    if (pk && this.time > pk.until) this.pk = null;
    const on = !!this.pk;
    this.pokeMesh.visible = on && this.pk.kind !== "clinical";
    this.pokeShell.visible = on && this.pk.kind === "clinical";
    if (!on) return;
    const R = this.size.cur * 1.06, t = this.time - this.pk.t0;
    if (this.pk.kind === "clinical") {
      // two soft waves sweep outward from the cell, like a dose reaching it
      const u = (t / 2.2) % 1, e = ease(u);
      this.pokeShell.scale.setScalar(R * (1.02 + e * 0.9));
      this.pokeShell.material.opacity = (1 - u) * 0.28;
      return;
    }
    const dock = this.pk.kind === "cytokine";
    for (let i = 0; i < this.PN; i++) {
      const u = ((t / 3.4) + i / this.PN) % 1, d = this.pokeDirs[i];
      const approach = ease(clamp(u / 0.8)), r = lerp(R + 1.5 + (i % 5) * 0.08, R + 0.02, approach);
      // a drug soaks in and vanishes; a messenger stays docked on the surface until the next round
      const sc = dock ? (u < 0.8 ? 1 : 1 - clamp((u - 0.94) / 0.06)) * 1.15 : u < 0.8 ? 1 : Math.max(0.0001, 1 - (u - 0.8) / 0.2);
      this._p.copy(d).multiplyScalar(r); this._s.setScalar(Math.max(0.0001, sc)); this._q.identity();
      this._m.compose(this._p, this._q, this._s);
      this.pokeMesh.setMatrixAt(i, this._m);
    }
    this.pokeMesh.instanceMatrix.needsUpdate = true;
  }
  buildShadow() {
    // a soft pool of shade under the cell, like the design renders
    const m = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 3.4), new THREE.MeshBasicMaterial({ map: shadowTexture(), transparent: true, opacity: 0.12, depthWrite: false, toneMapped: false }));
    m.rotation.x = -Math.PI / 2; m.position.y = -1.01; m.renderOrder = -2; m.scale.set(1, 1, 0.8);
    this.shadow = m; this.scene.add(m);
  }

  // ---------- labels attached to 3D points ----------
  makePin(text, cls = "") {
    const el = document.createElement("div");
    el.className = "pin " + cls;
    el.innerHTML = cls.startsWith("call") ? text : `<i></i><span>${text}</span>`;
    this.pinsEl.appendChild(el);
    return el;
  }
  buildPins() {
    const defs = [
      { id: "marker", text: "Markers", pos: new THREE.Vector3(-0.8, 0.5, 0.35), views: ["whole", "cut"] },
      { id: "nuc", text: "Nucleus, cut open", pos: new THREE.Vector3(-0.12, 0.12, 0.16), views: ["cut"], nuc: true },
      { id: "mito", text: "Mitochondria", views: ["cut"], mito: true },
      { id: "dna", text: "DNA", pos: new THREE.Vector3(-0.1, -0.05, 0.1), views: ["dna"], nuc: true },
    ];
    this.pins = defs.map((d) => ({ ...d, el: this.makePin(d.text) }));
  }
  setMarkerLabel(t) { this.pins.find((p) => p.id === "marker").el.querySelector("span").textContent = t; }
  /** Name the genes that move. `up` and `down` are lists of names or {gene, lfc}; `opts.muted` is a gene that was switched off.
   *  In the dna view each gene is a labelled strand; elsewhere the first two each way get callouts beside the cell, as designed,
   *  with a leader line into the nucleus that follows the cell as it turns. */
  setGenes(up, down = [], opts = {}) {
    this.pins = this.pins.filter((p) => { if (p.gene) { p.el.remove(); p.line?.remove(); return false; } return true; });
    this.strands.forEach((s) => { s.a = 0; s.named = null; s.dir = 1; s.muted = false; });
    this.glow.strands = [];
    this.always = !!opts.always;
    this.focusGene = null;
    const nm = (x) => (typeof x === "string" ? { gene: x, lfc: null } : { gene: x.gene, lfc: x.lfc ?? null });
    up = (up || []).map(nm); down = (down || []).map(nm);
    if (!up.length && !down.length && !opts.muted) return;
    const fmt = (v) => (v == null || Number.isNaN(+v) ? "" : (v > 0 ? "+" : "\u2212") + Math.abs(v).toFixed(2));
    const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    const R = LAYOUT.nucleus.r, used = new Set();
    const nearest = (pt) => { let bi = -1, bd = 9; this.strands.forEach((s, i) => { if (used.has(i)) return; const d = s.centroid.distanceTo(pt); if (d < bd) { bd = d; bi = i; } }); used.add(bi); return this.strands[bi]; };
    // where the leader lines land: inside the opened quarter for genes that went up, on the envelope for genes that went down
    const T = { up: [new THREE.Vector3(-0.17, -0.01, 0.1), new THREE.Vector3(-0.08, 0.11, 0.14)], down: [new THREE.Vector3(0.42, 0.78, 0.45).normalize().multiplyScalar(R * 0.98), new THREE.Vector3(0.74, -0.08, 0.66).normalize().multiplyScalar(R * 0.98)] };
    const call = (g, dir, slot, cls) => {
      const s = nearest(dir < 0 ? T.down[slot].clone().multiplyScalar(0.7) : T.up[slot]);
      if (cls === "muted") { s.muted = true; s.named = g.gene; } else { s.a = 1; s.dir = dir; s.named = g.gene; this.glow.strands.push(s); }
      const anchor = dir < 0 ? T.down[slot].clone() : s.centroid.clone();
      const el = this.makePin(`<span class="cbox"><i></i><b>${esc(g.gene)}</b>${cls === "muted" ? " off" : g.lfc == null ? "" : `&nbsp;&nbsp;${fmt(g.lfc)}`}</span>`, "call " + cls);
      el.dataset.callout = g.gene;
      this.pins.push({ id: "gene", gene: g.gene, call: true, slot: (dir < 0 ? "down" : "up") + slot, always: true, strand: s, anchor, views: ["whole", "cut"], el, line: this.makeLine() });
    };
    const strandPin = (g, dir) => {
      const s = nearest(new THREE.Vector3((Math.random() - 0.5) * 0.2, 0, 0));
      s.a = 1; s.dir = dir; s.named = g.gene; this.glow.strands.push(s);
      this.pins.push({ id: "gene", gene: g.gene, always: this.always, strand: s, anchor: s.centroid.clone(), views: ["dna"], el: this.makePin(`<b>${dir > 0 ? "\u2191" : "\u2193"}</b> ${esc(g.gene)}<em class="kn"><u></u></em>`, dir > 0 ? "up" : "down") });
    };
    let slot = 0;
    if (opts.muted) call({ gene: opts.muted, lfc: null }, 1, slot++, "muted");
    up.forEach((g, k) => { if (slot < 2 && this.always) call(g, 1, slot++, "up"); else strandPin(g, 1); });
    down.forEach((g, k) => { if (k < 2 && this.always) call(g, -1, k, "down"); else strandPin(g, -1); });
  }
  makeLine() {
    if (!this.lineSvg) {
      this.lineSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      this.lineSvg.setAttribute("class", "cs-lines on");
      this.pinsEl.prepend(this.lineSvg);
    }
    const l = document.createElementNS("http://www.w3.org/2000/svg", "line");
    this.lineSvg.appendChild(l);
    return l;
  }
  /** Where the cell sits on the stage: centre as a share of the canvas, and the width of the ball in CSS pixels (0 = by view). */
  setFit(f) {
    this.fit = f ? { cx: 0.5, cy: 0.5, width: 0, refW: 0, refH: 0, ...f } : null;
    this.resize();
    if (this.fit?.width) this.zoomTo(this.fitDist(this.fit));
  }
  /** The square that the design measured its callouts in: the render frame round the cell. */
  frameRect() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const c = new THREE.Vector3().setFromMatrixPosition(this.cell.matrixWorld);
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).multiplyScalar(this.size.cur);
    const a = c.clone().project(this.camera), b = c.clone().add(right).project(this.camera);
    const cx = (a.x * 0.5 + 0.5) * w, cy = (-a.y * 0.5 + 0.5) * h, rp = Math.abs((b.x - a.x) * 0.5 * w);
    const F = (2 * rp) / 0.732;
    return { x: cx - F * 0.503, y: cy - F * 0.47, F, cx, cy, rp };
  }
  /** The gene card is open: a ring where the gene's dot is, a magnifier with a close look at the part it works in, and a caption saying where.
   *  null closes it. A gene with no known location gets only a caption that says so. */
  showGene(sym) {
    if (!sym) { this.focusGene = null; return; }
    const info = this.dots?.info(sym), loc = info?.loc || (this.dots?.table ? null : null);
    this.focusGene = { sym, info };
    this.buildLens();
    const L = this.lens;
    const genes = this.dots.mode === "genes";
    L.cap.lastElementChild.textContent = !info ? `No known ${genes ? "position" : "location"} for ${sym}`
      : genes ? (info.gp.mt ? `${sym} in the mitochondria, on mitochondrial DNA` : `${sym} in the nucleus, chromosome ${info.gp.chrom}`)
      : `${sym} protein: ${compShort(info.loc.main)}`;
    L.comp = info ? info.id : null; L.dir = info?.dir; L.drawn = false;
  }
  buildLens() {
    if (this.lens) return;
    const rt = new THREE.WebGLRenderTarget(640, 640, { samples: 4, type: THREE.HalfFloatType });
    rt.texture.colorSpace = THREE.LinearSRGBColorSpace;
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const g = c.getContext("2d"); g.fillStyle = "#000"; g.fillRect(0, 0, 256, 256); g.fillStyle = "#fff"; g.beginPath(); g.arc(128, 128, 126, 0, Math.PI * 2); g.fill();
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: rt.texture, alphaMap: new THREE.CanvasTexture(c), transparent: true, depthTest: false, depthWrite: false }));
    const ov = new THREE.Scene(); ov.add(quad);
    const ovCam = new THREE.OrthographicCamera(0, 1, 1, 0, -1, 1);
    const mk = (cls, html = "") => { const e = document.createElement("div"); e.className = cls; e.innerHTML = html; this.pinsEl.appendChild(e); return e; };
    this.lens = { rt, quad, ov, ovCam, ring: mk("g-ring"), frame: mk("g-lens"), cap: mk("g-cap", "<span></span>"), line: this.makeLine(), scenes: {} };
    this.lensCam = new THREE.PerspectiveCamera(36, 1, 0.1, 30);
  }
  updateLens() {
    const L = this.lens, f = this.focusGene, on = !!f && this.view !== "focus" && this.view !== "dna" && !this.cmp;
    if (!L) return;
    const placed = on && !!f.info;
    L.cap.classList.toggle("on", on); for (const e of [L.ring, L.frame]) e.classList.toggle("on", placed);
    L.line.style.display = placed ? "" : "none";
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight, fr = this.frameRect();
    L.cap.style.transform = `translate(${fr.x + 0.669 * fr.F}px,${fr.y + 0.449 * fr.F}px)`;
    if (!placed || !this.dotWorld(f.sym, this._lw || (this._lw = new THREE.Vector3()))) { L.line.style.display = "none"; return; }
    const a = this._lw.clone().project(this.camera), ax = (a.x * 0.5 + 0.5) * w, ay = (-a.y * 0.5 + 0.5) * h;
    const rd = 0.094 * fr.F, ls = 0.409 * fr.F, lx = fr.x + 0.597 * fr.F, ly = fr.y + 0.0645 * fr.F;
    L.ring.style.cssText = `width:${rd}px;height:${rd}px;transform:translate(${ax - rd / 2}px,${ay - rd / 2}px)`;
    L.frame.style.cssText = `width:${ls}px;height:${ls}px;transform:translate(${lx}px,${ly}px)`;
    const lcx = lx + ls / 2, lcy = ly + ls / 2, dx = lcx - ax, dy = lcy - ay, dl = Math.hypot(dx, dy) || 1;
    Object.entries({ x1: ax + (dx / dl) * rd / 2, y1: ay + (dy / dl) * rd / 2, x2: lcx - (dx / dl) * ls / 2, y2: lcy - (dy / dl) * ls / 2 }).forEach(([k, v]) => L.line.setAttribute(k, v.toFixed(1)));
    this.lensBox = { x: lx, y: ly, s: ls, w, h };
    // the close-up is drawn once per gene
    if (!L.drawn && L.comp) {
      const S = this.lensSceneFor(L.comp, L.dir);
      this.lensCam.position.copy(S.userData.cam); this.lensCam.lookAt(S.userData.look); this.lensCam.updateMatrixWorld();
      this.renderer.setRenderTarget(L.rt); this.renderer.render(S, this.lensCam); this.renderer.setRenderTarget(null); L.drawn = true;
    }
  }
  /** One close-up scene per part of the cell, built the first time it is needed. Each shows the part itself and one bead: the gene. */
  lensSceneFor(id, dir) {
    const L = this.lens;
    if (!L.scenes[id]) {
      const S = new THREE.Scene(), r = rng(21);
      S.background = (prefersDark() ? DARK_LENS_BG : LIGHT_LENS_BG).clone();
      S.environment = this.scene.environment; S.environmentIntensity = 0.5;
      const key = new THREE.DirectionalLight("#FFFFFF", 2.6); key.position.set(-1.5, 4, 1.5);
      // (no shadow here either: the close-up is drawn once, and its depth comes from the light and the clay shading)
      S.add(key, new THREE.HemisphereLight("#FFFFFF", "#BFC5D2", 0.35));
      let content, bead = new THREE.Vector3(0.1, 0.1, 0.3), cam = new THREE.Vector3(0, 2.8, 2.6), look = new THREE.Vector3(0, 0, 0);
      if (id === "nucleus") {
        const B = buildNucleusBowl((color, o) => clay(color, o), { seed: 21 }); content = B.group; bead = B.at.chromatin.clone(); cam.set(0, 3.6, 0.5); look.set(0, -0.2, 0);
      } else if (id === "cytosol" || id === "cytoskeleton") {
        content = new THREE.Group();
        if (id === "cytosol") {
          // the water of the cell: proteins drifting about, of many sizes
          const cols = [P.cream, P.vesBlue, P.vesSage, P.er];
          bead.set(0, 0.0, 0.35);
          for (let i = 0, n = 0; i < 46 && n < 400; n++) { const sz = 0.05 + Math.pow(r(), 2) * 0.16, pos = new THREE.Vector3(r() * 2 - 1, r() * 1.2 - 0.6, r() * 2 - 1).multiplyScalar(0.85); if (pos.distanceTo(bead) < sz + 0.22) continue; const m = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 18), clay(cols[i % 4], { lump: 0.004, scale: 0.05 })); m.scale.setScalar(sz); m.position.copy(pos); content.add(m); i++; }
        } else {
          // filaments: bundles of fine tubes
          const mat = clay(P.er, { lump: 0.003 });
          for (let i = 0; i < 16; i++) { const a = new THREE.Vector3(-1 + r() * 0.3, (r() - 0.5) * 1.2, (r() - 0.5) * 1.4), b = new THREE.Vector3(1 - r() * 0.3, a.y + (r() - 0.5) * 0.5, a.z + (r() - 0.5) * 0.5), mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0, (r() - 0.5) * 0.3, (r() - 0.5) * 0.3)); content.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3([a, mid, b]), 30, 0.035, 8), mat)); }
        }
        cam.set(0, 1.9, 3.6);
      } else {
        this.lensDetails = this.lensDetails || buildDetails({ register: (layer, m) => m });
        const map = { mito: "mito", er: "er", golgi: "golgi", vesicles: "lyso", surface: "membrane" }, part = this.lensDetails.parts[map[id]];
        content = part.group; content.visible = true; bead = part.pins[0]?.pos.clone() || bead; cam.set(0, 2.4, 4.2);
      }
      content.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } });
      S.add(content);
      // the gene: one bead, with a thin white ring round it so it can be found among the rest
      const b = new THREE.Mesh(new THREE.SphereGeometry(0.1, 28, 20), new THREE.MeshStandardMaterial({ roughness: 0.4 })); b.position.copy(bead); b.name = "bead"; b.castShadow = true;
      const halo = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.012, 10, 48), new THREE.MeshBasicMaterial({ color: "#FFFFFF" })); halo.position.copy(bead); halo.lookAt(cam); S.add(b, halo);
      S.userData = { cam, look };
      L.scenes[id] = S;
    }
    L.scenes[id].getObjectByName("bead").material.color.set(dir === "down" ? "#1F8A7A" : "#D4574E");
    return L.scenes[id];
  }
  drawLens() {
    const L = this.lens, f = this.focusGene;
    if (!L || !this.lensBox || !f?.info || this.view === "focus" || this.view === "dna" || this.cmp) return;
    const { x, y, s, w, h } = this.lensBox, inset = s * 0.03;
    L.ovCam.left = 0; L.ovCam.right = w; L.ovCam.top = h; L.ovCam.bottom = 0; L.ovCam.updateProjectionMatrix();
    L.quad.scale.set(s - inset * 2, s - inset * 2, 1); L.quad.position.set(x + s / 2, h - (y + s / 2), 0);
    const ac = this.renderer.autoClear; this.renderer.autoClear = false;
    this.renderer.render(L.ov, L.ovCam); this.renderer.autoClear = ac;
  }

  /** Before and after, side by side (Figma v3-4): a second cell, a mirror of this one, on the left as the control; this one on the
   *  right carries the callouts. Both are real 3D in one scene, so one render draws both. Drag turns both together. null ends it. */
  setCompare(o) {
    if (!o) {
      if (this.cmp) { this.scene.remove(this.cmp.twin); this.cmp.cards.forEach((e) => e.remove()); this.cell.position.x = 0; this.cell.rotation.y = 0; this.controls.enableRotate = true; this.setShadowSpan(1.3); }
      this.cmp = null; return;
    }
    if (!this.cmp) {
      const twin = this.cell.clone(true);
      twin.traverse((o) => { if (o.userData?.dots) o.visible = false; }); // the control cell carries no dots
      this.scene.add(twin);
      const card = (cls, text) => { const e = document.createElement("div"); e.className = "cmp-card " + cls; e.innerHTML = `<span class="cmp-tag">${text}</span>`; this.pinsEl.prepend(e); return e; };
      this.cmp = { twin, cards: [card("l", ""), card("r", "")], spin: 0 };
      const a = [], b = []; this.cell.traverse((x) => a.push(x)); twin.traverse((x) => b.push(x));
      this.cmp.pairs = a.map((x, i) => [x, b[i]]);
      this.cmp.pairs.forEach(([x, y]) => { if (x === this.stalks || x === this.heads) { y.visible = false; x.userData.twinSkip = true; } }); // the surface markers belong to the tour, not the control cell
      this.controls.enableRotate = false; this.sway = false;
      const sp = new THREE.Spherical().setFromVector3(this.camera.position); sp.theta = 0.1; this.camera.position.setFromSpherical(sp); // both cells face the viewer
      this.setShadowSpan(3.6);
      if (!this.cmpDrag) {
        this.cmpDrag = true; let lx = null;
        this.canvas.addEventListener("pointerdown", (e) => { if (this.cmp) lx = e.clientX; });
        addEventListener("pointermove", (e) => { if (this.cmp && lx !== null) { this.cmp.spin += (e.clientX - lx) * 0.008; lx = e.clientX; } });
        addEventListener("pointerup", () => { lx = null; });
      }
    }
    this.cmp.cards[0].firstElementChild.textContent = o.left || "";
    this.cmp.cards[1].firstElementChild.textContent = o.right || "";
  }
  setShadowSpan(k) { const c = this.key.shadow.camera; c.left = c.bottom = -k; c.right = c.top = k; c.updateProjectionMatrix(); }
  // keep the twin in step with this cell: same parts showing, same motion, same lid
  syncTwin() {
    const C = this.cmp; if (!C) return;
    const w = this.canvas.clientWidth || 1, rp = this.frameRect().rp || 1;
    const dx = ((w * 0.2543) / rp) * this.size.cur; // card centres sit a quarter of the stage either side of the middle
    this.cell.position.x = dx; C.twin.position.x = -dx;
    // each cell turns a little toward the camera, so the two are seen from the same angle and look alike, as designed
    const face = Math.atan2(dx, Math.hypot(this.camera.position.x, this.camera.position.z));
    this.cell.rotation.y = C.spin - face;
    for (const [a, b] of C.pairs) { if (a === this.cell || a.userData?.dots || a.userData?.twinSkip) continue; b.visible = a.visible; b.position.copy(a.position); b.quaternion.copy(a.quaternion); b.scale.copy(a.scale); }
    C.twin.rotation.y = C.spin + face; C.twin.scale.copy(this.cell.scale);
  }

  /** The knob moment: false shows the cell before the treatment (knobs level), true after (knobs moved). */
  setAfter(after) { this.T.marker = after ? 1 : 0; this.dotsOn = !!after; }

  // ---------- picking ----------
  bindPicking() {
    const ray = new THREE.Raycaster(), v = new THREE.Vector2();
    let down = null;
    this.canvas.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    // hovering a dot names it
    const tip = document.createElement("div"); tip.className = "dottip"; this.pinsEl.appendChild(tip);
    let hoverBusy = false;
    this.canvas.addEventListener("pointermove", (e) => {
      if (hoverBusy || !this.dotsOn || !this.dots?.mesh.visible || this.view === "focus" || e.buttons) { if (!this.dotsOn) tip.classList.remove("on"); return; }
      hoverBusy = true; requestAnimationFrame(() => { hoverBusy = false; });
      const g = this.dotAt(e); tip.classList.toggle("on", !!g);
      if (g) { const it = this.dots.info(g), rc = this.canvas.getBoundingClientRect(); tip.innerHTML = `<b>${g}</b> ${it.dir === "up" ? "turned up" : "turned down"} · ${this.dots.mode === "genes" ? (it.gp.mt ? "mitochondrial DNA" : `chromosome ${it.gp.chrom}`) : `protein in the ${compShort(it.loc.main)}`}`; tip.style.transform = `translate(${e.clientX - rc.left + 14}px, ${e.clientY - rc.top + 14}px)`; this.canvas.style.cursor = "pointer"; } else this.canvas.style.cursor = "";
    });
    this.canvas.addEventListener("pointerleave", () => { tip.classList.remove("on"); });
    this.canvas.addEventListener("pointerup", (e) => {
      if (this.view === "focus" || !down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5 || performance.now() - down.t > 450) return;
      const dg = this.dotsOn && this.dotAt(e); if (dg) { this.onGeneDot?.(dg); return; }
      const r = this.canvas.getBoundingClientRect();
      v.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(v, this.camera);
      const hits = ray.intersectObjects(this.pickables.filter((m) => m.parent && m.visible), false);
      const c = this.cutCur;
      const inside = hits.filter((h) => h.object.userData.part !== "membrane");
      for (const h of inside.length ? inside : hits) {
        if (h.point.x > c && h.point.y > c && h.point.z > c) continue; // inside the cut-away part
        if (h.object.userData.part === "dna" && this.view !== "dna") continue;
        this.highlight(h.object.userData.part);
        this.onPick(h.object.userData.part);
        return;
      }
      this.highlight(null); this.onPick(null);
    });
  }
  highlight(part) { this.hl.part = part; this.hl.t0 = this.time; }
  /** The gene whose dot is under the pointer, or null. */
  dotAt(e) {
    const ray = this._dray || (this._dray = new THREE.Raycaster()), v = this._dv || (this._dv = new THREE.Vector2());
    const r = this.canvas.getBoundingClientRect(); v.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(v, this.camera);
    const hit = ray.intersectObject(this.dots.mesh, false)[0];
    return hit && hit.instanceId != null ? this.dots.geneAt(hit.instanceId) : null;
  }

  // ---------- public API ----------
  setStyle(s) {
    this.style = { ...this.style, ...s };
    this.size.target = s.size ?? this.size.target;
    this.nucRatio.target = s.nucleus ?? this.nucRatio.target;
    if (!this.col) this.col = { outer: new THREE.Color(), mid: new THREE.Color(), inner: new THREE.Color() };
    const mix = (base, c, k) => new THREE.Color(base).lerp(new THREE.Color(c), k);
    this.colT = { outer: mix("#DCEAF9", this.style.tint, 0.22), mid: mix("#C6DBF2", this.style.deep, 0.16), inner: mix("#DCE9F8", this.style.cyto, 0.3) };
    if (!this.colInit) { this.col.outer.copy(this.colT.outer); this.col.mid.copy(this.colT.mid); this.col.inner.copy(this.colT.inner); this.colInit = true; }
  }
  // ---------- dissect one part: zoom in, fade the rest, open it ----------
  focus(id) {
    const key = id === "marker" ? "membrane" : id;
    if (!FOCUS_DIST[key]) return null;
    if (!this.details) {
      this.details = buildDetails(this);
      this.scene.add(this.details.root);
      this.details.root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
      // thin double shells would show the shadow of what is inside them (light leaking in the soft shadow), so the outer skin does not receive
      for (const id of ["mito", "nucleus", "lyso"]) { const o = this.details.parts[id].group.children[0]; if (o?.isMesh) o.receiveShadow = false; }
      this.layerObjs = null;
      for (const [pid, d] of Object.entries(this.details.parts)) {
        d.pins.forEach((pp) => {
          const el = this.makePin(pp.text, "d"); el.style.setProperty("--c", PIN_COLOR[pid]);
          this.pins.push({ detail: pid, pos: pp.pos, el, views: ["focus"] });
        });
      }
    }
    for (const [pid, d] of Object.entries(this.details.parts)) d.group.visible = pid === key;
    if (this.view !== "focus") this.prevView = this.view;
    this.view = "focus"; this.focusPart = key;
    this.focusOpen = this.details.parts[key].cuttable;
    if (!this.userMoved) this.sway = true;
    this.highlight(null);
    const sp0 = new THREE.Spherical().setFromVector3(this.camera.position);
    this.camTween = { t0: this.time, dur: 1.3, from: sp0.radius, to: this.focusDist(key), pFrom: sp0.phi, pTo: this.userMoved ? sp0.phi : (FOCUS_POLAR[key] ?? 0.85) };
    return { key, cuttable: this.focusOpen };
  }
  /** Camera distance that frames a part at about a quarter of the stage width, leaving a clear column either side for its labels. */
  focusDist(key) {
    const w = this.canvas.clientWidth || 800, h = this.canvas.clientHeight || 600;
    const Rpx = Math.min(w * 0.26, h * 0.36), unit = Rpx / 1.1;
    const d = h / (2 * Math.tan((this.camera.fov * Math.PI) / 360) * unit);
    return clamp(d, 3.2, 9) * (FOCUS_DIST[key] / 5.2);
  }
  unfocus(view) { if (this.view === "focus") this.setView(view || this.prevView || "cut"); }
  setOpen(b) { this.focusOpen = b; }

  setView(v) {
    this.view = v;
    const sp = new THREE.Spherical().setFromVector3(this.camera.position);
    this.camTween = { t0: this.time, dur: 1.4, from: sp.radius, to: this.fit?.width ? this.fitDist(this.fit) : VIEWS[v].dist, pFrom: sp.phi, pTo: this.userMoved ? sp.phi : VIEWS[v].polar ?? sp.phi };
  }
  setTargets(t) { Object.assign(this.T, t); }
  // the live app is about the genes the model returns, not the tour's surface marker: its lollipops stay hidden there
  setMarkersVisible(v) { this.markersOff = !v; this.zeroed = false; }
  setTCells(on) { this.tcellsOn = on; }
  zoomTo(d) {
    // keep any turn that a view change started; only the distance changes here
    const sp = new THREE.Spherical().setFromVector3(this.camera.position), pTo = this.camTween?.pTo;
    this.camTween = { t0: this.time, dur: 1.2, from: sp.radius, to: d, pFrom: sp.phi, pTo: pTo ?? sp.phi };
  }
  resize() {
    const w = this.canvas.clientWidth || 800, h = this.canvas.clientHeight || 600;
    this.renderer.setPixelRatio(this.pr);
    this.renderer.setSize(w, h, false);
    if (this.composer) { this.composer.setPixelRatio(this.pr); this.composer.setSize(w, h); }
    this.camera.aspect = w / h;
    this.camera.fov = w / h < 0.9 ? 40 : 30;
    // the design places the cell off centre on some screens: shift the picture, not the camera, so turning it still pivots on the cell
    const f = this.fit;
    if (f) this.camera.setViewOffset(w, h, -(f.cx - 0.5) * w, -(f.cy - 0.5) * h, w, h); else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }
  /** Camera distance that makes the ball f.width CSS pixels wide on this canvas. */
  fitDist(f) {
    const w = this.canvas.clientWidth || 800, h = this.canvas.clientHeight || 600;
    const k = f.refW ? Math.min(w / f.refW, h / f.refH) : 1, T = ((f.width * k / 2) * Math.tan((this.camera.fov * Math.PI) / 360)) / (h / 2);
    return (1 / Math.sin(Math.atan(T))) * this.size.target;
  }
  pause(p) { this.running = !p; if (!p) this.clock.getDelta(); }

  applyOpacity(layer, o) {
    for (const m of this.fadeables[layer]) {
      const b = m.userData.base;
      const tr = o < 0.995 || b.opacity < 1;
      if (m.transparent !== tr) { m.transparent = tr; m.needsUpdate = true; }
      m.opacity = b.opacity * o;
      m.depthWrite = m.userData.noDepth ? false : o > 0.55;
    }
  }

  /** Live app only: draw a frame only when something changed, and let the slow turn stop on its own. */
  setOnDemand(on) { this.onDemand = !!on; this.wake(); }
  /** Something happened (a call, a pointer, a resize): draw for a few frames and sway a while longer. */
  wake() { this.wakeFrames = 4; this.swayUntil = this.time + 8; }

  loop() {
    requestAnimationFrame(this.loop);
    if (!this.running) return;
    const raw = this.clock.getDelta();
    this.watchSpeed(raw);
    this.tick(Math.min(raw, 0.05));
  }

  tick(dt) {
    this.time += dt;
    const t = this.time;
    this.uniforms.uTime.value = t;
    const V = VIEWS[this.view];

    for (const k of Object.keys(this.layerOpacity)) {
      this.layerOpacity[k] += (V.op[k] - this.layerOpacity[k]) * Math.min(1, dt * 5);
      this.applyOpacity(k, this.layerOpacity[k]);
    }
    const cutT = this.view === "focus" ? (this.focusOpen ? -0.1 : 1.4) : V.cut;
    this.cutCur += (cutT - this.cutCur) * Math.min(1, dt * 3.2);
    if (this.details) this.details.root.visible = this.layerOpacity.detail > 0.01;
    this.clip.forEach((p) => (p.constant = this.cutCur));
    this.updateCaps();

    if (this.camTween) {
      const k = clamp((t - this.camTween.t0) / this.camTween.dur), e = ease(k);
      const sp = (this._sp || (this._sp = new THREE.Spherical())).setFromVector3(this.camera.position);
      sp.radius = lerp(this.camTween.from, this.camTween.to, e);
      if (this.camTween.pTo !== undefined) sp.phi = lerp(this.camTween.pFrom, this.camTween.pTo, e);
      this.camera.position.setFromSpherical(sp);
      if (k >= 1) this.camTween = null;
    }
    if (this.sway) {
      // in the live app the slow turn eases to a stop after a few seconds, so a cell nobody is touching costs nothing
      const k = this.onDemand ? clamp((this.swayUntil - t) / 2) : 1;
      this.swayT += dt * k;
      if (k > 0) { const p = this.camera.position, r = Math.hypot(p.x, p.z), a = 0.12 + Math.sin(this.swayT * 0.3) * 0.3; p.x = Math.sin(a) * r; p.z = Math.cos(a) * r; }
    }

    // cutting open: the lid lifts off and fades, the nucleus opens its front quarter
    const ot = this.view === "focus" ? 0 : V.open ?? 0;
    this.open.cur += (ot - this.open.cur) * Math.min(1, dt * 2.2);
    const o = this.open.cur, eo = ease(clamp(o));
    this.full.visible = o < 0.004; this.bowl.visible = !this.full.visible;
    this.lid.visible = o >= 0.004 && o < 0.985;
    this.lid.position.set(eo * 0.35, eo * 1.1, -eo * 0.2); this.lid.rotation.set(-eo * 0.25, 0, -eo * 0.45);
    const lk = 1 - clamp((o - 0.25) / 0.7), lm = this.mats.lid;
    if (lk < 0.999 && !lm.transparent) { lm.transparent = true; lm.needsUpdate = true; }
    const mo = this.layerOpacity.membrane; // the glass edge fades with the skin, so a faded skin leaves no outline behind
    lm.opacity *= lk; lm.userData.edge.value = 1.4 * lk * mo; this.mats.glass.userData.edge.value = 1.4 * mo;
    // in the whole view the cytoplasm is a faint haze, so the organelles read through the glass; cut open, it is the floor they sit on
    const fm = this.mats.fill, fk = 0.08 + 0.12 * eo;
    if (fk < 0.999 && !fm.transparent) { fm.transparent = true; fm.needsUpdate = true; }
    fm.opacity *= fk; fm.depthWrite = false;
    this.nucOpen.visible = o > 0.35; this.nucWhole.visible = !this.nucOpen.visible; this.chroms.visible = this.nucOpen.visible;
    this.controls.update();
    // state follows the one input
    const f = Math.min(1, dt * 4);
    for (const k of ["marker", "attach", "health"]) this.C[k] += (this.T[k] - this.C[k]) * f;

    // colours and size
    for (const k of ["outer", "mid", "inner"]) this.col[k].lerp(this.colT[k], Math.min(1, dt * 4));
    const sick = SICK, hc = this.C.health;
    this.mats.fill.color.set("#EEF2F8").lerp(this.col.inner, 0.25).lerp(sick, (1 - hc) * 0.6);
    this.nucRatio.cur += (this.nucRatio.target - this.nucRatio.cur) * Math.min(1, dt * 4);
    this.nucRoot.scale.setScalar(this.nucRatio.cur / 0.42);
    this.size.cur += (this.size.target * (0.72 + 0.28 * hc) - this.size.cur) * Math.min(1, dt * 4);
    this.cell.scale.setScalar(this.size.cur);
    this.shadow.position.y = -1.0 * this.size.cur - 0.012; this.shadow.scale.set(this.size.cur, this.size.cur, this.size.cur * 0.8);
    const wantSh = this.view === "dna" ? 0.04 : this.view === "focus" ? 0.06 : 0.12;
    this.shadow.material.opacity += (wantSh - this.shadow.material.opacity) * Math.min(1, dt * 4);



    // genes: named strands glow with the marker level
    const gl = clamp((this.C.marker - 0.2) / 0.6);
    const showAll = this.view === "dna";
    for (const s of this.strands) {
      s.mesh.visible = showAll; s.hm.visible = false; // outside the gene view the nucleus stays clean, as designed; the callouts carry the genes
      if (s.muted) { // a gene that was switched off: grey and a little thinner
        s.v += (1 - s.v) * Math.min(1, dt * 6);
        s.mat.color.copy(MUTED); s.mat.emissiveIntensity = 0;
        s.halo.userData.base.opacity = 0; s.mesh.scale.setScalar(0.85); s.hm.scale.setScalar(0.85);
        continue;
      }
      const dir = s.dir || 1, up = s.a * gl;
      s.v += (up - s.v) * Math.min(1, dt * 6);
      const hot = dir > 0 ? ACCENT : DOWN;
      const col = DNA.clone().lerp(hot, s.v);
      s.mat.color.copy(col); s.mat.emissiveIntensity = 0;
      s.halo.color.copy(hot); s.halo.userData.base.opacity = 0;
      const sc = dir > 0 ? 1 + s.v * 0.8 + s.v * Math.sin(t * 5 + s.centroid.x * 20) * 0.05 : 1 - s.v * 0.12;
      s.mesh.scale.setScalar(sc); s.hm.scale.setScalar(sc);
    }
    this.envMat.emissiveIntensity = 0;

    // highlighted part pulses softly
    const pulse = 0.5 + 0.5 * Math.sin((t - this.hl.t0) * 5);
    for (const layer of Object.values(this.fadeables)) {
      for (const m of layer) {
        const u = m.userData;
        if (!m.emissive || !u.emiCol0) continue;
        if (this.hl.part && u.part === this.hl.part) { m.emissive.set("#000000"); m.emissiveIntensity = 0; }
        else if (u.part) { m.emissive.copy(u.emiCol0); m.emissiveIntensity = u.emi0; }
      }
    }

    // CAR T cells orbit, then attach
    const show = this.tcellsOn || this.C.attach > 0.01;
    this.tcellGroup.visible = show && this.view !== "focus";
    if (show) {
      const cellR = this.size.cur * 1.04;
      this.tcells.forEach((c, i) => {
        const u = c.userData, A = this.C.attach;
        const orbit = u.base + t * u.speed * (1 - A * 0.9);
        const probe = 0.5 + 0.5 * Math.sin(t * 1.5 + i * 1.7);
        const rFree = cellR + 0.3 + 0.2 * (1 - probe); // close enough to stay inside the frame and clear of the title
        const rr = lerp(rFree, cellR + 0.15, ease(A));
        const lat = u.lat * (1 - A * 0.15), cl = Math.cos(lat);
        c.position.set(Math.cos(orbit) * cl * rr, Math.sin(lat) * rr, Math.sin(orbit) * cl * rr);
        // in the gene view, shrink away the T cells that sit between the camera and the nucleus
        const facing = c.position.clone().normalize().dot(this.camera.position.clone().normalize());
        const want = this.view === "dna" ? (facing > 0.1 ? 0 : 0.6) : 1;
        u.s = (u.s ?? 1) + (want - (u.s ?? 1)) * Math.min(1, dt * 6);
        c.scale.setScalar(Math.max(0.0001, u.s * (0.94 + 0.06 * Math.sin(t * 2 + i))));
      });
    }

    this.updateMarkers();
    this.updatePoke();
    this.dots.update(dt, this.time, this.dotsOn && this.view !== "focus" && !this.cmpControl);
    this.syncTwin();
    // live app: when nothing has changed since the last frame, draw nothing (the page then uses almost no power)
    if (this.onDemand) {
      const cp = this.camera.position, sig = `${cp.x.toFixed(4)},${cp.y.toFixed(4)},${cp.z.toFixed(4)}|${this.open.cur.toFixed(4)}|${this.cutCur.toFixed(4)}|${Object.values(this.layerOpacity).map((x) => x.toFixed(3)).join()}|${this.size.cur.toFixed(4)}|${this.dots.show.cur.toFixed(3)}|${this.dots.animating ? t : 0}|${this.pk ? t : 0}|${this.C.marker.toFixed(3)}|${this.tcellsOn ? t : 0}|${this.cmp ? this.cmp.spin.toFixed(3) : 0}|${this.hl.part}|${this.col.inner.getHexString()}|${this.mats.fill.color.getHexString()}`;
      if (sig === this.lastSig && this.wakeFrames <= 0) return;
      this.lastSig = sig; if (this.wakeFrames > 0) this.wakeFrames--;
    }
    this.updatePins();
    this.updateLens();
    this.composer.render();
    this.drawLens();
  }

  /** Part close-up labels: two tidy columns either side of the part, each tied to its point by a thin line, so none overlap or leave the screen. */
  layoutDetailLabels(items, w, h) {
    if (!items.length) { return; }
    const sp = new THREE.Spherical().setFromVector3(this.camera.position);
    const unit = h / (2 * Math.tan((this.camera.fov * Math.PI) / 360) * sp.radius), R = unit * 1.1, cx = w / 2;
    const pad = 16, gap = 46, top = Math.max(76, h * 0.14), bottom = h * 0.56;
    for (const side of [-1, 1]) {
      const col = items.filter((i) => (side < 0 ? i.sx < cx : i.sx >= cx)).sort((a, b) => a.sy - b.sy);
      let y = top;
      col.forEach((it, i) => { const want = clamp(it.sy - 17, top, bottom); y = i ? Math.max(want, y + gap) : want; it.ly = y; });
      const over = col.length ? col[col.length - 1].ly - (bottom - 34) : 0;
      if (over > 0) col.forEach((it) => { it.ly -= over; });
      for (const it of col) {
        const span = it.p.el.querySelector("span"), bw = span.offsetWidth || 160, bh = span.offsetHeight || 34;
        const lx = side < 0 ? clamp(cx - R - 28 - bw, pad, w - bw - pad) : clamp(cx + R + 28, pad, w - bw - pad);
        it.p.el.style.setProperty("--dx", `${(lx - it.sx).toFixed(1)}px`); it.p.el.style.setProperty("--dy", `${(it.ly - it.sy).toFixed(1)}px`);
        const ex = side < 0 ? lx + bw : lx;
        const L = it.p.line; L.style.display = "";
        L.setAttribute("x1", it.sx.toFixed(1)); L.setAttribute("y1", it.sy.toFixed(1)); L.setAttribute("x2", ex.toFixed(1)); L.setAttribute("y2", (it.ly + bh / 2).toFixed(1));
      }
    }
  }

  updatePins() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const v = new THREE.Vector3(), camN = this.camera.position.clone().normalize();
    const c = this.cutCur, stack = [];
    let fr = null;
    const dl = [];
    const SLOT = { up0: [0.057, 0.3, "r"], up1: [0.057, 0.043, "r"], down0: [0.686, 0.114, "l"], down1: [0.714, 0.743, "l"] };
    const CMP_SLOT = { up1: [0.569, 0.288, "l"], up0: [0.569, 0.404, "l"], down1: [0.569, 0.615, "l"] };
    for (const p of this.pins) {
      if (p.call) {
        const on = p.views.includes(this.view) && !this.focusGene && this.open.cur > 0.6;
        p.el.classList.toggle("on", on); p.line.style.display = on ? "" : "none";
        if (!on) continue;
        fr = fr || this.frameRect();
        const sl = this.cmp ? CMP_SLOT[p.slot] : SLOT[p.slot];
        if (!sl) { p.el.classList.remove("on"); p.line.style.display = "none"; continue; }
        const [bx0, by0, side] = sl, bx = fr.x + bx0 * fr.F, by = fr.y + by0 * fr.F;
        p.el.style.transform = `translate(${bx.toFixed(1)}px, ${by.toFixed(1)}px)`;
        const bw = p.bw || (p.bw = p.el.firstElementChild.offsetWidth) || 150, bh = p.el.firstElementChild.offsetHeight || 34;
        // the leader runs to where this gene's protein works: its own dot on the cell. With no location (or before the dots land) there is no line.
        const tgt = this.dotWorld(p.gene, this._cw || (this._cw = new THREE.Vector3()));
        if (!tgt || this.dots.show.cur < 0.5) { p.line.style.display = "none"; continue; }
        v.copy(tgt).project(this.camera);
        const ax = (v.x * 0.5 + 0.5) * w, ay = (-v.y * 0.5 + 0.5) * h;
        p.line.setAttribute("x1", (side === "r" ? bx + bw : bx).toFixed(1)); p.line.setAttribute("y1", (by + bh / 2).toFixed(1));
        p.line.setAttribute("x2", ax.toFixed(1)); p.line.setAttribute("y2", ay.toFixed(1));
        continue;
      }
      let ok = p.views.includes(this.view);
      if (p.id === "dna" && this.pins.some((q) => q.gene)) ok = false;
      if (p.mito && w < 520) ok = false;
      if (p.gene && !p.always) ok = ok && this.C.marker > 0.5;
      if (!ok) { p.el.classList.remove("on"); continue; }
      if (p.detail) {
        const on = ok && this.focusPart === p.detail && this.layerOpacity.detail > 0.6;
        if (!on) { p.el.classList.remove("on"); if (p.line) p.line.style.display = "none"; continue; }
        v.copy(p.pos).applyMatrix4(this.details.root.matrixWorld).project(this.camera);
        const sx = (v.x * 0.5 + 0.5) * w, sy = (-v.y * 0.5 + 0.5) * h;
        p.el.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`;
        p.el.classList.add("on");
        if (!p.line) p.line = this.makeLine();
        dl.push({ p, sx, sy });
        continue;
      }
      if (p.gene) v.copy(p.strand.centroid).applyMatrix4(this.nucRoot.matrixWorld);
      else if (p.mito) {
        const m = this.mitos.find((mm) => { const q = mm.position.clone().applyMatrix4(this.cell.matrixWorld); return !(q.x > c && q.y > c && q.z > c) && q.normalize().dot(camN) > 0.1; });
        if (!m) { p.el.classList.remove("on"); continue; }
        v.copy(m.position).applyMatrix4(this.cell.matrixWorld);
      } else { v.copy(p.pos); v.applyMatrix4(p.nuc ? this.nucRoot.matrixWorld : this.cell.matrixWorld); }
      const facing = v.clone().normalize().dot(camN);
      let hidden = p.id === "marker" ? facing < 0.1 : facing < -0.5;
      if (p.gene) { // a gene inside the nucleus, seen through the cut-away corner: hidden only when well behind the nucleus centre (the cell was turned away)
        const nc = this._nc || (this._nc = new THREE.Vector3());
        nc.setFromMatrixPosition(this.nucRoot.matrixWorld);
        hidden = this.camera.position.distanceTo(v) > this.camera.position.distanceTo(nc) + 0.45;
      }
      v.project(this.camera);
      const sx = (v.x * 0.5 + 0.5) * w, sy = (-v.y * 0.5 + 0.5) * h;
      p.el.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`;
      p.el.classList.toggle("on", !hidden);
      p.el.classList.toggle("flip", (v.x * 0.5 + 0.5) > 0.62);
      if (p.gene) p.el.style.setProperty("--k", p.strand.muted ? "0" : (p.strand.v * (p.strand.dir || 1)).toFixed(2));
      if (p.gene && !hidden) stack.push({ p, sx, sy });
    }
    this.layoutDetailLabels(dl, w, h);
    // gene labels that land on top of each other are moved down, so every one can be read
    stack.sort((a, b) => a.sy - b.sy);
    for (let i = 1; i < stack.length; i++) {
      const a = stack[i - 1], b = stack[i];
      if (b.sy - a.sy < 28 && Math.abs(b.sx - a.sx) < 150) { b.sy = a.sy + 28; b.p.el.style.transform = `translate(${b.sx.toFixed(1)}px, ${b.sy.toFixed(1)}px)`; }
    }
  }
}

// every public call that can change the picture wakes the renderer, so on-demand drawing never misses a change
for (const name of ["setView", "setGenes", "setStyle", "setTargets", "setAfter", "poke", "focus", "unfocus", "setOpen", "setMarkersVisible", "setTCells", "setMarkerLabel", "zoomTo", "setFit", "setGeneDots", "setDotMode", "clearGeneDots", "showGene", "setCompare", "resize", "pause", "highlight"]) {
  const f = CellScene.prototype[name]; if (!f) continue;
  CellScene.prototype[name] = function (...a) { this.wake(); return f.apply(this, a); };
}
