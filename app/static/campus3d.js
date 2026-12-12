// Research Compass · 荔园 3D 背景
// 依据深圳大学粤海校区的实景照片建模：汇智楼（图书馆南馆）、时光广场日晷、荔枝林与杜鹃山。
// 参考照片见 app/static/img/campus/（来源与授权见 docs/09-campus-3d-background.md）。
// 只做视觉背景：不参与任何数据、请求或交互逻辑；WebGL 不可用时自动退回静态渐变。
import * as THREE from "./vendor/three.module.min.js";

const query = location.search;
const reduced = !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);
const muted = /[?&]motion=(0|off|never)\b/.test(query);
const forced = /[?&]motion=(1|on|always)\b/.test(query);
// 自动化环境（Playwright 等）默认只渲染静帧，保证截图稳定；?motion=1 可强制开启动画。
const automated = navigator.webdriver === true;
const live = !reduced && !muted && (forced || !automated);

// 固定种子的伪随机，保证每次渲染出的场景完全一致
let seed = 20261205;
const rnd = () => (seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296;
const range = (a, b) => a + (b - a) * rnd();

function canvasTexture(w, h, draw, repeat) {
  const node = document.createElement("canvas");
  node.width = w;
  node.height = h;
  draw(node.getContext("2d"), w, h);
  const texture = new THREE.CanvasTexture(node);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  if (repeat) { texture.wrapS = texture.wrapT = THREE.RepeatWrapping; texture.repeat.set(repeat[0], repeat[1]); }
  return texture;
}

const shade = (hex, k) => {
  const c = new THREE.Color(hex);
  return "#" + c.multiplyScalar(k).getHexString();
};

// 平滑值噪声：给地面与山体做大尺度的明暗起伏，打破贴图重复
const hash = (x, y) => { const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return n - Math.floor(n); };
const noise = (x, y) => {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
};
const fbm = (x, y) => noise(x, y) * 0.55 + noise(x * 2.3 + 7.1, y * 2.3 - 3.4) * 0.3 + noise(x * 5.1 - 2.2, y * 5.1 + 9.7) * 0.15;

// 起伏的团状树冠：细分二十面体 + 径向扰动，再按位置合并法线，得到柔和的明暗过渡
function blobGeometry(detail, wobble, squash) {
  const geometry = new THREE.IcosahedronGeometry(1, detail);
  const pos = geometry.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const bump = Math.sin(v.x * 4.3 + 1.7) * Math.cos(v.y * 3.9 - 0.6) + Math.sin(v.z * 5.1 + v.x * 2.2) * 0.8 + Math.cos(v.z * 7.3 - v.y * 4.1) * 0.5;
    v.multiplyScalar(1 + wobble * bump * 0.5);
    v.y *= squash;
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  const key = p => Math.round(p.x * 400) + "," + Math.round(p.y * 400) + "," + Math.round(p.z * 400);
  const sum = new Map();
  const p = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), n = new THREE.Vector3();
  for (let i = 0; i < pos.count; i += 3) {
    for (let k = 0; k < 3; k++) p[k].fromBufferAttribute(pos, i + k);
    n.copy(e1.subVectors(p[1], p[0]).cross(e2.subVectors(p[2], p[0])));
    for (let k = 0; k < 3; k++) {
      const id = key(p[k]);
      const acc = sum.get(id);
      if (acc) acc.add(n); else sum.set(id, n.clone());
    }
  }
  const normal = geometry.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    n.copy(sum.get(key(v))).normalize();
    normal.setXYZ(i, n.x, n.y, n.z);
  }
  // 顶点色：底部压暗、顶部提亮，让树冠自带体积感（与实例颜色相乘）
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const k = 0.7 + 0.42 * THREE.MathUtils.smoothstep(pos.getY(i), -0.8 * squash, 0.95 * squash);
    colors[i * 3] = colors[i * 3 + 1] = colors[i * 3 + 2] = k;
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geometry;
}

// 棕榈的一片羽状叶：沿长度下垂、中间起脊的窄带，宽度中段最大；uv 横向铺满叶面
function frondGeometry() {
  const seg = 12, positions = [], uvs = [], indices = [];
  for (let i = 0; i <= seg; i++) {
    const t = i / seg;
    const droop = t * t * 0.42 + t * t * t * 0.26;
    const w = 0.2 * Math.sin(Math.PI * Math.pow(t, 0.72) * 0.94 + 0.08);
    positions.push(-w, -droop - w * 0.55, t, 0, -droop, t, w, -droop - w * 0.55, t);
    uvs.push(0, t, 0.5, t, 1, t);
  }
  for (let i = 0; i < seg; i++) {
    const a = i * 3;
    indices.push(a, a + 3, a + 1, a + 1, a + 3, a + 4, a + 1, a + 4, a + 2, a + 2, a + 4, a + 5);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

// 主楼正立面的窗组：每排四组 [组起点 x, 窗数]，局部坐标 x∈[0,30]、y∈[0,21]；贴图水渍与墙体开洞共用
const FACADE_ROWS = [
  [[1.8, 2], [8.6, 3], [15.5, 4], [22.4, 3]],
  [[2.6, 2], [9.4, 3], [16.3, 3], [21.6, 2]],
  [[1.8, 3], [8.6, 2], [15.5, 3], [22.4, 2]],
  [[2.6, 4], [9.4, 2], [16.3, 4], [23.2, 2]]
];
const FACADE_ROW_Y = 12.1, FACADE_FLOOR = 2.0;

/* ---------- 建模工具：确定性随机、噪声、按材质合批、顶点色 ---------- */
// 32 位确定性随机（mulberry32）：同一个种子每次渲染出的细节完全一致
const mulberry = seed0 => {
  let t = seed0 | 0;
  return () => {
    t = t + 1831565813 | 0;
    let e = Math.imul(t ^ t >>> 15, 1 | t);
    e = e + Math.imul(e ^ e >>> 7, 61 | e) ^ e;
    return ((e ^ e >>> 14) >>> 0) / 4294967296;
  };
};

// 二维 simplex 噪声（种子化排列表）：给山体、树冠、石块做起伏
function makeSimplex(seed0) {
  const rand = mulberry(seed0);
  const perm = new Uint8Array(256);
  for (let i = 0; i < 256; i++) perm[i] = i;
  for (let i = 255; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const c = perm[i]; perm[i] = perm[j]; perm[j] = c; }
  const p = new Uint8Array(512);
  for (let i = 0; i < 512; i++) p[i] = perm[i & 255];
  const grad = [1, 1, -1, 1, 1, -1, -1, -1, 1, 0, -1, 0, 0, 1, 0, -1];
  const F2 = 0.5 * (Math.sqrt(3) - 1), G2 = (3 - Math.sqrt(3)) / 6;
  return (x, y) => {
    const s = (x + y) * F2, i = Math.floor(x + s), j = Math.floor(y + s), t = (i + j) * G2;
    const x0 = x - (i - t), y0 = y - (j - t), i1 = x0 > y0 ? 1 : 0, j1 = x0 > y0 ? 0 : 1;
    const x1 = x0 - i1 + G2, y1 = y0 - j1 + G2, x2 = x0 - 1 + 2 * G2, y2 = y0 - 1 + 2 * G2;
    const ii = i & 255, jj = j & 255;
    let n = 0, t0 = 0.5 - x0 * x0 - y0 * y0;
    if (t0 > 0) { const g = (p[ii + p[jj]] & 7) * 2; t0 *= t0; n += t0 * t0 * (grad[g] * x0 + grad[g + 1] * y0); }
    let t1 = 0.5 - x1 * x1 - y1 * y1;
    if (t1 > 0) { const g = (p[ii + i1 + p[jj + j1]] & 7) * 2; t1 *= t1; n += t1 * t1 * (grad[g] * x1 + grad[g + 1] * y1); }
    let t2 = 0.5 - x2 * x2 - y2 * y2;
    if (t2 > 0) { const g = (p[ii + 1 + p[jj + 1]] & 7) * 2; t2 *= t2; n += t2 * t2 * (grad[g] * x2 + grad[g + 1] * y2); }
    return 70 * n;
  };
}
const fbm2 = (n, x, y, octaves = 4, lacunarity = 2, gain = 0.5) => {
  let amp = 1, freq = 1, sum = 0, norm = 0;
  for (let i = 0; i < octaves; i++) { sum += amp * n(x * freq, y * freq); norm += amp; amp *= gain; freq *= lacunarity; }
  return sum / norm;
};

// 顶点色：整块填一个颜色，或按位置/法线逐顶点上色（用于自带的明暗过渡与环境遮蔽）
const fillColor = (geometry, hex) => {
  const c = new THREE.Color(hex), n = geometry.attributes.position.count, arr = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { arr[i * 3] = c.r; arr[i * 3 + 1] = c.g; arr[i * 3 + 2] = c.b; }
  geometry.setAttribute("color", new THREE.BufferAttribute(arr, 3));
  return geometry;
};
const tintColor = (geometry, hex) => {
  const c = new THREE.Color(hex), attr = geometry.attributes.color;
  if (!attr) return fillColor(geometry, hex);
  for (let i = 0; i < attr.count; i++) attr.setXYZ(i, attr.getX(i) * c.r, attr.getY(i) * c.g, attr.getZ(i) * c.b);
  return geometry;
};
const paint = (geometry, fn) => {
  const pos = geometry.attributes.position, nor = geometry.attributes.normal, arr = new Float32Array(pos.count * 3), c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    fn(c, pos.getX(i), pos.getY(i), pos.getZ(i), nor ? nor.getY(i) : 1);
    arr[i * 3] = c.r; arr[i * 3 + 1] = c.g; arr[i * 3 + 2] = c.b;
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(arr, 3));
  return geometry;
};
// 竖向渐变：底部压暗、顶部提亮，零件自带一点环境遮蔽
const gradient = (geometry, y0, y1, k0 = 0.8, k1 = 1) => paint(geometry, (c, x, y) => {
  c.setScalar(k0 + (k1 - k0) * THREE.MathUtils.smoothstep(y, y0, y1));
});

// 合并几何：只保留 position / normal / uv / color，全部转成非索引
function mergeGeometries(list) {
  const names = ["position", "normal", "uv", "color"];
  const parts = { position: [], normal: [], uv: [], color: [] };
  let total = 0;
  for (const item of list) {
    const geo = item.index ? item.toNonIndexed() : item;
    const count = geo.attributes.position.count;
    total += count;
    for (const name of names) {
      const attr = geo.attributes[name];
      if (attr && attr.array instanceof Float32Array) parts[name].push(attr.array);
      else {
        const fill = new Float32Array(count * (name === "uv" ? 2 : 3));
        if (name === "color") fill.fill(1);
        parts[name].push(fill);
      }
    }
  }
  const merged = new THREE.BufferGeometry();
  for (const name of names) {
    const size = name === "uv" ? 2 : 3, out = new Float32Array(total * size);
    let offset = 0;
    for (const arr of parts[name]) { out.set(arr, offset); offset += arr.length; }
    merged.setAttribute(name, new THREE.BufferAttribute(out, size));
  }
  return merged;
}

// 按材质合批的构建器：零件先旋转、再缩放、最后平移；每种材质最后合并成一个网格，
// 细节可以堆得很密而绘制调用数不变
class Batcher {
  constructor() { this.groups = new Map(); }
  add(material, geometry, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1, color = 0xffffff) {
    const geo = geometry.index ? geometry.toNonIndexed() : geometry.clone();
    if (rx || ry || rz) geo.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(rx, ry, rz)));
    if (sx !== 1 || sy !== 1 || sz !== 1) geo.scale(sx, sy, sz);
    geo.translate(x, y, z);
    if (color !== 0xffffff) tintColor(geo, color);      // 已有顶点色就相乘（保留渐变），没有就整块填色
    if (!this.groups.has(material)) this.groups.set(material, []);
    this.groups.get(material).push(geo);
    return this;
  }
  // 常用零件的简写
  box(material, w, h, d, x, y, z, ry = 0, color = 0xffffff) {
    return this.add(material, new THREE.BoxGeometry(w, h, d), x, y, z, 0, ry, 0, 1, 1, 1, color);
  }
  cyl(material, rTop, rBottom, h, x, y, z, seg = 12, rx = 0, rz = 0, color = 0xffffff) {
    return this.add(material, new THREE.CylinderGeometry(rTop, rBottom, h, seg), x, y, z, rx, 0, rz, 1, 1, 1, color);
  }
  build(parent, cast = true, receive = true) {
    for (const [material, list] of this.groups) {
      const node = new THREE.Mesh(mergeGeometries(list), material);
      node.castShadow = cast;
      node.receiveShadow = receive;
      parent.add(node);
    }
    this.groups.clear();
    return parent;
  }
}

// 噪声位移的二十面体：石块、树冠、灌木都用它，平直着色读作低模的自然物
function lumpGeometry(seed0, detail = 1, squash = 0.74, rough = 0.26, tintLow = 0.6, tintHigh = 1.06) {
  const n = makeSimplex(seed0), geometry = new THREE.IcosahedronGeometry(1, detail);
  const pos = geometry.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const k = 1 + rough * n(v.x * 1.3 + v.z * 0.7, v.y * 1.3 - v.z * 0.5) + rough * 0.55 * n(v.z * 2.1 - v.x * 0.6 + 9, v.y * 2.1 + 3);
    v.multiplyScalar(k);
    v.y *= squash;
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  geometry.computeVertexNormals();                    // 二十面体是非索引几何，得到的是面法线
  paint(geometry, (c, x, y, z) => c.setScalar(tintLow + (tintHigh - tintLow) * THREE.MathUtils.smoothstep(y, -0.7 * squash, 0.95 * squash)));
  return geometry;
}

// 叠锥的针叶树：每层一圈顶点，层与层之间收腰，顶点色做明暗
function coniferGeometry(tiers = 6, sides = 8, seed0 = 7) {
  const rand = mulberry(seed0), positions = [], colors = [], indices = [];
  for (let i = 0; i < tiers; i++) {
    const a = i / (tiers - 1), y = 1.4 + 7.2 * a, r = 3 - 1.5 * a, h = 0.35 + 2.75 * Math.pow(1 - a, 1.05), d = 0.52 - 0.24 * a, u = i * 1.9;
    const first = positions.length / 3;
    for (let k = 0; k < sides; k++) { const p = u + k / sides * Math.PI * 2; positions.push(Math.cos(p) * r * 0.2, y + h, Math.sin(p) * r * 0.2); colors.push(0.62, 0.62, 0.62); }
    for (let k = 0; k < sides; k++) {
      const p = u + k / sides * Math.PI * 2, wide = k % 2 === 0, rr = r * (wide ? 1 : 0.74), yy = wide ? 1 : 0.82;
      positions.push(Math.cos(p) * rr, y - (wide ? d : 0), Math.sin(p) * rr); colors.push(yy, yy, yy);
    }
    const skirt = positions.length / 3;
    for (let k = 0; k < sides; k++) { const p = (first + sides + k) * 3; positions.push(positions[p], positions[p + 1], positions[p + 2]); colors.push(0.5, 0.5, 0.5); }
    positions.push(0, y + h * 0.14, 0); colors.push(0.42, 0.42, 0.42);
    const tip = skirt + sides;
    for (let k = 0; k < sides; k++) {
      const p = first + k, q = first + (k + 1) % sides, s0 = first + sides + k, s1 = first + sides + (k + 1) % sides;
      indices.push(p, s0, q, q, s0, s1, s0, skirt + k, s1, s1, skirt + k, skirt + (k + 1) % sides, s0, tip, skirt + k);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  void rand;
  return geometry;
}

const pick = (list, rand = rnd) => list[Math.floor(rand() * list.length)];
export function startCampus3D() {
  // 工作台里挂在主区后面；独立的预览页（campus-preview.html）里铺满整个窗口。
  const host = document.querySelector(".main-shell") || document.body;
  if (!host) return null;
  const standalone = host === document.body;

  const canvas = document.createElement("canvas");
  canvas.id = "campus-canvas";
  if (standalone) canvas.classList.add("standalone");
  canvas.setAttribute("aria-hidden", "true");
  host.prepend(canvas);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch (error) {
    canvas.remove();
    document.documentElement.classList.add("campus-fallback");
    return null;
  }

  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;   // 场景是静态的，阴影只需算一次
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  let pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(pixelRatio);

  /* ---------- 时间：太阳位置、天空与光照都按 ?time= 推算 ---------- */
  // 约定：+z 为南、-z 为北、+x 为东；纬度取深圳 22.5°N；日期默认 11 月中旬（太阳赤纬 -17°），
  // 这样晷影落在日晷朝南的正面。?time=14.5 或 ?time=14:30 指定真太阳时，?decl=-17 指定赤纬。
  const timeMatch = /[?&]time=([0-9.]+)(?::([0-9]+))?/.exec(query);
  const solarHour = timeMatch
    ? Math.min(18.5, Math.max(5.5, Number(timeMatch[1]) + (timeMatch[2] ? Number(timeMatch[2]) / 60 : 0)))
    : 14.5;
  const declMatch = /[?&]decl=(-?[0-9.]+)/.exec(query);
  const LAT = 22.5 * Math.PI / 180;
  const DECL = (declMatch ? Number(declMatch[1]) : -17) * Math.PI / 180;
  const HOUR_ANGLE = (solarHour - 12) * 15 * Math.PI / 180;
  const sunDir = new THREE.Vector3(
    -Math.cos(DECL) * Math.sin(HOUR_ANGLE),                                                        // 东为 +x：上午时角为负
    Math.sin(LAT) * Math.sin(DECL) + Math.cos(LAT) * Math.cos(DECL) * Math.cos(HOUR_ANGLE),
    Math.sin(LAT) * Math.cos(DECL) * Math.cos(HOUR_ANGLE) - Math.cos(LAT) * Math.sin(DECL)         // 南为 +z：正午太阳在南侧
  ).normalize();
  const sunElevation = Math.asin(sunDir.y);                              // 太阳高度角
  const sunAzimuth = Math.atan2(sunDir.z, sunDir.x);
  const day = THREE.MathUtils.smoothstep(sunElevation, -0.06, 0.42);     // 0 晨昏 → 1 白昼
  const mixHex = (a, b, t) => "#" + new THREE.Color(a).lerp(new THREE.Color(b), t).getHexString();
  const skyZenith = mixHex(0x25324f, 0x3d6fa3, day);
  const skyMid = mixHex(0x59607e, 0x6f9bc4, day);
  const skyLow = mixHex(0xa98a8a, 0x9dbcd8, day);
  const skyHorizon = mixHex(0xe6a777, 0xcbdde8, day);
  const sunGlow = `rgba(255,${Math.round(176 + 64 * day)},${Math.round(112 + 118 * day)},${(0.8 - 0.4 * day).toFixed(2)})`;
  renderer.toneMappingExposure = 0.88 + 0.1 * (1 - day);                // 整体压低曝光，避免高光发白

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(new THREE.Color(skyHorizon), 300, 1500);
  const camera = new THREE.PerspectiveCamera(42, 1.33, 0.5, 3000);

  /* ---------- 环境反射（天空 + 地面），整体压暗以突出日光与阴影的对比 ---------- */
  const envTexture = canvasTexture(512, 256, (ctx, w, h) => {
    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, skyZenith);
    sky.addColorStop(0.42, skyMid);
    sky.addColorStop(0.5, skyHorizon);
    sky.addColorStop(0.52, mixHex(0x2c2f2a, 0x5d6b55, day));
    sky.addColorStop(1, mixHex(0x1c1f1b, 0x3d4738, day));
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);
  });
  envTexture.mapping = THREE.EquirectangularReflectionMapping;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(envTexture).texture;
  pmrem.dispose();

  /* ---------- 光照：太阳方向、颜色与强度都由时间推算 ---------- */
  const sun = new THREE.DirectionalLight(mixHex(0xff8f45, 0xfff2dc, THREE.MathUtils.smoothstep(sunElevation, 0.02, 0.5)), 1.2 + 1.7 * day);
  sun.position.set(0, 0, 12).addScaledVector(sunDir, 220);
  sun.target.position.set(0, 0, 12);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  const shadowCam = sun.shadow.camera;
  shadowCam.left = -110; shadowCam.right = 110; shadowCam.top = 110; shadowCam.bottom = -110;
  shadowCam.near = 40; shadowCam.far = 440;
  sun.shadow.bias = -0.0002;
  sun.shadow.normalBias = 0.08;
  scene.add(sun, sun.target);
  scene.add(new THREE.HemisphereLight(mixHex(0x8d98b5, 0xcfe3fa, day), mixHex(0x45453f, 0x8d9c7c, day), 0.24 + 0.2 * day));

  /* ---------- 天空：着色器渐变 + 太阳光晕 + 噪声云 ---------- */
  // 颜色按时间推算；与原来的画布天空一样不做色调映射，只做线性到 sRGB 的转换
  const skyUniforms = {
    uTop: { value: new THREE.Color(skyZenith) },
    uMid: { value: new THREE.Color(skyMid) },
    uLow: { value: new THREE.Color(skyLow) },
    uHorizon: { value: new THREE.Color(skyHorizon) },
    uSunDir: { value: sunDir.clone() },
    uSunCol: { value: new THREE.Color(mixHex(0xffb26a, 0xfff6e6, day)) },
    uCloud: { value: 0.3 + 0.5 * day },
    uTime: { value: 0 }
  };
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(2000, 48, 24),
    new THREE.ShaderMaterial({
      uniforms: skyUniforms,
      vertexShader: [
        "varying vec3 vDir;",
        "void main() {",
        "  vDir = position;",
        "  vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
        "  gl_Position = p.xyww;",                                  // 贴在远裁剪面上，永远在最远处
        "}"
      ].join("\n"),
      fragmentShader: [
        "uniform vec3 uTop, uMid, uLow, uHorizon, uSunDir, uSunCol;",
        "uniform float uCloud, uTime;",
        "varying vec3 vDir;",
        "float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }",
        "float vnoise(vec2 p) {",
        "  vec2 i = floor(p), f = fract(p);",
        "  f = f * f * (3.0 - 2.0 * f);",
        "  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);",
        "}",
        "float fbm(vec2 p) {",
        "  float a = 0.5, s = 0.0;",
        "  for (int i = 0; i < 4; i++) { s += a * vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }",
        "  return s;",
        "}",
        "void main() {",
        "  vec3 d = normalize(vDir);",
        "  float h = max(d.y, 0.0);",
        "  vec3 col = mix(uHorizon, uLow, smoothstep(0.0, 0.10, h));",
        "  col = mix(col, uMid, smoothstep(0.06, 0.34, h));",
        "  col = mix(col, uTop, smoothstep(0.26, 0.88, h));",
        "  col = mix(col, uHorizon, smoothstep(0.0, -0.10, d.y));",     // 地平线以下与雾色衔接
        "  float s = max(dot(d, normalize(uSunDir)), 0.0);",
        "  col += uSunCol * (pow(s, 900.0) * 2.2 + pow(s, 64.0) * 0.28 + pow(s, 8.0) * 0.09);",
        "  vec2 cp = d.xz / (d.y + 0.22) * 1.5 + vec2(uTime * 0.004, uTime * 0.0015);",
        "  float cl = smoothstep(0.50, 0.84, fbm(cp) + 0.12 * fbm(cp * 3.1 + 4.0));",
        "  cl *= smoothstep(0.03, 0.22, d.y) * (1.0 - smoothstep(0.52, 0.9, d.y));",
        "  vec3 cloudCol = mix(uHorizon, vec3(1.0), 0.6);",
        "  col = mix(col, cloudCol, cl * uCloud);",
        "  gl_FragColor = vec4(col, 1.0);",
        "  #include <colorspace_fragment>",
        "}"
      ].join("\n"),
      side: THREE.BackSide,
      depthWrite: false,
      fog: false
    })
  );
  scene.add(sky);
  /* ---------- 贴图 ---------- */
  const grassTexture = canvasTexture(512, 512, (ctx, w, h) => {
    ctx.fillStyle = "#71875a";
    ctx.fillRect(0, 0, w, h);
    // 大块深浅斑块，打破贴图重复
    for (let i = 0; i < 70; i++) {
      const x = range(0, w), y = range(0, h), r = range(30, 96);
      const patch = ctx.createRadialGradient(x, y, 0, x, y, r);
      patch.addColorStop(0, i % 2 ? "rgba(138,160,106,.3)" : "rgba(86,104,68,.3)");
      patch.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = patch;
      ctx.fillRect(x - r, y - r, r * 2, r * 2);
    }
    // 草叶：短促的竖向笔触，色相在黄绿与深绿之间
    for (let i = 0; i < 9000; i++) {
      ctx.fillStyle = shade(i % 3 ? "#7c945f" : i % 3 === 0 ? "#627a4e" : "#93a66c", range(0.85, 1.12));
      ctx.fillRect(range(0, w), range(0, h), 1.3, range(3, 8));
    }
    // 修剪条纹：沿一个方向的浅色带
    ctx.fillStyle = "rgba(156,186,114,.1)";
    for (let x = 0; x < w; x += w / 4) ctx.fillRect(x, 0, w / 8, h);
  }, [90, 90]);

  const drawPaving = (ctx, w, h) => {
    ctx.fillStyle = "#bdb6aa";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 1400; i++) {
      ctx.fillStyle = shade("#b3ac9f", range(0.92, 1.1));
      ctx.fillRect(range(0, w), range(0, h), range(2, 6), range(2, 6));
    }
    ctx.strokeStyle = "rgba(90,84,76,.5)";
    ctx.lineWidth = 2;
    for (let i = 0; i <= 4; i++) {
      ctx.beginPath(); ctx.moveTo(i * w / 4, 0); ctx.lineTo(i * w / 4, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * h / 4); ctx.lineTo(w, i * h / 4); ctx.stroke();
    }
  };
  const pavingTexture = canvasTexture(256, 256, drawPaving, [8, 32]);
  const deckTexture = canvasTexture(256, 256, drawPaving, [16, 3]);   // 二层平台面

  // 时光广场的圆形铺装：同心环 + 放射缝
  const roundTexture = canvasTexture(512, 512, (ctx, w, h) => {
    const cx = w / 2, cy = h / 2;
    ctx.fillStyle = "#bab3a7";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 1600; i++) {
      ctx.fillStyle = shade("#b0a99d", range(0.92, 1.1));
      ctx.fillRect(range(0, w), range(0, h), range(2, 7), range(2, 7));
    }
    ctx.strokeStyle = "rgba(90,84,76,.55)";
    for (let r = 34; r < 256; r += 30) {
      ctx.lineWidth = r % 60 === 34 ? 3 : 1.5;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.lineWidth = 1.5;
    for (let i = 0; i < 24; i++) {
      const a = i / 24 * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * 124, cy + Math.sin(a) * 124);
      ctx.lineTo(cx + Math.cos(a) * 250, cy + Math.sin(a) * 250);
      ctx.stroke();
    }
  });

  // 汇智楼主体：米白墙面。窗洞与圆形窗改为真实几何开洞（见下面的墙体造型），贴图只负责墙面质感与分缝
  const creamFacade = canvasTexture(1024, 640, (ctx, w, h) => {
    const wall = ctx.createLinearGradient(0, 0, 0, h);
    wall.addColorStop(0, "#f1e9da");
    wall.addColorStop(0.6, "#e9dfcd");
    wall.addColorStop(1, "#d5c9b4");
    ctx.fillStyle = wall;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 500; i++) {
      ctx.fillStyle = shade("#ece4d6", range(0.97, 1.03));
      ctx.fillRect(range(0, w), range(0, h), range(6, 26), range(4, 14));
    }
    // 分缝：竖缝落在窗组之间，横缝落在层间
    ctx.strokeStyle = "rgba(150,138,120,.3)";
    ctx.lineWidth = 2;
    for (const x of [5.2, 12.05, 21.1]) { ctx.beginPath(); ctx.moveTo(x / 30 * w, 0); ctx.lineTo(x / 30 * w, h); ctx.stroke(); }
    for (const y of [11, 13, 15, 17, 19]) { const py = (1 - y / 21) * h; ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke(); }
    // 窗台下的水渍：每组窗台下方一段竖向淡痕；女儿墙下再随机挂几道
    FACADE_ROWS.forEach((groups, ri) => {
      const y = FACADE_ROW_Y + ri * FACADE_FLOOR - 0.4;
      for (const [gx, count] of groups) {
        const x = (gx + (count - 1) / 2 + 0.35) / 30 * w, half = (count - 1 + 0.5) / 2 / 30 * w;
        const top = (1 - y / 21) * h, bottom = (1 - (y - range(0.6, 1.3)) / 21) * h;
        const streak = ctx.createLinearGradient(0, top, 0, bottom);
        streak.addColorStop(0, "rgba(118,106,90,.11)");
        streak.addColorStop(1, "rgba(118,106,90,0)");
        ctx.fillStyle = streak;
        ctx.fillRect(x - half, top, half * 2, bottom - top);
        for (let k = 0; k < 3; k++) {                       // 窗台两端再各挂一道细痕
          const sx = x + (k % 2 ? 1 : -1) * half * range(0.5, 0.95), len = range(0.5, 1.5);
          const thin = ctx.createLinearGradient(0, top, 0, (1 - (y - len) / 21) * h);
          thin.addColorStop(0, "rgba(112,100,86,.13)");
          thin.addColorStop(1, "rgba(112,100,86,0)");
          ctx.fillStyle = thin;
          ctx.fillRect(sx, top, range(2, 5), (1 - (y - len) / 21) * h - top);
        }
      }
    });
    for (let i = 0; i < 26; i++) {
      const len = range(18, 92);
      const streak = ctx.createLinearGradient(0, 0, 0, len);
      streak.addColorStop(0, "rgba(110,98,84,.14)");
      streak.addColorStop(1, "rgba(110,98,84,0)");
      ctx.fillStyle = streak;
      ctx.fillRect(range(0, w), 0, range(3, 10), len);
    }
    const shadeTop = ctx.createLinearGradient(0, 0, 0, h * 0.07);
    shadeTop.addColorStop(0, "rgba(96,86,72,.3)");
    shadeTop.addColorStop(1, "rgba(96,86,72,0)");
    ctx.fillStyle = shadeTop;
    ctx.fillRect(0, 0, w, h * 0.07);
  }, [1 / 30, 1 / 21]);

  // 玻璃幕墙 + 竖向遮阳板；按立面尺寸设置重复次数，保证两翼的层高一致
  const makeCurtain = repeat => canvasTexture(512, 512, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, "#5f8092");
    g.addColorStop(0.5, "#4a6878");
    g.addColorStop(1, "#3d5564");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(255,255,255,.12)";
    for (let i = 0; i < 40; i++) ctx.fillRect(range(0, w), range(0, h), range(20, 90), range(8, 30));
    ctx.fillStyle = "#f4f1ea";
    for (let x = 0; x <= w; x += w / 8) ctx.fillRect(x - 5, 0, 10, h);
    ctx.fillStyle = "#ece7dd";
    for (let y = 0; y <= h; y += h / 4) ctx.fillRect(0, y - 6, w, 12);
  }, repeat);
  const curtainLeft = makeCurtain([3.75, 2.624]);   // 30 列；5 排玻璃各 1.92，落在左翼 10.55 起的白墙基座之上
  curtainLeft.offset.y = -0.374;                     // 让贴图横档与楼层横带对齐
  // 右翼的大格幕墙：白色框架把玻璃分成大块面板；入口玻璃厅用深色框
  const makePanel = (cols, rows, repeat, frame, bar) => canvasTexture(512, 512, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, "#4f7286");
    g.addColorStop(0.55, "#3f5d6e");
    g.addColorStop(1, "#33505f");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(255,255,255,.10)";
    for (let i = 0; i < 24; i++) ctx.fillRect(range(0, w), range(0, h), range(30, 120), range(10, 40));
    ctx.fillStyle = frame;
    const cw = w / cols, ch = h / rows;
    for (let i = 0; i <= cols; i++) ctx.fillRect(i * cw - bar / 2, 0, bar, h);
    for (let j = 0; j <= rows; j++) ctx.fillRect(0, j * ch - bar * 0.42, w, bar * 0.84);
  }, repeat);
  const panelTall = makePanel(2, 1, [4, 6], "#f2efe8", 28);   // 8 个开间 × 6 层
  const panelEntrance = makePanel(4, 1, [1, 1], "#2c3540", 14);

  const towerTexture = canvasTexture(128, 256, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, "#dfe8ef");
    g.addColorStop(1, "#b6c6d3");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(70,96,120,.5)";
    for (let y = 6; y < h; y += 10) for (let x = 6; x < w; x += 12) ctx.fillRect(x, y, 6, 5);
  }, [2, 6]);

  const hillTexture = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#52704a";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 1500; i++) {
      ctx.fillStyle = shade(i % 2 ? "#587a4e" : "#48683f", range(0.92, 1.08));
      ctx.beginPath();
      ctx.arc(range(0, w), range(0, h), range(3, 10), 0, Math.PI * 2);
      ctx.fill();
    }
  }, [40, 14]);

  // 树冠的明暗斑驳（接近白色，实际色相由实例颜色决定）：叶簇之间留暗缝，同时兼作凹凸贴图
  const drawLeaf = (ctx, w, h) => {
    ctx.fillStyle = "#b7c9ae";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 1500; i++) {
      ctx.fillStyle = shade(i % 3 ? "#dce8d2" : i % 3 === 0 ? "#9fb596" : "#f8fbf4", range(0.88, 1.06));
      ctx.beginPath();
      ctx.ellipse(range(0, w), range(0, h), range(3, 9), range(2, 5), range(0, Math.PI), 0, Math.PI * 2);
      ctx.fill();
    }
  };
  const leafTexture = canvasTexture(256, 256, drawLeaf, [3, 2]);
  const hedgeTexture = canvasTexture(256, 256, drawLeaf, [6, 1]);
  const barkTexture = canvasTexture(64, 128, (ctx, w, h) => {
    ctx.fillStyle = "#5e4c3d";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {
      ctx.fillStyle = shade(i % 2 ? "#47382c" : "#72604d", range(0.85, 1.15));
      ctx.fillRect(range(0, w), range(0, h), range(1, 3), range(6, 26));
    }
  }, [2, 3]);

  const palmBarkTexture = canvasTexture(64, 128, (ctx, w, h) => {
    ctx.fillStyle = "#8d7c68";
    ctx.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 8) {
      ctx.fillStyle = shade("#6f6152", range(0.85, 1.1));
      ctx.fillRect(0, y, w, 3);
    }
  }, [1, 6]);

  // 可平铺的水面法线贴图
  const waterNormal = (() => {
    const size = 128;
    // 固定的整数波数与相位（不用随机数，避免扰动后面树木与天际线的布局）
    const waves = [[3, 2, 0.4, 1], [-2, 5, 1.9, 0.8], [5, -4, 3.1, 0.6], [7, 3, 0.9, 0.45], [-6, -5, 2.3, 0.4], [9, -7, 4.2, 0.3],
      [-8, 6, 5.1, 0.28], [11, 4, 1.3, 0.22], [-12, -3, 2.7, 0.2], [4, 13, 0.2, 0.18], [-14, 9, 3.6, 0.15], [15, -11, 4.8, 0.13]];
    const height = new Float32Array(size * size);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const u = x / size * Math.PI * 2, v = y / size * Math.PI * 2;
      let s = 0;
      for (const [kx, ky, phase, amp] of waves) s += Math.sin(u * kx + v * ky + phase) * amp;
      height[y * size + x] = s;
    }
    const node = document.createElement("canvas");
    node.width = node.height = size;
    const ctx = node.getContext("2d");
    const image = ctx.createImageData(size, size);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const at = (xx, yy) => height[((yy + size) % size) * size + ((xx + size) % size)];
      const dx = (at(x + 1, y) - at(x - 1, y)) * 1.6;
      const dy = (at(x, y + 1) - at(x, y - 1)) * 1.6;
      const len = Math.hypot(dx, dy, 1);
      const i = (y * size + x) * 4;
      image.data[i] = (-dx / len * 0.5 + 0.5) * 255;
      image.data[i + 1] = (-dy / len * 0.5 + 0.5) * 255;
      image.data[i + 2] = (1 / len * 0.5 + 0.5) * 255;
      image.data[i + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    const texture = new THREE.CanvasTexture(node);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(6, 3);
    return texture;
  })();

  // 日晷尺寸：盘面半径 4.0，指针在盘面上方 1.8——时角线 x = L·tan H 要落在盘内（60° 的弦在 x = 3.1）
  const DIAL_R = 4.1, FACE_R = 4.0, GNOMON_L = 1.8, DIAL_Y = 3.6;
  // 日晷表盘（极地式）：时角线是一组平行弦（x = L·tan H），十二时辰落在盘沿上各自的弦上
  const dialTexture = canvasTexture(512, 512, (ctx, w, h) => {
    const cx = w / 2, cy = h / 2, k = GNOMON_L / FACE_R * (w / 2), RIM = 236, MARK = 205;
    ctx.fillStyle = "#d8d3ca";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 1600; i++) {
      ctx.fillStyle = shade("#cfc9bf", range(0.95, 1.05));
      ctx.fillRect(range(0, w), range(0, h), range(2, 7), range(2, 7));
    }
    ctx.strokeStyle = "#8d877c";
    ctx.lineWidth = 5;
    ctx.beginPath(); ctx.arc(cx, cy, RIM, 0, Math.PI * 2); ctx.stroke();
    // 时角线：每个时辰（30°）一条粗线，半个时辰一条细线；|H| ≥ 75° 的弦落在盘外
    for (let deg = -75; deg <= 75; deg += 15) {
      const dx = k * Math.tan(deg * Math.PI / 180);
      if (Math.abs(dx) > RIM - 4) continue;
      const half = Math.sqrt(RIM * RIM - dx * dx);
      ctx.lineWidth = deg % 30 === 0 ? 4 : 2;
      ctx.beginPath(); ctx.moveTo(cx + dx, cy - half); ctx.lineTo(cx + dx, cy + half); ctx.stroke();
    }
    // 卯、酉（H = ±90°）的弦在无穷远：晷影与弦平行，标在盘沿左右两端
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx - RIM, cy); ctx.lineTo(cx + RIM, cy); ctx.stroke();
    // 十二时辰：白天七个在远侧（盘面上半），夜里五个在近侧（下半）；默认 11 月中旬的晷影落在上半
    const names = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"];
    ctx.fillStyle = "#4c4a45";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "600 34px 'Microsoft YaHei','SimSun',serif";
    names.forEach((name, i) => {
      const ha = (i - 6) * Math.PI / 6;                        // 时辰中点的时角：子 180°、午 0°、卯 -90°、酉 90°
      const quarter = Math.abs(Math.abs(ha) - Math.PI / 2) < 1e-6;
      const day = Math.abs(ha) < Math.PI / 2 - 1e-6;
      let dx, dy;
      if (quarter) { dx = ha > 0 ? MARK : -MARK; dy = 0; }
      else { dx = Math.max(-MARK + 6, Math.min(MARK - 6, k * Math.tan(ha))); dy = Math.sqrt(MARK * MARK - dx * dx) * (day ? -1 : 1); }
      ctx.fillText(name, cx + dx, cy + dy);
    });
    ctx.fillStyle = "#6b665d";
    ctx.beginPath(); ctx.arc(cx, cy, 26, 0, Math.PI * 2); ctx.fill();
  });

  const signTexture = canvasTexture(256, 96, (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);                 // 透明底：字直接落在墙面上
    ctx.fillStyle = "#2b2f45";
    ctx.font = "700 54px 'Microsoft YaHei','SimHei',sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("图书馆", w / 2, h / 2 + 2);
  });

  /* ---------- 材质 ---------- */
  const M = {
    grass: new THREE.MeshStandardMaterial({ map: grassTexture, vertexColors: true, roughness: 0.95 }),
    grassPlain: new THREE.MeshStandardMaterial({ map: grassTexture, roughness: 0.95 }),
    paving: new THREE.MeshStandardMaterial({ map: pavingTexture, roughness: 0.85 }),
    round: new THREE.MeshStandardMaterial({ map: roundTexture, roughness: 0.85 }),
    cream: new THREE.MeshStandardMaterial({ map: creamFacade, roughness: 0.8 }),
    plain: new THREE.MeshStandardMaterial({ color: 0xf1ebdf, roughness: 0.85 }),
    curtain: new THREE.MeshStandardMaterial({ map: curtainLeft, roughness: 0.4, metalness: 0.15, envMapIntensity: 0.55 }),
    curtainTall: new THREE.MeshStandardMaterial({ map: panelTall, roughness: 0.38, metalness: 0.2, envMapIntensity: 0.6 }),
    entrance: new THREE.MeshStandardMaterial({ map: panelEntrance, roughness: 0.3, metalness: 0.25, envMapIntensity: 0.7 }),
    fin: new THREE.MeshStandardMaterial({ color: 0xf8f5ef, roughness: 0.7 }),
    dark: new THREE.MeshStandardMaterial({ color: 0x39434d, roughness: 0.6 }),
    reveal: new THREE.MeshStandardMaterial({ color: 0xd9d0be, roughness: 0.9 }),          // 窗洞侧壁
    glass: new THREE.MeshStandardMaterial({ color: 0x26384a, roughness: 0.25, metalness: 0.45, envMapIntensity: 0.7 }),
    pipe: new THREE.MeshStandardMaterial({ color: 0xcdc6b8, roughness: 0.55 }),
    cloth: new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.85 }),
    skin: new THREE.MeshStandardMaterial({ color: 0xcfa98a, roughness: 0.8 }),
    stone: new THREE.MeshStandardMaterial({ color: 0xd3cdc2, roughness: 0.9 }),
    water: new THREE.MeshStandardMaterial({ color: 0x35525f, roughness: 0.16, metalness: 0.6, envMapIntensity: 1.0, normalMap: waterNormal, normalScale: new THREE.Vector2(0.1, 0.1) }),
    trunk: new THREE.MeshStandardMaterial({ map: barkTexture, roughness: 0.95 }),
    palmTrunk: new THREE.MeshStandardMaterial({ map: palmBarkTexture, roughness: 0.95 }),
    leaf: new THREE.MeshStandardMaterial({ map: leafTexture, roughness: 0.9, vertexColors: true, bumpMap: leafTexture, bumpScale: 1.6 }),
    leafSolid: new THREE.MeshStandardMaterial({ map: leafTexture, color: 0x436a3c, roughness: 0.9, vertexColors: true, bumpMap: leafTexture, bumpScale: 1.6 }),
    hedge: new THREE.MeshStandardMaterial({ map: hedgeTexture, color: 0x557a4c, roughness: 0.95, bumpMap: hedgeTexture, bumpScale: 2.2 }),
    flowerA: new THREE.MeshStandardMaterial({ map: leafTexture, color: 0xd8556b, roughness: 0.9, vertexColors: true }),
    flowerB: new THREE.MeshStandardMaterial({ map: leafTexture, color: 0xe6b23c, roughness: 0.9, vertexColors: true }),
    deck: new THREE.MeshStandardMaterial({ map: deckTexture, roughness: 0.85 }),
    frond: new THREE.MeshStandardMaterial({ color: 0x567c48, roughness: 0.85, side: THREE.DoubleSide }),
    fruit: new THREE.MeshStandardMaterial({ roughness: 0.5 }),
    hill: new THREE.MeshStandardMaterial({ map: hillTexture, roughness: 1 }),
    hillFar: new THREE.MeshStandardMaterial({ color: 0x5a7550, roughness: 1 }),
    tower: new THREE.MeshStandardMaterial({ map: towerTexture, roughness: 0.45, metalness: 0.25 }),
    lamp: new THREE.MeshStandardMaterial({ color: 0xf6f2e8, roughness: 0.5 }),
    lampGlobe: new THREE.MeshStandardMaterial({ color: 0xf6f2e8, roughness: 0.5, emissive: 0xffe2b0, emissiveIntensity: 0 })
  };
  // 天色暗下来以后窗内与灯球亮灯
  M.glass.emissive.setHex(0xffc98a);
  M.glass.emissiveIntensity = 0.95 * (1 - THREE.MathUtils.smoothstep(sunElevation, 0.0, 0.22));
  M.lampGlobe.emissiveIntensity = 1.4 * (1 - THREE.MathUtils.smoothstep(sunElevation, 0.02, 0.25));

  const mesh = (geometry, material, x = 0, y = 0, z = 0, cast = true, receive = true) => {
    const node = new THREE.Mesh(geometry, material);
    node.position.set(x, y, z);
    node.castShadow = cast;
    node.receiveShadow = receive;
    return node;
  };
  const box = (w, h, d, material, x, y, z, cast = true) => mesh(new THREE.BoxGeometry(w, h, d), material, x, y, z, cast);
  const matrix = new THREE.Matrix4();
  const tint = new THREE.Color();
  const up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), quat = new THREE.Quaternion();
  const one = new THREE.Vector3(1, 1, 1), pos = new THREE.Vector3(), scl = new THREE.Vector3(), euler = new THREE.Euler();

  /* ---------- 地面 ---------- */
  const groundGeometry = new THREE.PlaneGeometry(1400, 1400, 120, 120);
  {
    const p = groundGeometry.attributes.position;
    const colors = new Float32Array(p.count * 3);
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i);
      const n = fbm(x * 0.017, y * 0.017), m = noise(x * 0.08 + 31, y * 0.08 - 17);
      colors[i * 3] = 0.74 + n * 0.36 + m * 0.1;
      colors[i * 3 + 1] = 0.8 + n * 0.26 + m * 0.08;
      colors[i * 3 + 2] = 0.7 + n * 0.26;
    }
    groundGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  const ground = mesh(groundGeometry, M.grass, 0, 0, 0, false, true);
  ground.rotation.x = -Math.PI / 2;
  scene.add(ground);

  const plaza = mesh(new THREE.PlaneGeometry(28, 104), M.paving, 0, 0.03, 78, false, true);
  plaza.rotation.x = -Math.PI / 2;
  scene.add(plaza);
  for (const side of [-1, 1]) scene.add(box(0.7, 0.1, 104, M.stone, side * 14.3, 0.05, 78, false));
  const round = mesh(new THREE.CircleGeometry(16, 64), M.round, 0, 0.04, 44, false, true);
  round.rotation.x = -Math.PI / 2;
  scene.add(round);
  const apron = mesh(new THREE.PlaneGeometry(92, 10), M.paving, -2, 0.035, 31, false, true);
  apron.rotation.x = -Math.PI / 2;
  scene.add(apron);

  /* ---------- 汇智楼（图书馆南馆） ---------- */
  const library = new THREE.Group();
  // 尺寸按参考照片重新校准（依据与换算见 docs/09-campus-3d-background.md「体量与比例校准」）：
  // 层高统一取 2.0；主楼窗洞四排、圆形窗与挑台标高按斜照里的楼层数换算；左翼 15 个开间；右翼基底 6.2 + 6 层 × 3.5。
  const FLOOR = 2.0, DECK = 6.85;               // 层高与二层平台标高
  const WALL_X0 = -9, WALL_W = 30, WALL_H = 21, WALL_T = 0.35;
  const WIN_W = 0.7, WIN_H = 0.6, ROUND = { x: 25.8, y: 15.3, r: 1.25 };
  const WINDOW_ROWS = FACADE_ROWS;
  // 建筑零件按材质合批：线脚、窗框、竖梃、栏杆这类小件可以堆得很密，绘制调用数不变
  const lib = new Batcher();
  const B = {
    plain: new THREE.MeshStandardMaterial({ color: 0xf1ebdf, roughness: 0.85, vertexColors: true }),
    fin: new THREE.MeshStandardMaterial({ color: 0xf8f5ef, roughness: 0.7, vertexColors: true }),
    dark: new THREE.MeshStandardMaterial({ color: 0x39434d, roughness: 0.6, vertexColors: true }),
    stone: new THREE.MeshStandardMaterial({ color: 0xd3cdc2, roughness: 0.9, vertexColors: true }),
    pipe: new THREE.MeshStandardMaterial({ color: 0xcdc6b8, roughness: 0.55, vertexColors: true })
  };
  // 带竖向明暗的盒子：底部压暗一点，零件自带环境遮蔽
  const gbox = (material, w, h, d, x, y, z, k0 = 0.86, k1 = 1) => lib.add(material, gradient(new THREE.BoxGeometry(w, h, d), -h / 2, h / 2, k0, k1), x, y, z);

  // 主楼：正立面做成带窗洞的实心墙板（挤出 + 孔洞），洞后是深色玻璃，窗洞因此有真实的凹进深度
  const wallShape = new THREE.Shape();
  wallShape.moveTo(0, 0); wallShape.lineTo(WALL_W, 0); wallShape.lineTo(WALL_W, WALL_H); wallShape.lineTo(0, WALL_H); wallShape.closePath();
  WINDOW_ROWS.forEach((groups, ri) => {
    const y = FACADE_ROW_Y + ri * FLOOR;
    for (const [gx, count] of groups) {
      for (let k = 0; k < count; k++) {
        const cx = gx + k + WIN_W / 2;
        const hole = new THREE.Path();
        hole.moveTo(cx - WIN_W / 2, y - WIN_H / 2);
        hole.lineTo(cx - WIN_W / 2, y + WIN_H / 2);
        hole.lineTo(cx + WIN_W / 2, y + WIN_H / 2);
        hole.lineTo(cx + WIN_W / 2, y - WIN_H / 2);
        hole.closePath();
        wallShape.holes.push(hole);
      }
      // 窗台线脚：每组窗洞下方一条通长窗台
      lib.box(B.fin, count - 1 + WIN_W + 0.24, 0.08, 0.16, WALL_X0 + gx + (count - 1) / 2 + WIN_W / 2, y - WIN_H / 2 - 0.04, 4.06);
      // 窗框：洞口内一圈细框 + 中间一道竖梃，凹在洞里
      for (let k = 0; k < count; k++) {
        const cx = WALL_X0 + gx + k + WIN_W / 2;
        lib.box(B.fin, WIN_W, 0.05, 0.06, cx, y + WIN_H / 2 - 0.025, 3.72);
        lib.box(B.fin, WIN_W, 0.05, 0.06, cx, y - WIN_H / 2 + 0.025, 3.72);
        lib.box(B.fin, 0.05, WIN_H, 0.06, cx - WIN_W / 2 + 0.025, y, 3.72);
        lib.box(B.fin, 0.05, WIN_H, 0.06, cx + WIN_W / 2 - 0.025, y, 3.72);
        lib.box(B.fin, 0.04, WIN_H, 0.05, cx, y, 3.72);
      }
    }
  });
  const roundHole = new THREE.Path();
  roundHole.absarc(ROUND.x, ROUND.y, ROUND.r, 0, Math.PI * 2, true);
  wallShape.holes.push(roundHole);
  const wallGeometry = new THREE.ExtrudeGeometry(wallShape, { depth: WALL_T, bevelEnabled: false, curveSegments: 40 });
  library.add(mesh(wallGeometry, [M.cream, M.reveal], WALL_X0, 0, 4 - WALL_T));
  gbox(B.plain, WALL_W, WALL_H, 14 - WALL_T, 6, WALL_H / 2, -3 - WALL_T / 2, 0.8, 1);
  library.add(mesh(new THREE.PlaneGeometry(WALL_W, WALL_H), M.glass, 6, WALL_H / 2, 4 - WALL_T + 0.01, false, true));
  gbox(B.stone, 30.4, 1.2, 14.4, 6, 0.6, -3, 0.82, 1);
  for (const y of [11.05, 17.1]) lib.box(B.plain, 30.5, 0.34, 14.5, 6, y, -3);
  // 层间线脚与竖向分缝：做成浅浮雕，侧光下有阴影线（y = 15 那一道在圆窗处断开）
  for (const y of [11, 13, 15, 17, 19]) {
    if (y === 15) {
      lib.box(B.fin, 24.2, 0.07, 0.06, 3.1, y, 4.03);
      lib.box(B.fin, 2.6, 0.07, 0.06, 19.7, y, 4.03);
    } else lib.box(B.fin, WALL_W + 0.1, 0.07, 0.06, 6, y, 4.03);
  }
  for (const x of [-3.8, 3.05, 12.1]) lib.box(B.fin, 0.07, WALL_H - DECK - 0.3, 0.06, x, (WALL_H + DECK) / 2, 4.03);
  // 圆形窗：白色窗套 + 十字窗棂 + 内圈细环
  lib.add(B.fin, new THREE.TorusGeometry(ROUND.r + 0.05, 0.09, 8, 48), WALL_X0 + ROUND.x, ROUND.y, 4.02);
  lib.add(B.fin, new THREE.TorusGeometry(ROUND.r * 0.55, 0.04, 6, 32), WALL_X0 + ROUND.x, ROUND.y, 3.9);
  lib.box(B.fin, ROUND.r * 2, 0.07, 0.06, WALL_X0 + ROUND.x, ROUND.y, 3.92);
  lib.box(B.fin, 0.07, ROUND.r * 2, 0.06, WALL_X0 + ROUND.x, ROUND.y, 3.92);
  // 圆形窗前的小挑台（实景照片里窗外有一圈栏板）与压顶
  lib.box(B.plain, 4.6, 0.26, 1.8, 16.8, 13.8, 4.9);
  lib.box(B.plain, 4.6, 0.95, 0.14, 16.8, 14.4, 5.73);
  for (const x of [14.57, 19.03]) lib.box(B.plain, 0.14, 0.95, 1.8, x, 14.4, 4.9);
  lib.box(B.fin, 4.8, 0.1, 0.22, 16.8, 14.92, 5.73);
  // 雨水管：主楼正立面三根（墙角与窗组之间），顶部雨水斗，墙面管卡
  const downpipe = (x, y1, y2, z) => {
    lib.cyl(B.pipe, 0.09, 0.09, y2 - y1, x, (y1 + y2) / 2, z, 10);
    lib.box(B.pipe, 0.34, 0.3, 0.26, x, y2 + 0.1, z);
    for (let y = y1 + 1.2; y < y2 - 0.5; y += 3.2) lib.box(B.dark, 0.3, 0.07, 0.2, x, y, z - 0.02);
  };
  downpipe(-8.6, DECK, 21, 4.14);
  downpipe(3.4, 11.05, 21, 4.14);
  downpipe(20.6, DECK, 21, 4.14);
  // 主楼屋顶：女儿墙 + 压顶 + 设备（机房、空调外机、水箱、天线）
  gbox(B.plain, 30.8, 0.9, 14.8, 6, 21.4, -3, 0.9, 1);
  lib.box(B.fin, 31.0, 0.14, 15.0, 6, 21.92, -3);
  gbox(B.stone, 6, 2.2, 5, 1, 22.95, -4, 0.88, 1);
  gbox(B.stone, 4, 1.6, 4, 13, 22.65, -5, 0.88, 1);
  for (let i = 0; i < 4; i++) {
    lib.box(B.pipe, 1.5, 1.0, 0.9, -5.5 + i * 2.1, 22.35, -8.6);
    lib.cyl(B.dark, 0.4, 0.4, 0.06, -5.5 + i * 2.1, 22.35, -8.13, 16, Math.PI / 2);
  }
  lib.cyl(B.pipe, 1.3, 1.3, 2.4, 18, 23.05, -7, 18);
  lib.cyl(B.dark, 1.34, 1.34, 0.12, 18, 24.31, -7, 18);
  lib.cyl(B.dark, 0.05, 0.05, 3.4, 8, 23.7, -9.2, 6);

  // 左翼：玻璃幕墙 + 白色框架（竖向遮阳板 + 楼层横带）。斜照里左翼顶只比主楼女儿墙低约 0.3 层，
  // 玻璃从平台以上 3.7 的白墙基座起算、共 5 排；长 28、15 个开间。
  const LEFT_X0 = -37, LEFT_LEN = 28, LEFT_BAYS = 15;
  const LEFT_BASE = DECK + 3.7, LEFT_ROW = 1.92, LEFT_TOP = LEFT_BASE + 5 * LEFT_ROW;   // 10.55 → 20.15
  lib.box(M.curtain, LEFT_LEN, LEFT_TOP, 12, LEFT_X0 + LEFT_LEN / 2, LEFT_TOP / 2, -2);
  gbox(B.plain, LEFT_LEN + 0.1, 3.7, 12.1, LEFT_X0 + LEFT_LEN / 2, DECK + 1.85, -2, 0.86, 1);
  for (let k = 0; k <= 5; k++) lib.box(B.fin, LEFT_LEN, 0.3, 0.6, LEFT_X0 + LEFT_LEN / 2, LEFT_BASE + k * LEFT_ROW, 4.3);
  for (let i = 0; i <= LEFT_BAYS; i++) lib.box(B.fin, 0.28, LEFT_TOP - LEFT_BASE, 0.6, LEFT_X0 + i * LEFT_LEN / LEFT_BAYS, (LEFT_TOP + LEFT_BASE) / 2, 4.3);
  for (let i = 0; i < LEFT_BAYS * 2; i++) {                 // 每个开间再分两格：遮阳板之间加一道细竖框
    if (i % 2 === 0) continue;
    lib.box(B.fin, 0.07, LEFT_TOP - LEFT_BASE, 0.3, LEFT_X0 + i * LEFT_LEN / (LEFT_BAYS * 2), (LEFT_TOP + LEFT_BASE) / 2, 4.25);
  }
  downpipe(LEFT_X0 + 0.5, DECK, LEFT_TOP, 4.14);
  gbox(B.plain, LEFT_LEN + 0.6, 0.8, 12.6, LEFT_X0 + LEFT_LEN / 2, LEFT_TOP + 0.4, -2, 0.9, 1);
  lib.box(B.fin, LEFT_LEN + 0.8, 0.12, 12.8, LEFT_X0 + LEFT_LEN / 2, LEFT_TOP + 0.86, -2);
  for (let i = 0; i < 3; i++) lib.box(B.pipe, 1.6, 1.0, 1.0, LEFT_X0 + 6 + i * 6, LEFT_TOP + 1.36, -4);
  // 右翼：更高的幕墙楼。基底 6.2（两排小方窗）+ 6 层 × 3.5 的大格幕墙，8 个开间
  const TOWER_BASE = 6.2, TOWER_ROW = 3.5, TOWER_GLASS = 21;
  lib.box(M.curtainTall, 17, TOWER_GLASS, 14, 29.5, TOWER_BASE + TOWER_GLASS / 2, -4);
  gbox(B.plain, 17.1, TOWER_BASE, 14.1, 29.5, TOWER_BASE / 2, -4, 0.84, 1);
  for (let i = 0; i < 5; i++) for (const y of [2.0, 4.3]) {
    lib.box(B.dark, 0.95, 1.33, 0.12, 23.2 + i * 3.15, y, 3.05);
    lib.box(B.fin, 1.05, 0.06, 0.16, 23.2 + i * 3.15, y - 0.7, 3.07);       // 小窗窗台
    lib.box(B.fin, 0.05, 1.33, 0.14, 23.2 + i * 3.15, y, 3.07);             // 小窗竖梃
  }
  for (let k = 1; k <= 5; k++) lib.box(B.fin, 17, 0.36, 0.5, 29.5, TOWER_BASE + k * TOWER_ROW, 3.2);
  for (let i = 0; i <= 8; i++) lib.box(B.fin, 0.3, TOWER_GLASS, 0.84, 21 + i * 17 / 8, TOWER_BASE + TOWER_GLASS / 2, 3.2);
  for (let i = 0; i < 8; i++) lib.box(B.fin, 0.07, TOWER_GLASS, 0.4, 21 + (i + 0.5) * 17 / 8, TOWER_BASE + TOWER_GLASS / 2, 3.15);
  downpipe(21.5, 0.2, TOWER_BASE, 3.15);
  gbox(B.plain, 17.6, 0.9, 14.6, 29.5, TOWER_BASE + TOWER_GLASS + 0.45, -4, 0.9, 1);
  lib.box(B.fin, 17.8, 0.14, 14.8, 29.5, TOWER_BASE + TOWER_GLASS + 0.97, -4);
  lib.box(B.pipe, 2.4, 1.4, 1.6, 26, TOWER_BASE + TOWER_GLASS + 1.7, -5);
  lib.cyl(B.pipe, 1.1, 1.1, 2.0, 33, TOWER_BASE + TOWER_GLASS + 2.0, -6, 16);

  // 二层大平台（悬挑在水面上方），厚檐口 + 前沿封檐梁
  const DECK_X0 = -38, DECK_X1 = 28;
  gbox(B.plain, DECK_X1 - DECK_X0, 1.0, 12, (DECK_X0 + DECK_X1) / 2, 6.35, 10, 0.82, 1);
  lib.box(B.fin, DECK_X1 - DECK_X0 + 0.3, 0.22, 0.3, (DECK_X0 + DECK_X1) / 2, 6.72, 16.05);
  lib.box(M.deck, DECK_X1 - DECK_X0 - 0.3, 0.03, 11.7, (DECK_X0 + DECK_X1) / 2, DECK + 0.015, 10);
  // 金属栏杆：立柱 + 三道横杆 + 扶手（实景照片里是细金属栏杆，不是玻璃栏板）
  const railing = (x1, z1, x2, z2, baseY) => {
    const len = Math.hypot(x2 - x1, z2 - z1), n = Math.max(2, Math.round(len / 2.2)), ry = Math.atan2(-(z2 - z1), x2 - x1);
    for (let i = 0; i <= n; i++) lib.box(B.dark, 0.09, 1.15, 0.09, x1 + (x2 - x1) * i / n, baseY + 0.575, z1 + (z2 - z1) * i / n);
    for (const h of [0.38, 0.74, 1.1]) lib.box(B.dark, len, 0.06, 0.06, (x1 + x2) / 2, baseY + h, (z1 + z2) / 2, ry);
    lib.box(B.dark, len, 0.07, 0.13, (x1 + x2) / 2, baseY + 1.16, (z1 + z2) / 2, ry);
  };
  railing(DECK_X0, 15.9, DECK_X1, 15.9, DECK);        // 平台前沿
  railing(DECK_X0, 4.2, DECK_X0, 9.8, DECK);         // 平台左侧（连廊接入处留空）
  railing(DECK_X1, 4.2, DECK_X1, 15.9, DECK);        // 平台右侧
  railing(-68, 14.15, DECK_X0, 14.15, DECK);         // 连廊外侧
  railing(-68, 9.85, DECK_X0, 9.85, DECK);           // 连廊内侧
  // 入口玻璃厅（平台层）与上方的薄挑檐；「图书馆」门楣在玻璃厅左侧的墙面上
  lib.box(M.entrance, 15, 3.4, 3.2, 6, DECK + 1.7, 6.6);
  lib.box(B.plain, 31, 0.8, 5.6, -2.5, 10.65, 7);
  lib.box(B.fin, 31.2, 0.12, 5.8, -2.5, 11.1, 7);
  for (const x of [-16.5, -6, 4.5, 12]) {                                // 挑檐下的细柱
    lib.cyl(B.fin, 0.16, 0.16, 3.45, x, DECK + 1.72, 9.5, 14);
    lib.cyl(B.fin, 0.24, 0.2, 0.18, x, DECK + 0.09, 9.5, 14);
  }
  library.add(mesh(new THREE.PlaneGeometry(6.0, 1.9), new THREE.MeshStandardMaterial({ map: signTexture, transparent: true, roughness: 0.8 }), -5.4, 8.6, 4.06, false, false));
  // 门厅：两扇门 + 门框 + 上亮子 + 门前两级台阶
  for (const x of [5.15, 6.85]) {
    lib.box(B.dark, 1.55, 2.7, 0.08, x, 8.2, 8.22);
    lib.box(B.fin, 0.06, 2.7, 0.1, x - 0.8, 8.2, 8.24);
    lib.box(B.fin, 0.06, 2.7, 0.1, x + 0.8, 8.2, 8.24);
    lib.box(B.fin, 0.05, 1.1, 0.12, x, 8.9, 8.25);                        // 门拉手
  }
  lib.box(B.fin, 3.4, 0.12, 0.1, 6, 9.62, 8.24);
  lib.box(B.stone, 5.2, 0.16, 1.3, 6, DECK + 0.08, 8.9);
  lib.box(B.stone, 6.0, 0.16, 0.7, 6, DECK + 0.08, 9.7);
  // 平台上的树池与小树（实景照片里平台上有树池）、长椅
  const shrubGeometry = blobGeometry(2, 0.3, 0.85);
  for (const [x, z] of [[-14, 9], [20.5, 11.5], [-27, 12]]) {
    gbox(B.stone, 1.8, 0.7, 1.8, x, 7.2, z, 0.85, 1);
    lib.cyl(M.trunk, 0.1, 0.14, 1.4, x, 8.2, z, 8);
    lib.add(M.leafSolid, shrubGeometry, x, 9.5, z, 0, 0, 0, 1.3, 1.3, 1.3);
  }
  for (const [x, z] of [[-20, 13.6], [12, 13.6], [-32, 13.6]]) {          // 长椅：座面 + 两条腿
    lib.box(B.stone, 2.4, 0.1, 0.6, x, DECK + 0.45, z);
    for (const dx of [-0.9, 0.9]) lib.box(B.stone, 0.14, 0.4, 0.5, x + dx, DECK + 0.2, z);
  }
  // 平台下的架空层：白墙 + 一排高窗 + 右侧的深色开口；高窗加窗框与横档
  gbox(B.plain, 64, 5.85, 1.2, -5, 2.925, 4.6, 0.8, 1);
  gbox(B.stone, 64.3, 0.9, 1.36, -5, 0.45, 4.6, 0.82, 1);          // 勒脚
  for (const x of [-27, -22, -17]) {
    lib.box(B.dark, 1.9, 3.8, 0.16, x, 3.2, 5.22);
    lib.box(B.fin, 2.0, 0.08, 0.2, x, 5.14, 5.26);
    lib.box(B.fin, 2.0, 0.08, 0.2, x, 1.26, 5.26);
    for (const y of [2.5, 3.8]) lib.box(B.fin, 1.9, 0.05, 0.2, x, y, 5.26);
    lib.box(B.fin, 0.05, 3.8, 0.2, x, 3.2, 5.26);
  }
  lib.box(B.dark, 17, 5.1, 0.2, 9, 2.65, 5.22);
  for (let i = 0; i <= 6; i++) lib.box(B.fin, 0.08, 5.1, 0.24, 0.9 + i * 2.7, 2.65, 5.26);
  for (const x of [-34, -22, -10, 2, 14, 26]) {
    lib.cyl(B.plain, 0.45, 0.45, 5.85, x, 2.925, 14.4, 16);
    lib.cyl(B.stone, 0.62, 0.68, 0.4, x, 0.2, 14.4, 16);    // 柱础
    lib.cyl(B.plain, 0.68, 0.52, 0.34, x, 5.68, 14.4, 16);   // 柱帽
  }
  // 左侧连廊
  gbox(B.plain, 30, 1.0, 4.4, -53, 6.35, 12, 0.82, 1);
  lib.box(B.fin, 30.2, 0.16, 4.6, -53, 6.72, 12);
  for (const x of [-64, -54, -44]) {
    lib.cyl(B.plain, 0.4, 0.4, 5.85, x, 2.925, 12, 14);
    lib.cyl(B.stone, 0.56, 0.62, 0.4, x, 0.2, 12, 14);
    lib.cyl(B.plain, 0.6, 0.46, 0.34, x, 5.68, 12, 14);
  }
  lib.build(library);
  scene.add(library);
  /* ---------- 人物剪影（尺度参照） ---------- */
  // 平台、连廊与广场上的人物：低模人形（腿 / 躯干 / 手臂 / 头）实例化，远处读作剪影
  const people = [                                // [x, y, z, 朝向, 身高, 配色]
    [-34.5, DECK, 12.2, 1.4, 1.72, 0], [-31.6, DECK, 12.9, 1.5, 1.64, 1], [-22.5, DECK, 13.6, 0.2, 1.75, 2],
    [-13.2, DECK, 12.8, -1.3, 1.68, 3], [-6.4, DECK, 12.2, 0.4, 1.7, 4], [1.6, DECK, 13.2, 2.6, 1.62, 1],
    [9.8, DECK, 12.4, -0.6, 1.74, 0], [16.4, DECK, 13.8, 1.1, 1.66, 2], [-26.5, DECK, 8.6, 0.9, 1.7, 5],
    [-17.5, DECK, 7.8, -0.4, 1.6, 3], [-49.5, DECK, 12.1, 1.5, 1.7, 4], [-57.5, DECK, 12.4, -1.6, 1.65, 0],
    [-7.5, 0.04, 47.5, 0.6, 1.72, 1], [8.6, 0.04, 50.5, -2.2, 1.66, 3], [2.4, 0.04, 57.5, 2.9, 1.7, 5]
  ];
  const clothTints = [0x2f3a4a, 0x4b5560, 0x7a3b34, 0xe6e1d6, 0x35506b, 0x5a4a3c];
  const legMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.15, 0.82, 0.17), M.cloth, people.length * 2);
  const torsoMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.4, 0.6, 0.22), M.cloth, people.length);
  const armMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.1, 0.58, 0.12), M.cloth, people.length * 2);
  const headMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.125, 10, 8), M.skin, people.length);
  const hip = new THREE.Matrix4(), part = new THREE.Matrix4(), figure = new THREE.Matrix4();
  people.forEach(([x, y, z, yaw, height, ci], i) => {
    const s = height / 1.7, swing = i % 3 === 0 ? 0 : 0.3 * (i % 2 ? 1 : -1);   // 三分之一的人站定，其余迈步
    figure.compose(pos.set(x, y, z), quat.setFromEuler(euler.set(0, yaw, 0)), scl.set(s, s, s));
    for (let k = 0; k < 2; k++) {
      const side = k ? 1 : -1;
      hip.makeTranslation(0, 0.82, 0);                                           // 腿绕髋部摆动
      part.makeRotationX(k ? swing : -swing).setPosition(side * 0.1, -0.41, 0);
      matrix.multiplyMatrices(figure, hip).multiply(part);
      legMesh.setMatrixAt(i * 2 + k, matrix);
      part.makeRotationX(k ? -swing * 0.7 : swing * 0.7).setPosition(side * 0.26, 1.1, 0);
      matrix.multiplyMatrices(figure, part);
      armMesh.setMatrixAt(i * 2 + k, matrix);
    }
    matrix.multiplyMatrices(figure, part.makeTranslation(0, 1.12, 0));
    torsoMesh.setMatrixAt(i, matrix);
    matrix.multiplyMatrices(figure, part.makeTranslation(0, 1.58, 0));
    headMesh.setMatrixAt(i, matrix);
    torsoMesh.setColorAt(i, tint.setHex(clothTints[ci]));
    for (let k = 0; k < 2; k++) {
      legMesh.setColorAt(i * 2 + k, tint.setHex(clothTints[ci]).multiplyScalar(0.55));   // 裤子比上衣深一档
      armMesh.setColorAt(i * 2 + k, tint.setHex(clothTints[ci]).multiplyScalar(0.9));
    }
  });
  [legMesh, torsoMesh, armMesh, headMesh].forEach(node => {
    node.castShadow = true;
    node.receiveShadow = true;
    if (node.instanceColor) node.instanceColor.needsUpdate = true;
    scene.add(node);
  });

  /* ---------- 水景 ---------- */
  const WATER_Y = 0.12;
  const pool = mesh(new THREE.PlaneGeometry(58, 22), M.water, -2, WATER_Y, 15, false, true);
  pool.rotation.x = -Math.PI / 2;
  scene.add(pool);
  // 水面倒影：把相机关于水面镜像后再渲染一遍场景，水面用投影纹理采样；水面以下的几何用全局裁剪平面去掉。
  // 反射贴图存线性 HDR（色调映射在最终合成时统一做），不支持半浮点渲染目标时退回 8 位。
  const halfFloat = renderer.capabilities.isWebGL2 &&
    (renderer.extensions.has("EXT_color_buffer_float") || renderer.extensions.has("EXT_color_buffer_half_float"));
  const reflectTarget = new THREE.WebGLRenderTarget(512, 256, { type: halfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType });
  const mirrorCamera = new THREE.PerspectiveCamera();
  const waterClip = new THREE.Plane(new THREE.Vector3(0, 1, 0), -WATER_Y + 0.02);
  const reflectMatrix = new THREE.Matrix4();
  const reflectMaterial = new THREE.ShaderMaterial({
    uniforms: {
      tReflect: { value: reflectTarget.texture },
      textureMatrix: { value: reflectMatrix },
      tNormal: { value: waterNormal },
      uOffset: { value: waterNormal.offset },
      uStrength: { value: 0.85 }
    },
    vertexShader: `
      uniform mat4 textureMatrix;
      varying vec4 vProj;
      varying vec2 vWave;
      varying vec3 vWorld;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorld = world.xyz;
        vProj = textureMatrix * world;
        vWave = world.xz * vec2(0.103, 0.136);
        gl_Position = projectionMatrix * viewMatrix * world;
      }`,
    fragmentShader: `
      uniform sampler2D tReflect;
      uniform sampler2D tNormal;
      uniform vec2 uOffset;
      uniform float uStrength;
      varying vec4 vProj;
      varying vec2 vWave;
      varying vec3 vWorld;
      void main() {
        vec3 n1 = texture2D(tNormal, vWave + uOffset).xyz * 2.0 - 1.0;
        vec3 n2 = texture2D(tNormal, vWave * 2.3 + uOffset * 1.7 + 0.37).xyz * 2.0 - 1.0;
        vec2 uv = vProj.xy / vProj.w + (n1.xy + n2.xy * 0.6) * 0.007;   // 用水面法线扰动采样坐标，波纹会把倒影揉开
        vec3 refl = texture2D(tReflect, uv).rgb;
        vec3 view = normalize(cameraPosition - vWorld);
        float fresnel = pow(1.0 - clamp(view.y, 0.0, 1.0), 3.0);     // 掠射角越大反射越强
        gl_FragColor = vec4(refl * vec3(0.86, 0.93, 0.96), uStrength * mix(0.22, 1.0, fresnel));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false
  });
  const reflectPlane = mesh(new THREE.PlaneGeometry(58, 22), reflectMaterial, -2, WATER_Y + 0.012, 15, false, false);
  reflectPlane.rotation.x = -Math.PI / 2;
  reflectPlane.renderOrder = 1;
  scene.add(reflectPlane);
  const camPos = new THREE.Vector3(), lookPoint = new THREE.Vector3(), camRot = new THREE.Matrix4();
  const updateReflection = () => {
    camera.updateMatrixWorld();
    camPos.setFromMatrixPosition(camera.matrixWorld);
    if (camPos.y <= WATER_Y + 0.5) return false;                      // 相机贴近或低于水面时不画倒影
    camRot.extractRotation(camera.matrixWorld);
    lookPoint.set(0, 0, -1).applyMatrix4(camRot).add(camPos);
    mirrorCamera.position.set(camPos.x, 2 * WATER_Y - camPos.y, camPos.z);
    mirrorCamera.up.set(0, 1, 0).applyMatrix4(camRot);
    mirrorCamera.up.y *= -1;
    mirrorCamera.lookAt(lookPoint.x, 2 * WATER_Y - lookPoint.y, lookPoint.z);
    mirrorCamera.fov = camera.fov;
    mirrorCamera.aspect = camera.aspect;
    mirrorCamera.near = camera.near;
    mirrorCamera.far = camera.far;
    mirrorCamera.updateProjectionMatrix();
    mirrorCamera.updateMatrixWorld();
    reflectMatrix.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
    reflectMatrix.multiply(mirrorCamera.projectionMatrix).multiply(mirrorCamera.matrixWorldInverse);
    return true;
  };
  scene.add(box(60, 0.35, 0.7, M.stone, -2, 0.2, 26.3));
  // 草阶
  for (let i = 0; i < 5; i++) {
    scene.add(box(15, 0.4, 1.6, M.grassPlain, -40, 0.2 + i * 0.38, 27 + i * 1.6, false));
    scene.add(box(15, 0.12, 0.22, M.stone, -40, 0.42 + i * 0.38, 26.2 + i * 1.6, false));
  }
  // 岸边石墩
  const bollard = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.32, 0.32, 0.75, 14), M.stone, 12);
  for (let i = 0; i < 12; i++) {
    matrix.identity();
    matrix.setPosition(-30 + i * 5.2, 0.4, 26.3);
    bollard.setMatrixAt(i, matrix);
  }
  bollard.castShadow = true;
  scene.add(bollard);

  /* ---------- 时光广场：日晷 ---------- */
  // 极地式（依据实物：盘面北高南低、离水平面约 22.3°，指针垂直于盘面）：盘面平行于极轴，
  // 时角线是一组平行弦（x = L·tan H），晷影尖端落在哪条弦上就是哪个时辰。
  // 模型里广场在 +z 一侧，所以远侧（图书馆一侧）高、近侧低，盘面朝镜头并仰起；指针朝镜头略倾。
  const sundial = new THREE.Group();
  sundial.add(mesh(new THREE.CylinderGeometry(6.4, 6.7, 0.55, 48), M.stone, 0, 0.28, 0));
  sundial.add(mesh(new THREE.CylinderGeometry(5.1, 5.3, 0.5, 48), M.stone, 0, 0.78, 0));
  sundial.add(mesh(new THREE.CylinderGeometry(0.5, 0.72, 2.12, 20), M.stone, 0, 2.09, 0));          // 立柱：立在盘心正下方
  const dial = new THREE.Group();
  dial.position.set(0, DIAL_Y, 0);
  dial.rotation.x = LAT - Math.PI / 2;                        // 盘面离水平面 22.5°：远侧高、近侧低
  const disc = mesh(new THREE.CylinderGeometry(DIAL_R, DIAL_R, 0.3, 64), M.stone, 0, 0, 0);
  disc.rotation.x = Math.PI / 2;                              // 圆柱轴线转到盘面法线方向
  dial.add(disc);
  const boss = mesh(new THREE.CylinderGeometry(1.1, 0.8, 0.6, 24), M.stone, 0, 0, -0.45);          // 托架：贴在盘背的圆台
  boss.rotation.x = Math.PI / 2;
  dial.add(boss);
  dial.add(mesh(new THREE.CircleGeometry(FACE_R, 64), new THREE.MeshStandardMaterial({ map: dialTexture, roughness: 0.8 }), 0, 0, 0.16, false, true));
  const gnomon = mesh(new THREE.CylinderGeometry(0.09, 0.13, GNOMON_L + 0.86, 12), new THREE.MeshStandardMaterial({ color: 0x4b4038, roughness: 0.45, metalness: 0.55 }), 0, 0, 0.16 + GNOMON_L - (GNOMON_L + 0.86) / 2);
  gnomon.rotation.x = Math.PI / 2;                            // 指针垂直于盘面：盘面上方 1.8、盘背下方 0.7
  dial.add(gnomon);
  sundial.add(dial);
  sundial.position.set(0, 0, 44);
  scene.add(sundial);

  /* ---------- 荔枝林：递归枝干 + 叶片卡片 ---------- */
  const leafTints = [0x6f9a55, 0x7ba862, 0x628c4e, 0x86b06c, 0x6a9458, 0x5a8448];
  const fruitTints = [0xb23a34, 0xc2503a, 0xa53230, 0xbc4438];
  const PLANTERS = [[-30, 54, 0], [30, 54, 1], [-33, 80, 1], [33, 80, 0]];   // 草坪上的圆形花坛 [x, z, 花色]
  const treeSpots = [];
  for (let i = 0; i < 600 && treeSpots.length < 46; i++) {
    const side = treeSpots.length % 2 ? 1 : -1;
    const z = range(20, 94);
    const x = side * range(18, 78);
    if (z < 30 && Math.abs(x) < 46) continue;                     // 平台与水景前留空
    if (Math.abs(x) < 19 + (z - 20) * 0.17) continue;              // 视线走廊
    if (PLANTERS.some(([px, pz]) => Math.hypot(px - x, pz - z) < 7.5)) continue;   // 花坛周围留空
    if (treeSpots.some(([tx, tz]) => Math.hypot(tx - x, tz - z) < 7.2)) continue;
    treeSpots.push([x, z]);
  }
  const treeRand = mulberry(31337);
  const trees = treeSpots.map(([x, z]) => ({ x, y: 0, z, s: 1.15 + treeRand() * 0.5, tint: pick(leafTints, treeRand), cardStart: 0, cardEnd: 0 }));

  // 叶片图集：2×2 四簇叶，浅色叶面 + 叶脉；色相由顶点色决定，透明处由 alphaTest 切掉
  const leafAtlas = canvasTexture(512, 512, (ctx, w, h) => {
    const rand = mulberry(4242);
    for (let cell = 0; cell < 4; cell++) {
      const ox = (cell % 2) * 256, oy = Math.floor(cell / 2) * 256, cx = ox + 128, cy = oy + 128;
      ctx.save();
      ctx.beginPath(); ctx.rect(ox, oy, 256, 256); ctx.clip();
      for (let i = 0; i < 96; i++) {
        const a = rand() * Math.PI * 2, d = Math.sqrt(rand()) * 98;
        const len = 26 + rand() * 20, wid = len * (0.38 + rand() * 0.14);
        ctx.save();
        ctx.translate(cx + Math.cos(a) * d, cy + Math.sin(a) * d);
        ctx.rotate(rand() * Math.PI);
        ctx.fillStyle = shade(i % 3 ? "#dde6d1" : i % 3 === 0 ? "#aebda1" : "#f2f5eb", 0.9 + rand() * 0.12);
        ctx.beginPath(); ctx.ellipse(0, 0, len, wid, 0, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "rgba(118,132,106,.55)";
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(-len, 0); ctx.lineTo(len, 0); ctx.stroke();
        ctx.restore();
      }
      ctx.restore();
    }
  });

  // 枝干：递归分叉，每段是一根收细的圆管；三级以后的枝梢记录叶簇
  const branchPos = [], branchNor = [], branchUv = [], branchIdx = [];
  const cards = [];                        // { p, dir, hs, center, shade, cell, tint }
  const axis = new THREE.Vector3(), n1 = new THREE.Vector3(), n2 = new THREE.Vector3(), tmp = new THREE.Vector3();
  const growTree = tree => {
    const crown = new THREE.Vector3(tree.x, tree.y + 4.8 * tree.s, tree.z);
    tree.cardStart = cards.length;
    const grow = (from, dir, len, radius, level, v0) => {
      const to = from.clone().addScaledVector(dir, len);
      n1.crossVectors(dir, Math.abs(dir.y) > 0.92 ? tmp.set(1, 0, 0) : tmp.set(0, 1, 0)).normalize();
      n2.crossVectors(dir, n1);
      const sides = level < 2 ? 7 : 5, base = branchPos.length / 3;
      for (let ring = 0; ring < 2; ring++) {
        const c = ring ? to : from, r = ring ? radius * 0.68 : radius;
        for (let k = 0; k <= sides; k++) {
          const a = k / sides * Math.PI * 2;
          tmp.copy(n1).multiplyScalar(Math.cos(a)).addScaledVector(n2, Math.sin(a));
          branchPos.push(c.x + tmp.x * r, c.y + tmp.y * r, c.z + tmp.z * r);
          branchNor.push(tmp.x, tmp.y, tmp.z);
          branchUv.push(k / sides * 2, v0 + ring * len * 0.5);
        }
      }
      for (let k = 0; k < sides; k++) {
        const a = base + k, b = a + 1, c = base + sides + 1 + k, d = c + 1;
        branchIdx.push(a, b, c, b, d, c);
      }
      if (level >= 3) {
        const count = level === 4 ? 2 + Math.floor(treeRand() * 3) : 2 + Math.floor(treeRand() * 2);
        for (let k = 0; k < count; k++) {
          const p = to.clone().add(new THREE.Vector3((treeRand() - 0.5) * 1.3, (treeRand() - 0.35) * 0.9, (treeRand() - 0.5) * 1.3));
          const d = p.clone().sub(crown);
          d.y *= 0.6;
          d.normalize().multiplyScalar(0.6).add(new THREE.Vector3((treeRand() - 0.5) * 1.2, (treeRand() - 0.25) * 1.2, (treeRand() - 0.5) * 1.2)).normalize();
          cards.push({
            p, dir: d, hs: (1.0 + treeRand() * 0.5) * tree.s, center: crown, tint: tree.tint,
            shade: (0.8 + 0.28 * THREE.MathUtils.clamp(p.distanceTo(crown) / 3.6, 0, 1)) * (0.95 + treeRand() * 0.1),
            cell: Math.floor(treeRand() * 4)
          });
        }
      }
      if (level >= 4) return;
      const count = level === 0 ? 3 : (treeRand() < 0.42 ? 3 : 2), turn = treeRand() * Math.PI * 2;
      for (let k = 0; k < count; k++) {
        const a = turn + k / count * Math.PI * 2 + (treeRand() - 0.5) * 0.7;
        const spread = level === 0 ? 0.62 + treeRand() * 0.3 : 0.42 + treeRand() * 0.5;
        const next = dir.clone().multiplyScalar(Math.cos(spread)).add(new THREE.Vector3(Math.cos(a), 0, Math.sin(a)).multiplyScalar(Math.sin(spread)));
        next.y += level < 2 ? 0.2 : 0.12;
        next.normalize();
        grow(to, next, len * (0.68 + treeRand() * 0.16), radius * 0.68, level + 1, v0 + len * 0.5);
      }
    };
    grow(new THREE.Vector3(tree.x, tree.y - 0.1, tree.z), new THREE.Vector3((treeRand() - 0.5) * 0.3, 1, (treeRand() - 0.5) * 0.3).normalize(), 2.6 * tree.s, 0.32 * tree.s, 0, 0);
    tree.cardEnd = cards.length;
  };
  trees.forEach(growTree);

  const branchGeometry = new THREE.BufferGeometry();
  branchGeometry.setAttribute("position", new THREE.Float32BufferAttribute(branchPos, 3));
  branchGeometry.setAttribute("normal", new THREE.Float32BufferAttribute(branchNor, 3));
  branchGeometry.setAttribute("uv", new THREE.Float32BufferAttribute(branchUv, 2));
  branchGeometry.setIndex(branchIdx);
  const branchMesh = new THREE.Mesh(branchGeometry, M.trunk);
  branchMesh.castShadow = true;
  branchMesh.receiveShadow = true;
  scene.add(branchMesh);

  // 叶片卡片：一张卡片四个顶点共用一个朝外的法线，整团树冠的明暗像一颗球；正反两面各给一遍三角形
  const cardPos = new Float32Array(cards.length * 12), cardNor = new Float32Array(cards.length * 12);
  const cardUv = new Float32Array(cards.length * 8), cardCol = new Float32Array(cards.length * 12), cardIdx = new Uint32Array(cards.length * 12);
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  const cardNormal = new THREE.Vector3(), cu = new THREE.Vector3(), cv = new THREE.Vector3();
  cards.forEach((card, i) => {
    cu.crossVectors(card.dir, Math.abs(card.dir.y) > 0.92 ? tmp.set(1, 0, 0) : tmp.set(0, 1, 0)).normalize();
    cv.crossVectors(card.dir, cu);
    const spin = treeRand() * Math.PI * 2;
    cu.applyAxisAngle(card.dir, spin);
    cv.applyAxisAngle(card.dir, spin);
    cardNormal.copy(card.p).sub(card.center).normalize().multiplyScalar(0.72).addScaledVector(card.dir, 0.28);
    cardNormal.y += 0.22;
    cardNormal.normalize();
    const u0 = (card.cell % 2) * 0.5, v0 = Math.floor(card.cell / 2) * 0.5, inset = 0.006;
    tint.setHex(card.tint).multiplyScalar(card.shade);
    corners.forEach(([a, b], k) => {
      const o = i * 12 + k * 3;
      cardPos[o] = card.p.x + (cu.x * a + cv.x * b) * card.hs;
      cardPos[o + 1] = card.p.y + (cu.y * a + cv.y * b) * card.hs;
      cardPos[o + 2] = card.p.z + (cu.z * a + cv.z * b) * card.hs;
      cardNor[o] = cardNormal.x; cardNor[o + 1] = cardNormal.y; cardNor[o + 2] = cardNormal.z;
      cardCol[o] = tint.r; cardCol[o + 1] = tint.g; cardCol[o + 2] = tint.b;
      cardUv[i * 8 + k * 2] = u0 + (a < 0 ? inset : 0.5 - inset);
      cardUv[i * 8 + k * 2 + 1] = v0 + (b < 0 ? inset : 0.5 - inset);
    });
    cardIdx.set([i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3, i * 4, i * 4 + 2, i * 4 + 1, i * 4, i * 4 + 3, i * 4 + 2], i * 12);
  });
  const cardGeometry = new THREE.BufferGeometry();
  cardGeometry.setAttribute("position", new THREE.BufferAttribute(cardPos, 3));
  cardGeometry.setAttribute("normal", new THREE.BufferAttribute(cardNor, 3));
  cardGeometry.setAttribute("uv", new THREE.BufferAttribute(cardUv, 2));
  cardGeometry.setAttribute("color", new THREE.BufferAttribute(cardCol, 3));
  cardGeometry.setIndex(new THREE.BufferAttribute(cardIdx, 1));
  const cardMesh = new THREE.Mesh(cardGeometry, new THREE.MeshLambertMaterial({ map: leafAtlas, alphaTest: 0.32, vertexColors: true }));
  cardMesh.castShadow = true;
  cardMesh.receiveShadow = false;
  cardMesh.frustumCulled = false;
  scene.add(cardMesh);

  // 树冠内核：一团压暗的低模叶团垫在枝干中间，卡片之间不再透出天空
  const coreMesh = new THREE.InstancedMesh(lumpGeometry(606, 1, 0.8, 0.3), new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }), trees.length);
  trees.forEach((tree, i) => {
    quat.setFromEuler(euler.set(0, treeRand() * Math.PI * 2, 0));
    matrix.compose(pos.set(tree.x, tree.y + 4.4 * tree.s, tree.z), quat, scl.set(2.1 * tree.s, 1.6 * tree.s, 2.1 * tree.s));
    coreMesh.setMatrixAt(i, matrix);
    coreMesh.setColorAt(i, tint.setHex(tree.tint).multiplyScalar(0.74));
  });
  coreMesh.instanceColor.needsUpdate = true;
  coreMesh.castShadow = true;
  coreMesh.receiveShadow = true;
  scene.add(coreMesh);

  // 荔枝果：成串挂在朝向镜头一侧的叶簇上
  const fruitSpots = [];
  for (const tree of trees) {
    const own = cards.slice(tree.cardStart, tree.cardEnd).filter(card => card.p.z > tree.z - 0.5);
    for (let k = 0; k < 5 && own.length; k++) {
      const card = own[Math.floor(treeRand() * own.length)];
      for (let j = 0; j < 3; j++) {
        fruitSpots.push([card.p.x + (treeRand() - 0.5) * 0.5, card.p.y + (treeRand() - 0.5) * 0.4 - 0.2, card.p.z + (treeRand() - 0.5) * 0.5 + 0.2]);
      }
    }
  }
  const fruitMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.15, 8, 6), M.fruit, fruitSpots.length);
  fruitSpots.forEach(([x, y, z], i) => {
    matrix.identity();
    matrix.setPosition(x, y, z);
    fruitMesh.setMatrixAt(i, matrix);
    tint.setHex(pick(fruitTints, treeRand)).multiplyScalar(0.85 + treeRand() * 0.25);
    fruitMesh.setColorAt(i, tint);
  });
  fruitMesh.instanceColor.needsUpdate = true;
  fruitMesh.castShadow = true;
  scene.add(fruitMesh);
  /* ---------- 广场绿化：绿篱、圆形花坛、旗杆 ---------- */
  const plazaRand = mulberry(2718);
  const hedgeMaterial = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true });
  const hedgeNoise = makeSimplex(314);
  const plazaBatch = new Batcher();
  // 中央步道两侧的绿篱：分段修剪，表面按噪声起伏，顶面提亮、底部压暗
  for (const side of [-1, 1]) {
    for (let z = 34; z < 96; z += 12.4) {
      const g = new THREE.BoxGeometry(1.25, 0.8, 11.6, 3, 2, 24);
      const p = g.attributes.position;
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), y = p.getY(i), zz = p.getZ(i);
        p.setXYZ(i,
          x + 0.07 * hedgeNoise(y * 2.6 + 3, zz * 2.6),
          y + 0.06 * hedgeNoise(x * 2.6 + 11, zz * 2.6 + 5),
          zz + 0.07 * hedgeNoise(x * 2.6 + 7, y * 2.6 + 13));
      }
      g.computeVertexNormals();
      paint(g, (c, x, y) => c.setScalar(0.62 + 0.42 * THREE.MathUtils.smoothstep(y, -0.4, 0.4)));
      plazaBatch.add(hedgeMaterial, g, side * 16.1, 0.4, z + 5.8, 0, 0, 0, 1, 1, 1, 0x557a4c);
    }
  }
  // 草坪上的圆形花坛：车削的石砌外圈 + 土面 + 一圈花簇与中央灌木
  const planterRing = new THREE.LatheGeometry([
    new THREE.Vector2(3.5, 0), new THREE.Vector2(3.42, 0.6), new THREE.Vector2(3.3, 0.68),
    new THREE.Vector2(3.06, 0.68), new THREE.Vector2(2.96, 0.58), new THREE.Vector2(2.96, 0.4)
  ], 40);
  const bloomGeometry = lumpGeometry(404, 1, 0.72, 0.3);
  const flowerSpots = [];
  const flowerTints = [[0xd8556b, 0xe87a8c, 0xc23f58], [0xe6b23c, 0xf0c860, 0xd99a2a]];
  for (const [x, z, kind] of PLANTERS) {
    plazaBatch.add(M.stone, planterRing, x, 0, z);
    plazaBatch.add(M.grassPlain, new THREE.CylinderGeometry(2.96, 2.96, 0.06, 40), x, 0.44, z);
    for (let i = 0; i < 30; i++) {
      const a = plazaRand() * Math.PI * 2, d = 1.0 + Math.sqrt(plazaRand()) * 1.8;
      flowerSpots.push([x + Math.cos(a) * d, 0.56, z + Math.sin(a) * d, 0.26 + plazaRand() * 0.22, kind ? 1 : 0, i % 5 === 0]);
    }
    plazaBatch.add(hedgeMaterial, bloomGeometry, x, 0.95, z, 0, plazaRand() * 6.28, 0, 0.85, 0.7, 0.85, 0x557a4c);
  }
  const flowerMesh = new THREE.InstancedMesh(lumpGeometry(505, 1, 0.8, 0.22), new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }), flowerSpots.length);
  flowerSpots.forEach(([x, y, z, s, kind, leafy], i) => {
    quat.setFromEuler(euler.set(0, plazaRand() * Math.PI * 2, 0));
    matrix.compose(pos.set(x, y, z), quat, scl.set(s, s * 0.8, s));
    flowerMesh.setMatrixAt(i, matrix);
    tint.setHex(leafy ? 0x5f884e : pick(flowerTints[kind], plazaRand)).multiplyScalar(0.9 + plazaRand() * 0.2);
    flowerMesh.setColorAt(i, tint);
  });
  flowerMesh.instanceColor.needsUpdate = true;
  flowerMesh.castShadow = true;
  flowerMesh.receiveShadow = true;
  scene.add(flowerMesh);
  // 左侧草坪上的一排旗杆：基座 + 杆身 + 杆顶圆球
  const flagZ = [];
  for (let z = 40; z <= 100; z += 5) flagZ.push(z);
  const poleMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.06, 0.09, 9, 8), M.lamp, flagZ.length);
  const flagMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1.7, 1.05), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8, side: THREE.DoubleSide }), flagZ.length);
  const flagTints = [0xc23b3b, 0x2f5fa8, 0xf2efe6, 0xe0b23a, 0x3f8f5a, 0x7a4a9a];
  flagZ.forEach((z, i) => {
    matrix.identity();
    matrix.setPosition(-20.2, 4.5, z);
    poleMesh.setMatrixAt(i, matrix);
    matrix.identity();
    matrix.setPosition(-19.28, 8.2, z);
    flagMesh.setMatrixAt(i, matrix);
    flagMesh.setColorAt(i, tint.setHex(flagTints[i % flagTints.length]));
    plazaBatch.cyl(M.stone, 0.3, 0.36, 0.34, -20.2, 0.17, z, 12);
    plazaBatch.add(M.lamp, new THREE.SphereGeometry(0.12, 10, 8), -20.2, 9.08, z);
  });
  poleMesh.castShadow = true;
  flagMesh.instanceColor.needsUpdate = true;
  scene.add(poleMesh, flagMesh);

  /* ---------- 棕榈 ---------- */
  const palmSpots = [];
  for (let i = 0; i < 8; i++) {
    const side = i % 2 ? 1 : -1;
    palmSpots.push([side * range(18.4, 20.4), 28 + Math.floor(i / 2) * 9 + range(-1.5, 1.5)]);
  }
  const FRONDS = 18, DEAD = 3;
  // 羽状叶贴图：中间一条叶轴，两侧斜向小叶，小叶之间透明（alphaTest 切掉）
  const frondTexture = canvasTexture(256, 64, (ctx, w, h) => {
    const rand = mulberry(808);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = "round";
    for (let i = 0; i < 22; i++) {
      const t = i / 21, y = 3 + t * (h - 10), len = w * 0.47 * Math.sin(Math.PI * (0.1 + 0.86 * t));
      for (const side of [-1, 1]) {
        ctx.strokeStyle = shade(side > 0 ? "#6f9458" : "#5c844a", 0.85 + rand() * 0.3);
        ctx.lineWidth = 6.5;
        ctx.beginPath();
        ctx.moveTo(w / 2, y);
        ctx.lineTo(w / 2 + side * len, y + 6);
        ctx.stroke();
      }
    }
    ctx.strokeStyle = "#93a06a";
    ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h); ctx.stroke();
  });
  const frondMaterial = new THREE.MeshLambertMaterial({ map: frondTexture, alphaTest: 0.25, side: THREE.DoubleSide });
  const deadFrondMaterial = new THREE.MeshLambertMaterial({ map: frondTexture, color: 0xb39a6a, alphaTest: 0.25, side: THREE.DoubleSide });
  const shaftMaterial = new THREE.MeshLambertMaterial({ color: 0x6a8f52 });
  // 树干：上细下粗并带一点弯曲
  const palmTrunkGeometry = new THREE.CylinderGeometry(0.22, 0.42, 1, 12, 6);
  {
    const p = palmTrunkGeometry.attributes.position;
    for (let i = 0; i < p.count; i++) { const t = p.getY(i) + 0.5; p.setX(i, p.getX(i) + 0.35 * t * t); }
    palmTrunkGeometry.computeVertexNormals();
  }
  const palmRand = mulberry(2024);
  const palmTrunk = new THREE.InstancedMesh(palmTrunkGeometry, M.palmTrunk, palmSpots.length);
  const palmCrown = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.26, 0.44, 1.5, 10), shaftMaterial, palmSpots.length);
  const palmLeaf = new THREE.InstancedMesh(frondGeometry(), frondMaterial, palmSpots.length * FRONDS);
  const palmDead = new THREE.InstancedMesh(frondGeometry(), deadFrondMaterial, palmSpots.length * DEAD);
  let pl = 0, pd = 0;
  palmSpots.forEach(([x, z], i) => {
    const h = 7.6 + palmRand() * 2.2, yaw = palmRand() * Math.PI * 2;
    quat.setFromEuler(euler.set(0, yaw, 0));
    matrix.compose(pos.set(x, h / 2, z), quat, scl.set(1, h, 1));
    palmTrunk.setMatrixAt(i, matrix);
    const tx = x + Math.cos(yaw) * 0.35, tz = z - Math.sin(yaw) * 0.35;      // 树干顶端的弯曲偏移
    matrix.compose(pos.set(tx, h + 0.2, tz), quat, scl.set(1, 1, 1));
    palmCrown.setMatrixAt(i, matrix);
    for (let k = 0; k < FRONDS; k++) {
      const upper = k < 6;
      euler.set(upper ? -0.4 + palmRand() * 0.5 : 0.3 + palmRand() * 0.6, yaw + k / FRONDS * Math.PI * 2 + (palmRand() - 0.5) * 0.44, (palmRand() - 0.5) * 0.36, "YXZ");
      const len = (4.9 + palmRand() * 1.3) * (upper ? 0.85 : 1);
      matrix.compose(pos.set(tx, h + 0.75, tz), quat.setFromEuler(euler), scl.set(len, len, len));
      palmLeaf.setMatrixAt(pl++, matrix);
    }
    for (let k = 0; k < DEAD; k++) {                                          // 枯叶垂在树干旁
      const len = 3.2 + palmRand() * 1.2;
      euler.set(1.35 + palmRand() * 0.45, yaw + k / DEAD * Math.PI * 2 + palmRand(), (palmRand() - 0.5) * 0.3, "YXZ");
      matrix.compose(pos.set(tx, h + 0.3, tz), quat.setFromEuler(euler), scl.set(len, len, len));
      palmDead.setMatrixAt(pd++, matrix);
    }
  });
  for (const node of [palmTrunk, palmCrown, palmLeaf, palmDead]) { node.castShadow = true; node.receiveShadow = true; node.frustumCulled = false; scene.add(node); }

  /* ---------- 广场灯柱 ---------- */
  const lampSpots = [];
  for (let i = 0; i < 4; i++) lampSpots.push([-12.4, 40 + i * 18], [12.4, 40 + i * 18]);
  for (const [x, z] of lampSpots) {
    plazaBatch.cyl(M.dark, 0.2, 0.27, 0.5, x, 0.25, z, 12);                   // 基座
    plazaBatch.cyl(M.dark, 0.07, 0.12, 5.0, x, 3.0, z, 12);                   // 杆身
    plazaBatch.cyl(M.dark, 0.17, 0.1, 0.16, x, 5.56, z, 12);                  // 灯座
    plazaBatch.add(M.lampGlobe, new THREE.SphereGeometry(0.3, 16, 12), x, 5.92, z);
    plazaBatch.cyl(M.dark, 0.05, 0.36, 0.2, x, 6.3, z, 12);                   // 灯帽
  }
  plazaBatch.build(scene);
  // 水景两端的石组：噪声位移的低模石块，实例化并逐块给色
  const rockRand = mulberry(1717);
  const rockMesh = new THREE.InstancedMesh(lumpGeometry(909, 1, 0.62, 0.34), new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }), 26);
  for (let i = 0; i < 26; i++) {
    const side = i % 2 ? 1 : -1, x = (side > 0 ? 28.6 : -32.6) + (rockRand() - 0.5) * 3.2, z = 16.5 + rockRand() * 9, s = 0.5 + rockRand() * 1.1;
    quat.setFromEuler(euler.set(rockRand() * 0.5, rockRand() * Math.PI * 2, rockRand() * 0.5));
    matrix.compose(pos.set(x, s * 0.28, z), quat, scl.set(s, s * (0.7 + rockRand() * 0.5), s));
    rockMesh.setMatrixAt(i, matrix);
    tint.setHex(0xb9b2a6).multiplyScalar(0.78 + rockRand() * 0.32);
    rockMesh.setColorAt(i, tint);
  }
  rockMesh.instanceColor.needsUpdate = true;
  rockMesh.castShadow = true;
  rockMesh.receiveShadow = true;
  scene.add(rockMesh);

  /* ---------- 杜鹃山、远山、天际线与薄雾 ---------- */
  const farObjects = [];                 // 远山与天际线：离水面很远，倒影那一遍不必画
  const forestMeshes = [];               // 林冠实例网格：降级时减少实例数
  const hillFloor = new THREE.MeshLambertMaterial({ color: 0x35502f });     // 林下地面：树冠之间露出的缝隙读作阴影
  const ridge = (x, y, z, sx, sy, sz, material) => {
    const node = mesh(new THREE.SphereGeometry(1, 48, 20), material, x, y, z, false, false);
    node.scale.set(sx, sy, sz);
    scene.add(node);
    farObjects.push(node);
  };
  ridge(0, -16, -210, 260, 60, 80, hillFloor);
  ridge(-150, -12, -370, 300, 92, 70, hillFloor);
  ridge(230, -14, -430, 240, 76, 60, hillFloor);

  // 林冠：三种噪声位移的团块 + 叠锥的针叶树，实例化并逐株给色
  const hillSpots = [];
  const scatter = (count, cx, cy, cz, sx, sy, sz, rmin, rmax) => {
    for (let i = 0; i < count; i++) {
      const a = range(0.06, Math.PI - 0.06), b = range(0.1, 1.38), r = range(rmin, rmax);
      hillSpots.push([cx + Math.cos(a) * Math.cos(b) * sx, cy + Math.sin(b) * sy, cz + Math.sin(a) * Math.cos(b) * sz, r]);
    }
  };
  scatter(1500, 0, -16, -210, 258, 59, 78, 3.2, 6.8);
  scatter(820, -150, -12, -370, 298, 91, 68, 3.8, 7.6);
  scatter(700, 230, -14, -430, 238, 75, 58, 3.8, 7.6);
  const forestRand = mulberry(4711);
  const canopyMaterial = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true });
  const canopyVariants = [lumpGeometry(101, 1, 0.72, 0.3), lumpGeometry(202, 1, 0.8, 0.26), lumpGeometry(303, 1, 0.66, 0.34)];
  const canopyBuckets = canopyVariants.map(() => []);
  const coniferSpots = [];
  for (const spot of hillSpots) {
    if (forestRand() < 0.13) coniferSpots.push(spot);
    else canopyBuckets[Math.floor(forestRand() * canopyVariants.length)].push(spot);
  }
  const forestTints = [0x5c8252, 0x668c58, 0x557a4c, 0x6d9460, 0x4f7448, 0x7a9a62];
  const coniferTints = [0x3f6148, 0x486b4e, 0x3a5a44];
  canopyVariants.forEach((geometry, v) => {
    const list = canopyBuckets[v];
    const node = new THREE.InstancedMesh(geometry, canopyMaterial, list.length);
    list.forEach(([x, y, z, r], i) => {
      quat.setFromEuler(euler.set(0, forestRand() * Math.PI * 2, 0));
      matrix.compose(pos.set(x, y, z), quat, scl.set(r, r * (0.8 + forestRand() * 0.35), r));
      node.setMatrixAt(i, matrix);
      tint.setHex(pick(forestTints, forestRand)).multiplyScalar(0.86 + forestRand() * 0.24);
      node.setColorAt(i, tint);
    });
    node.instanceColor.needsUpdate = true;
    node.castShadow = true;
    node.receiveShadow = true;
    node.frustumCulled = false;
    scene.add(node);
    farObjects.push(node);
    forestMeshes.push(node);
  });
  const coniferMesh = new THREE.InstancedMesh(coniferGeometry(6, 8, 7), canopyMaterial, coniferSpots.length);
  coniferSpots.forEach(([x, y, z, r], i) => {
    const s = r * 0.24;
    quat.setFromEuler(euler.set(0, forestRand() * Math.PI * 2, 0));
    matrix.compose(pos.set(x, y - 0.9 * s, z), quat, scl.set(s, s * (0.9 + forestRand() * 0.3), s));
    coniferMesh.setMatrixAt(i, matrix);
    tint.setHex(pick(coniferTints, forestRand)).multiplyScalar(0.9 + forestRand() * 0.2);
    coniferMesh.setColorAt(i, tint);
  });
  coniferMesh.instanceColor.needsUpdate = true;
  coniferMesh.frustumCulled = false;
  scene.add(coniferMesh);
  farObjects.push(coniferMesh);
  forestMeshes.push(coniferMesh);

  // 远处的深圳天际线：两段式塔楼（顶部收窄），入夜后亮灯
  const towerGlow = canvasTexture(128, 256, (ctx, w, h) => {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, w, h);
    const glowRand = mulberry(606);
    for (let y = 6; y < h; y += 10) for (let x = 6; x < w; x += 12) {
      if (glowRand() < 0.3) { ctx.fillStyle = shade("#ffd9a0", 0.5 + glowRand() * 0.5); ctx.fillRect(x, y, 6, 5); }
    }
  }, [2, 6]);
  M.tower.emissiveMap = towerGlow;
  M.tower.emissive.setHex(0xffffff);
  M.tower.emissiveIntensity = 0.5 * (1 - THREE.MathUtils.smoothstep(sunElevation, 0.0, 0.22));
  const TOWERS = 34;
  const towerTints = [0xdbe6ee, 0xc4d4e0, 0xe8e2d8, 0xb8cbd8, 0xd0dbe4, 0xa9bccb, 0xe6dccf];
  const towerRand = mulberry(90210);
  const towers = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), M.tower, TOWERS * 2);
  for (let i = 0; i < TOWERS; i++) {
    const w = 16 + towerRand() * 18, h = 60 + towerRand() * 90;
    const x = -480 + i * 29 + (towerRand() - 0.5) * 14, z = -590 + (towerRand() - 0.5) * 120;
    const setback = towerRand() < 0.55 ? 0.55 + towerRand() * 0.25 : 1;
    matrix.makeScale(w, h, w);
    matrix.setPosition(x, h / 2, z);
    towers.setMatrixAt(i * 2, matrix);
    const h2 = setback < 1 ? 14 + towerRand() * 34 : 0.001;
    matrix.makeScale(w * setback, h2, w * setback);
    matrix.setPosition(x, h + h2 / 2, z);
    towers.setMatrixAt(i * 2 + 1, matrix);
    tint.setHex(pick(towerTints, towerRand)).multiplyScalar(0.85 + towerRand() * 0.2);
    towers.setColorAt(i * 2, tint);
    towers.setColorAt(i * 2 + 1, tint);
  }
  towers.instanceColor.needsUpdate = true;
  scene.add(towers);
  farObjects.push(towers);
  // 平安金融中心的锥形塔尖与一座菱形塔楼
  const peak = mesh(new THREE.CylinderGeometry(9, 21, 205, 4), M.tower, -150, 102, -640, false, false);
  peak.rotation.y = Math.PI / 4;
  scene.add(peak);
  farObjects.push(peak);
  const diamond = mesh(new THREE.CylinderGeometry(16, 16, 135, 4), M.tower, 60, 67, -650, false, false);
  diamond.rotation.y = Math.PI / 4;
  scene.add(diamond);
  farObjects.push(diamond);

  // 薄雾：贴着山脚与水面的大块柔边精灵，给远景一点空气感
  const mistTexture = canvasTexture(256, 128, (ctx, w, h) => {
    const mistRand = mulberry(555);
    for (let i = 0; i < 16; i++) {
      const x = 40 + mistRand() * (w - 80), y = h * 0.5 + (mistRand() - 0.5) * h * 0.3, r = 22 + mistRand() * 34;
      const g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, "rgba(255,255,255,0.20)");
      g.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    }
  });
  const mistSprites = [];
  for (let i = 0; i < 12; i++) {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: mistTexture, transparent: true, depthWrite: false, opacity: 0.5, color: skyHorizon }));
    const angle = range(0, Math.PI * 2), dist = range(140, 520);
    sprite.position.set(Math.cos(angle) * dist, range(-2, 26), -Math.abs(Math.sin(angle) * dist) - 60);
    const size = range(170, 380);
    sprite.scale.set(size, size * range(0.16, 0.26), 1);
    sprite.renderOrder = 2;
    sprite.userData.speed = (0.6 + range(0, 1.2)) * (i % 2 ? 1 : -1);
    scene.add(sprite);
    mistSprites.push(sprite);
  }
  /* ---------- 两侧草坪的花草 ---------- */
  // 做法参考 3D 示例「池塘花园」：叶片与花瓣由参数化网格生成（宽度轮廓、仰角沿长度积分、折叠与起拱、
  // 基部到梢部的颜色渐变与叶脉）；每个顶点带 aMat（风摆幅度、相位、粗糙度、透光度），
  // 材质里做风摆与逆光透射，阴影用同一套风摆的深度材质。
  const windUniforms = {
    uTime: { value: 0 },
    uWind: { value: 1 },
    uWindDir: { value: new THREE.Vector2(0.8, 0.6) },
    uLightDir: { value: sunDir.clone() },
    uTransBias: { value: 0.06 }
  };
  const PLANT_PARS = [
    "attribute vec4 aMat;",
    "uniform float uTime;",
    "uniform float uWind;",
    "uniform vec2 uWindDir;",
    "uniform vec3 uLightDir;",
    "uniform float uTransBias;",
    "varying vec2 vMat;",
    "#ifdef USE_SHADOWMAP",
    "varying vec4 vTransShadowCoord;",
    "#endif"
  ].join("\n");
  const PLANT_SWAY = [
    "{",
    "  float ph = aMat.y;",
    "  float gust = 0.55 + 0.45 * sin( uTime * 0.6 + ph * 0.31 + position.x * 0.21 + position.z * 0.17 );",
    "  float sw = sin( uTime * 1.7 + ph ) * 0.6 + sin( uTime * 3.1 + ph * 2.7 ) * 0.25 + 0.35;",
    "  vec2 wd = uWindDir * ( sw * gust * uWind * aMat.x );",
    "  transformed.xz += wd;",
    "  transformed.y -= length( wd ) * 0.12;",
    "}"
  ].join("\n");
  const PLANT_SHADOW = [
    "#include <worldpos_vertex>",
    "#ifdef USE_SHADOWMAP",
    "  #if NUM_DIR_LIGHT_SHADOWS > 0",
    "    vTransShadowCoord = directionalShadowMatrix[ 0 ] * vec4( worldPosition.xyz + uLightDir * uTransBias, 1.0 );",
    "  #endif",
    "#endif"
  ].join("\n");
  const PLANT_FRAG_PARS = [
    "varying vec2 vMat;",
    "#ifdef USE_SHADOWMAP",
    "varying vec4 vTransShadowCoord;",
    "#endif"
  ].join("\n");
  // 逆光透射：叶片背光面透出暖色，正面边缘再加一点包裹光；阴影用单独算的阴影坐标
  const PLANT_TRANSLUCENCY = [
    "{",
    "  float ndl = dot( geometryNormal, directLight.direction );",
    "  float bk = saturate( -ndl );",
    "  float wrap = saturate( ( ndl + 0.4 ) / 1.4 ) - saturate( ndl );",
    "  if ( ( bk > 0.0 || wrap > 0.0 ) && vMat.y > 0.0 ) {",
    "    float vdl = saturate( dot( geometryViewDir, -directLight.direction ) );",
    "    float ts = 1.0;",
    "    #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0",
    "      ts = receiveShadow ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowBias, directionalLightShadow.shadowRadius, vTransShadowCoord ) : 1.0;",
    "    #endif",
    "    vec3 tcol = material.diffuseColor * vec3( 1.15, 1.08, 0.72 );",
    "    reflectedLight.directDiffuse += directionalLights[ i ].color * ts * tcol * vMat.y * ( bk * ( 0.55 + 0.45 * vdl ) + wrap * 0.5 );",
    "  }",
    "}"
  ].join("\n");
  // 把透射代码插进平行光循环里（只改第一处 RE_Direct 之后的片段：先定位平行光那一段）
  const RE_DIRECT = "RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );";
  const lightsBegin = THREE.ShaderChunk.lights_fragment_begin;
  const dirSection = lightsBegin.indexOf("#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )");
  const reAt = dirSection >= 0 ? lightsBegin.indexOf(RE_DIRECT, dirSection) : -1;
  const plantLightsBegin = reAt >= 0
    ? lightsBegin.slice(0, reAt + RE_DIRECT.length) + "\n" + PLANT_TRANSLUCENCY + "\n" + lightsBegin.slice(reAt + RE_DIRECT.length)
    : lightsBegin;
  const plantMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6, metalness: 0 });
  plantMaterial.onBeforeCompile = shader => {
    shader.uniforms.uTime = windUniforms.uTime;
    shader.uniforms.uWind = windUniforms.uWind;
    shader.uniforms.uWindDir = windUniforms.uWindDir;
    shader.uniforms.uLightDir = windUniforms.uLightDir;
    shader.uniforms.uTransBias = windUniforms.uTransBias;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\n" + PLANT_PARS)
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvMat = aMat.zw;\n" + PLANT_SWAY)
      .replace("#include <worldpos_vertex>", PLANT_SHADOW);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\n" + PLANT_FRAG_PARS)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\nroughnessFactor = clamp( vMat.x, 0.08, 1.0 );")
      .replace("#include <lights_fragment_begin>", plantLightsBegin);
  };
  plantMaterial.customProgramCacheKey = () => "campus-plant-v1";
  const plantDepth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  plantDepth.onBeforeCompile = shader => {
    shader.uniforms.uTime = windUniforms.uTime;
    shader.uniforms.uWind = windUniforms.uWind;
    shader.uniforms.uWindDir = windUniforms.uWindDir;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec4 aMat;\nuniform float uTime;\nuniform float uWind;\nuniform vec2 uWindDir;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\n" + PLANT_SWAY);
  };
  plantDepth.customProgramCacheKey = () => "campus-plant-depth-v1";

  // 植物几何构建器：带变换栈；grid 铺叶片与花瓣，tube 做茎，ellipsoid 做花心
  const TAU = Math.PI * 2;
  class PlantBuilder {
    constructor() {
      this.pos = []; this.col = []; this.mat = []; this.idx = [];
      this.stack = [new THREE.Matrix4()];
      this.v = new THREE.Vector3();
    }
    get top() { return this.stack[this.stack.length - 1]; }
    push(m) { this.stack.push(new THREE.Matrix4().multiplyMatrices(this.top, m)); return this; }
    pop() { this.stack.pop(); return this; }
    vert(x, y, z, r, g, b, amp, phase, ro, tr) {
      this.v.set(x, y, z).applyMatrix4(this.top);
      this.pos.push(this.v.x, this.v.y, this.v.z);
      this.col.push(r, g, b);
      this.mat.push(amp, phase, ro, tr);
      return this.pos.length / 3 - 1;
    }
    grid(segL, segW, fn, mat) {
      const out = { x: 0, y: 0, z: 0, r: 0, g: 0, b: 0 }, base = this.pos.length / 3, row = segW + 1;
      for (let i = 0; i <= segL; i++) {
        const t = i / segL, amp = typeof mat.amp === "function" ? mat.amp(t) : (mat.amp || 0);
        for (let j = 0; j <= segW; j++) {
          fn(t, j / segW, out);
          this.vert(out.x, out.y, out.z, out.r, out.g, out.b, amp, mat.phase || 0, mat.ro === undefined ? 0.6 : mat.ro, mat.tr || 0);
        }
      }
      for (let i = 0; i < segL; i++) for (let j = 0; j < segW; j++) {
        const a = base + i * row + j, b = a + 1, c = a + row, d = c + 1;
        if (mat.flip) this.idx.push(a, b, c, b, d, c); else this.idx.push(a, c, b, b, c, d);
      }
    }
    tube(points, radius, sides, color, mat) {
      const n = points.length, base = this.pos.length / 3, row = sides + 1;
      const T = new THREE.Vector3(), N = new THREE.Vector3(), B = new THREE.Vector3(), ref = new THREE.Vector3();
      for (let i = 0; i < n; i++) {
        const t = n > 1 ? i / (n - 1) : 0, p = points[i], q = points[Math.min(n - 1, i + 1)], o = points[Math.max(0, i - 1)];
        T.set(q[0] - o[0], q[1] - o[1], q[2] - o[2]).normalize();
        N.crossVectors(T, Math.abs(T.y) > 0.9 ? ref.set(1, 0, 0) : ref.set(0, 1, 0)).normalize();
        B.crossVectors(T, N);
        const r = typeof radius === "function" ? radius(t) : radius, c = typeof color === "function" ? color(t) : color;
        const amp = typeof mat.amp === "function" ? mat.amp(t) : (mat.amp || 0);
        for (let k = 0; k <= sides; k++) {
          const a = k / sides * TAU, cx = Math.cos(a) * r, cy = Math.sin(a) * r;
          this.vert(p[0] + N.x * cx + B.x * cy, p[1] + N.y * cx + B.y * cy, p[2] + N.z * cx + B.z * cy, c[0], c[1], c[2], amp, mat.phase || 0, mat.ro === undefined ? 0.6 : mat.ro, mat.tr || 0);
        }
      }
      for (let i = 0; i < n - 1; i++) for (let k = 0; k < sides; k++) {
        const a = base + i * row + k, b = a + 1, c = a + row, d = c + 1;
        this.idx.push(a, b, c, b, d, c);
      }
    }
    ellipsoid(x, y, z, rx, ry, rz, segW, segH, color, mat) {
      const base = this.pos.length / 3, row = segW + 1;
      for (let i = 0; i <= segH; i++) {
        const v = i / segH, phi = v * Math.PI, sy = Math.cos(phi), sr = Math.sin(phi);
        const c = typeof color === "function" ? color(v) : color, amp = typeof mat.amp === "function" ? mat.amp(v) : (mat.amp || 0);
        for (let k = 0; k <= segW; k++) {
          const a = k / segW * TAU;
          this.vert(x + Math.cos(a) * sr * rx, y + sy * ry, z + Math.sin(a) * sr * rz, c[0], c[1], c[2], amp, mat.phase || 0, mat.ro === undefined ? 0.6 : mat.ro, mat.tr || 0);
        }
      }
      for (let i = 0; i < segH; i++) for (let k = 0; k < segW; k++) {
        const a = base + i * row + k, b = a + 1, c = a + row, d = c + 1;
        this.idx.push(a, b, c, b, d, c);
      }
    }
    build() {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(this.pos, 3));
      geometry.setAttribute("color", new THREE.Float32BufferAttribute(this.col, 3));
      geometry.setAttribute("aMat", new THREE.Float32BufferAttribute(this.mat, 4));
      geometry.setIndex(this.idx);
      geometry.computeVertexNormals();
      return geometry;
    }
  }
  const rotY = (yaw, pitch = 0, roll = 0) => new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(-pitch, yaw, roll, "YXZ"));
  const translate = (x, y, z) => new THREE.Matrix4().makeTranslation(x, y, z);
  const scaleBy = s => new THREE.Matrix4().makeScale(s, s, s);
  const UP = new THREE.Vector3(0, 1, 0);
  // 让本地 +Y 指向 dir（茎尖上的花杯、花穗）
  const orientY = (pos, dir, roll = 0) => {
    const q = new THREE.Quaternion().setFromUnitVectors(UP, dir.clone().normalize());
    if (roll) q.multiply(new THREE.Quaternion().setFromAxisAngle(UP, roll));
    return new THREE.Matrix4().compose(pos, q, new THREE.Vector3(1, 1, 1));
  };
  // 让本地 +Z 指向 dir（叶片沿这个方向生长）
  const orientZ = (pos, dir) => {
    const z = dir.clone().normalize(), x = new THREE.Vector3().crossVectors(UP, z);
    if (x.lengthSq() < 1e-10) x.set(1, 0, 0);
    x.normalize();
    const y = new THREE.Vector3().crossVectors(z, x);
    return new THREE.Matrix4().makeBasis(x, y, z).setPosition(pos);
  };
  const rgb = hex => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };
  const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  const hsl = new THREE.Color();
  const jitter = (c, rnd, dh = 0.02, ds = 0.06, dl = 0.05) => {            // 色相/饱和度/明度抖动：同一丛里的花不完全一样
    hsl.setRGB(c[0], c[1], c[2]);
    const h = { h: 0, s: 0, l: 0 };
    hsl.getHSL(h);
    hsl.setHSL((h.h + (rnd() - 0.5) * 2 * dh + 1) % 1, Math.min(1, Math.max(0, h.s + (rnd() - 0.5) * 2 * ds)), Math.min(1, Math.max(0.01, h.l + (rnd() - 0.5) * 2 * dl)));
    return [hsl.r, hsl.g, hsl.b];
  };
  // 微弯的茎：lean 是倾斜量（相对长度），wiggle 是中段的摆动
  const curve = (rnd, len, lean = 0.1, wiggle = 0.05, seg = 5) => {
    const a = lean * len, ox = Math.cos(rnd() * TAU) * a, oz = Math.sin(rnd() * TAU) * a;
    const wx = rnd.range(-wiggle, wiggle) * len, wz = rnd.range(-wiggle, wiggle) * len, pts = [];
    for (let i = 0; i <= seg; i++) {
      const t = i / seg, k = t * t * (3 - 2 * t);
      pts.push([ox * k + wx * Math.sin(Math.PI * t), len * t, oz * k + wz * Math.sin(Math.PI * t)]);
    }
    return pts;
  };
  const pointOn = (pts, t) => {
    const n = pts.length - 1, r = Math.min(Math.max(t, 0), 1) * n, i = Math.min(Math.floor(r), n - 1), f = r - i, a = pts[i], b = pts[i + 1];
    return {
      pos: new THREE.Vector3(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f),
      dir: new THREE.Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize()
    };
  };
  // 叶片/花瓣的宽度轮廓（t 为沿长度的 0..1）
  const PROFILES = {
    linear: t => 1 - t * t * t,
    grass: t => (0.5 + 0.5 * Math.min(1, t * 5)) * Math.pow(1 - t, 0.7),
    strap: t => (0.45 + 0.55 * Math.min(1, t * 4)) * Math.pow(Math.max(0, 1 - t * t * t), 0.7),
    ovate: t => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 0.72))), 0.85),
    lanceolate: t => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 0.55))), 1),
    obovate: t => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 1.45))), 0.85),
    petal: t => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 0.85))), 0.55),
    round: t => Math.sqrt(Math.max(0, 1 - (2 * t - 1) * (2 * t - 1))),
    ray: t => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 0.8))), 0.6),
    tri: t => 1 - t
  };
  // 一片叶/花瓣：脊线按仰角积分得到下垂弧线；横截面带折叠与起拱；颜色从基部渐变到梢部，可加中脉与叶脉
  const leaf = (b, o) => {
    const L = o.L === undefined ? 0.1 : o.L, W = o.W === undefined ? L * 0.35 : o.W;
    const segL = o.segL || 6, segW = o.segW === undefined ? 2 : o.segW;
    const profile = typeof o.profile === "function" ? o.profile : PROFILES[o.profile || "ovate"];
    const base = o.base || 0, elev0 = o.elev0 || 0, bend = o.bend || 0, bendPow = o.bendPow || 1;
    const fold = o.fold === undefined ? 0.15 : o.fold, cup = o.cup || 0, twist = o.twist || 0;
    const c0 = o.c0, c1 = o.c1 || o.c0, cm = o.cm || null, ce = o.ce || null;
    const midK = o.midK === undefined ? 0.4 : o.midK, edgeK = o.edgeK === undefined ? 0.25 : o.edgeK;
    const vein = o.vein || 0, veins = o.veins || 4, ao = o.ao === undefined ? 1 : o.ao, aoPow = o.aoPow || 0.7;
    const amp0 = o.amp0 || 0, amp1 = o.amp1 === undefined ? amp0 : o.amp1;
    const rows = segL + 1, elev = new Float32Array(rows), spineY = new Float32Array(rows), spineZ = new Float32Array(rows);
    for (let i = 0; i < rows; i++) {
      const t = i / segL;
      elev[i] = elev0 + bend * Math.pow(t, bendPow);
      if (i > 0) {
        const tm = (i - 0.5) / segL, em = elev0 + bend * Math.pow(tm, bendPow);
        spineY[i] = spineY[i - 1] + Math.sin(em) * L / segL;
        spineZ[i] = spineZ[i - 1] + Math.cos(em) * L / segL;
      }
    }
    b.grid(segL, segW, (t, u, out) => {
      const i = Math.round(t * segL), w = u * 2 - 1, aw = Math.abs(w), ang = elev[i], ca = Math.cos(ang), sa = -Math.sin(ang);
      const halfW = W * 0.5 * (base + (1 - base) * profile(t));
      const ct = Math.cos(twist * t), st = Math.sin(twist * t), x = w * halfW, yOff = halfW * (fold * aw + cup * w * w);
      out.x = ct * x - st * yOff;
      out.y = spineY[i] + ca * st * x + ca * ct * yOff;
      out.z = spineZ[i] + sa * st * x + sa * ct * yOff;
      let r = c0[0] + (c1[0] - c0[0]) * t, g = c0[1] + (c1[1] - c0[1]) * t, bl = c0[2] + (c1[2] - c0[2]) * t;
      if (cm) { const k = Math.pow(1 - aw, 3) * midK; r += (cm[0] - r) * k; g += (cm[1] - g) * k; bl += (cm[2] - bl) * k; }
      if (ce) { const k = Math.pow(aw, 2.5) * edgeK; r += (ce[0] - r) * k; g += (ce[1] - g) * k; bl += (ce[2] - bl) * k; }
      let k = 1;
      if (vein) k *= 1 + vein * Math.cos(aw * Math.PI * veins);
      if (ao !== 1) k *= ao + (1 - ao) * Math.pow(t, aoPow);
      out.r = r * k; out.g = g * k; out.b = bl * k;
    }, { amp: t => amp0 + (amp1 - amp0) * t, phase: o.phase, ro: o.ro, tr: o.tr });
  };
  const LEAF_DARK = rgb("#4f7a3a"), LEAF_LIGHT = rgb("#8fb060"), STEM = rgb("#6a9050");
  const makeRand = seed => {
    const r = mulberry(seed);
    r.range = (a, b) => a + (b - a) * r();
    r.int = (a, b) => Math.floor(a + (b - a + 1) * r());
    r.pick = list => list[Math.floor(r() * list.length)];
    return r;
  };
  // ---- 物种：尺寸按校园尺度放大（花头 0.2–0.3 m、株高 0.5–1.3 m），远看才读得出 ----
  // 草丛：几十片细叶 + 几支带穗的茎
  const grassClump = (b, rnd, o = {}) => {
    const h = o.h === undefined ? rnd.range(0.7, 1.2) : o.h, n = o.n === undefined ? Math.round(h * 26) : o.n, phase = rnd() * TAU;
    const c0 = o.c0 || rgb("#5a7a3a"), c1 = o.c1 || rgb("#a8b86a"), amp = h * 0.07;
    for (let i = 0; i < n; i++) {
      b.push(rotY(rnd() * TAU, rnd.range(-0.6, 0.6)));
      leaf(b, { L: h * rnd.range(0.55, 1), W: rnd.range(0.03, 0.05), profile: "grass", base: 0.6, elev0: rnd.range(0.9, 1.5), bend: -rnd.range(0.6, 2.2), bendPow: 1.6, fold: 0.4, segL: 4, segW: 1, c0, c1, amp0: 0, amp1: amp, phase, ro: 0.55, tr: 0.55 });
      b.pop();
    }
    const plumes = o.plumes === undefined ? Math.round(h * 5) : o.plumes, plumeC = o.plumeC || rgb("#d8c8a8");
    for (let i = 0; i < plumes; i++) {
      const len = h * rnd.range(0.95, 1.25), pts = curve(rnd, len, 0.2, 0.04, 4), a = amp * (len / h);
      b.tube(pts, 0.008, 3, c1, { amp: t => a * t * t, phase: phase + i, ro: 0.6, tr: 0.2 });
      const tip = pointOn(pts, 1);
      b.push(orientY(tip.pos, tip.dir, 0));
      for (let k = 0; k < 8; k++) {
        b.push(translate(0, -rnd() * 0.2, 0));
        b.push(rotY(k * 2.39996, 0));
        leaf(b, { L: rnd.range(0.09, 0.14), W: 0.03, profile: "linear", base: 0.8, elev0: rnd.range(0.2, 0.9), bend: -0.4, fold: 0.3, segL: 2, segW: 1, c0: mix(plumeC, c1, 0.4), c1: plumeC, amp0: a, amp1: a * 1.3, phase: phase + i, ro: 0.7, tr: 0.5 });
        b.pop(); b.pop();
      }
      b.pop();
    }
  };
  // 雏菊类：一圈舌状花瓣 + 黄色花盘 + 基生叶
  const daisy = (b, rnd, o = {}) => {
    const h = o.h === undefined ? rnd.range(0.5, 0.8) : o.h, phase = rnd() * TAU, amp = h * 0.06;
    const petalC = jitter(rgb(o.petal || "#f6f3ea"), rnd, 0.015, 0.04, 0.04), petalBase = rgb("#f2e6a8"), discC = rgb("#e8b020");
    const pts = curve(rnd, h, 0.06, 0.03, 5);
    b.tube(pts, t => 0.014 * (1 - 0.5 * t), 4, STEM, { amp: t => amp * t * t, phase, ro: 0.6, tr: 0.2 });
    const tip = pointOn(pts, 1), n = o.petals || 13;
    b.push(orientY(tip.pos, tip.dir, 0));                       // 花头朝茎尖方向
    for (let k = 0; k < n; k++) {
      b.push(rotY(k / n * TAU + rnd.range(-0.08, 0.08), rnd.range(-0.1, 0.1)));
      leaf(b, { L: rnd.range(0.18, 0.23), W: 0.075, profile: "ray", base: 0.35, elev0: 0.12, bend: -0.35, fold: 0.2, cup: 0.1, segL: 3, segW: 2, c0: petalBase, c1: petalC, amp0: amp, amp1: amp * 1.2, phase, ro: 0.5, tr: 0.75 });
      b.pop();
    }
    b.ellipsoid(0, 0.025, 0, 0.08, 0.045, 0.08, 8, 3, t => mix(discC, rgb("#c88a10"), t), { amp, phase, ro: 0.7, tr: 0 });
    b.pop();
    for (let k = 0; k < 4; k++) {
      b.push(rotY(rnd() * TAU, 0));
      leaf(b, { L: rnd.range(0.18, 0.26), W: 0.08, profile: "ovate", elev0: rnd.range(0.5, 1.1), bend: -rnd.range(0.4, 0.9), fold: 0.25, segL: 3, segW: 2, c0: LEAF_DARK, c1: LEAF_LIGHT, amp0: 0, amp1: amp * 0.3, phase, ro: 0.6, tr: 0.5 });
      b.pop();
    }
  };
  // 郁金香类：六片花瓣围成花杯 + 两三片长叶
  const tulip = (b, rnd, o = {}) => {
    const h = o.h === undefined ? rnd.range(0.45, 0.7) : o.h, phase = rnd() * TAU, amp = h * 0.05;
    const petalC = jitter(rgb(o.petal || "#d8433a"), rnd, 0.02, 0.06, 0.05), petalBase = mix(petalC, rgb("#f0c040"), 0.45);
    const pts = curve(rnd, h, 0.04, 0.02, 4);
    b.tube(pts, t => 0.016 * (1 - 0.4 * t), 4, STEM, { amp: t => amp * t * t, phase, ro: 0.6, tr: 0.2 });
    const tip = pointOn(pts, 1);
    b.push(orientY(tip.pos, tip.dir, 0));
    for (let k = 0; k < 6; k++) {
      b.push(rotY(k / 6 * TAU, 0));
      leaf(b, { L: 0.22, W: 0.14, profile: "ovate", base: 0.5, elev0: 1.25, bend: -0.55, fold: 0.3, cup: 0.35, segL: 3, segW: 2, c0: petalBase, c1: petalC, amp0: amp, amp1: amp * 1.1, phase, ro: 0.5, tr: 0.7 });
      b.pop();
    }
    b.pop();
    for (let k = 0; k < 3; k++) {
      b.push(rotY(rnd() * TAU, 0));
      leaf(b, { L: h * rnd.range(0.6, 0.85), W: 0.08, profile: "strap", base: 0.5, elev0: rnd.range(0.9, 1.3), bend: -rnd.range(0.4, 1.0), fold: 0.4, segL: 4, segW: 2, c0: rgb("#5a8050"), c1: rgb("#9aa86a"), amp0: 0, amp1: amp * 0.5, phase, ro: 0.55, tr: 0.5 });
      b.pop();
    }
  };
  // 薰衣草类：一丛细茎，茎尖一段轮生的小花组成花穗
  const lavender = (b, rnd, o = {}) => {
    const h = o.h === undefined ? rnd.range(0.7, 1.1) : o.h, n = o.n === undefined ? rnd.int(6, 9) : o.n, phase = rnd() * TAU, amp = h * 0.07;
    const flowerC = jitter(rgb(o.petal || "#8f7fd6"), rnd, 0.02, 0.06, 0.05), darkC = mix(flowerC, rgb("#3a3a7a"), 0.4), stemC = rgb("#7d9470");
    for (let i = 0; i < n; i++) {
      const len = h * rnd.range(0.7, 1.05), pts = curve(rnd, len, 0.12, 0.04, 4), a = amp * (len / h), ph = phase + i * 0.37;
      b.tube(pts, t => 0.01 * (1 - 0.4 * t), 3, stemC, { amp: t => a * t * t, phase: ph, ro: 0.6, tr: 0.2 });
      const spike = rnd.range(0.22, 0.32), whorls = 4;
      for (let w = 0; w < whorls; w++) {
        const p = pointOn(pts, 1 - (w / whorls) * (spike / len) * 0.96), size = 1 - 0.45 * w / whorls;
        b.push(orientY(p.pos, p.dir, 0));
        for (let k = 0; k < 4; k++) {
          b.push(rotY(k / 4 * TAU + w, 0));
          leaf(b, { L: 0.07 * size, W: 0.04 * size, profile: "ovate", elev0: 0.35, bend: -0.5, fold: 0.3, segL: 2, segW: 1, c0: darkC, c1: flowerC, amp0: a, phase: ph, ro: 0.55, tr: 0.7 });
          b.pop();
        }
        b.pop();
      }
    }
    for (let i = 0; i < 14; i++) {
      b.push(rotY(rnd() * TAU, rnd.range(-0.5, 0.5)));
      leaf(b, { L: h * rnd.range(0.25, 0.4), W: 0.025, profile: "linear", base: 0.8, elev0: rnd.range(0.7, 1.35), bend: -rnd.range(0.2, 0.8), fold: 0.3, segL: 2, segW: 1, c0: rgb("#7a9078"), c1: rgb("#a8b8a0"), amp0: 0, amp1: amp * 0.4, phase, ro: 0.6, tr: 0.4 });
      b.pop();
    }
  };
  // 绣球类：几根茎，每根顶着一个由小花拼成的球
  const hydrangea = (b, rnd, o = {}) => {
    const h = o.h === undefined ? rnd.range(0.8, 1.2) : o.h, n = o.n === undefined ? rnd.int(4, 6) : o.n, phase = rnd() * TAU, amp = h * 0.03;
    const flowerC = jitter(rgb(o.petal || "#7a8fe0"), rnd, 0.02, 0.06, 0.05), centerC = mix(flowerC, rgb("#f4f1ea"), 0.5);
    for (let i = 0; i < n; i++) {
      const len = h * rnd.range(0.75, 1.0), pts = curve(rnd, len, 0.1, 0.03, 4), a = amp * (len / h), ph = phase + i;
      b.tube(pts, t => 0.016 * (1 - 0.5 * t), 4, STEM, { amp: t => a * t * t, phase: ph, ro: 0.6, tr: 0.2 });
      const tip = pointOn(pts, 1), R = rnd.range(0.2, 0.28), florets = 18;
      b.push(orientY(tip.pos, tip.dir, 0));
      for (let k = 0; k < florets; k++) {                      // 斐波那契球面分布
        const v = 1 - (k + 0.5) / florets * 1.5, rr = Math.sqrt(Math.max(0, 1 - v * v)), ang = k * 2.39996 + rnd.range(-0.2, 0.2);
        const dir = new THREE.Vector3(Math.cos(ang) * rr, v, Math.sin(ang) * rr), pos = dir.clone().multiplyScalar(R * rnd.range(0.9, 1.05));
        b.push(orientY(pos, dir, rnd() * TAU));
        for (let p = 0; p < 3; p++) {
          b.push(rotY(p / 3 * TAU, 0));
          leaf(b, { L: 0.08, W: 0.09, profile: "round", elev0: 0.3, bend: -0.2, cup: 0.25, fold: 0, segL: 2, segW: 1, c0: centerC, c1: mix(flowerC, rgb("#ffffff"), rnd() * 0.25), amp0: a, phase: ph, ro: 0.55, tr: 0.8 });
          b.pop();
        }
        b.pop();
      }
      b.pop();
    }
    for (let i = 0; i < 6; i++) {
      b.push(rotY(rnd() * TAU, 0));
      leaf(b, { L: rnd.range(0.3, 0.42), W: 0.18, profile: "ovate", elev0: rnd.range(0.5, 1.1), bend: -rnd.range(0.4, 0.9), fold: 0.25, segL: 3, segW: 2, c0: LEAF_DARK, c1: LEAF_LIGHT, cm: LEAF_LIGHT, amp0: 0, amp1: amp * 0.5, phase, ro: 0.6, tr: 0.5 });
      b.pop();
    }
  };
  // 地被：一片贴地的圆叶
  const groundCover = (b, rnd, o = {}) => {
    const R = o.R === undefined ? rnd.range(0.6, 1.0) : o.R, n = Math.round(R * R * 46), phase = rnd() * TAU;
    const c0 = o.c0 || rgb("#4a8a2e"), c1 = o.c1 || rgb("#8fc04a");
    for (let i = 0; i < n; i++) {
      const d = R * Math.sqrt(rnd()), a = rnd() * TAU, el = rnd.range(-0.1, 0.5), az = rnd() * TAU;
      const pos = new THREE.Vector3(Math.cos(a) * d, 0.03 + 0.1 * rnd() * (1 - d / R), Math.sin(a) * d);
      b.push(orientZ(pos, new THREE.Vector3(Math.cos(az) * Math.cos(el), Math.sin(el), Math.sin(az) * Math.cos(el))));
      leaf(b, { L: rnd.range(0.1, 0.15), W: rnd.range(0.09, 0.13), profile: "round", elev0: 0.1, bend: -0.3, fold: 0.1, segL: 2, segW: 1, c0, c1, amp0: 0.004, amp1: 0.012, phase, ro: 0.45, tr: 0.5 });
      b.pop();
    }
  };

  // ---- 种植：两侧草坪上成片的花丛，避开树、花坛、棕榈、旗杆与绿篱 ----
  const driftRand = makeRand(1357);
  const blocked = (x, z, r) => {
    if (Math.abs(x) < 17.6 + r) return true;                                   // 中央步道与绿篱
    if (z < 33 + r || z > 99) return true;                                     // 平台一侧与镜头
    if (PLANTERS.some(([px, pz]) => Math.hypot(px - x, pz - z) < 4.3 + r)) return true;
    if (palmSpots.some(([px, pz]) => Math.hypot(px - x, pz - z) < 1.7 + r)) return true;
    if (x > -21.8 - r && x < -18.8 + r && z > 38 && z < 102) return true;       // 旗杆一排
    if (treeSpots.some(([tx, tz]) => Math.hypot(tx - x, tz - z) < 2.4 + r)) return true;
    return false;
  };
  const drifts = [];
  for (let i = 0; i < 900 && drifts.length < 26; i++) {
    const side = drifts.length % 2 ? 1 : -1, front = driftRand() < 0.62;      // 六成落在镜头看得见的草坪前段
    const x = side * (front ? driftRand.range(21, 37) : driftRand.range(19, 72));
    const z = front ? driftRand.range(66, 98) : driftRand.range(35, 98), r = driftRand.range(1.5, 2.9);
    if (blocked(x, z, r)) continue;
    if (drifts.some(d => Math.hypot(d.x - x, d.z - z) < d.r + r + 1.0)) continue;
    drifts.push({ x, z, r });
  }
  const KINDS = [
    { name: "grass", fn: grassClump, w: 3 },
    { name: "daisy", fn: daisy, w: 3 },
    { name: "tulip", fn: tulip, w: 2 },
    { name: "lavender", fn: lavender, w: 2 },
    { name: "hydrangea", fn: hydrangea, w: 2 }
  ];
  const PALETTES = {
    daisy: [{ petal: "#f6f3ea" }, { petal: "#f7d7e0" }, { petal: "#fbe9a8" }],
    tulip: [{ petal: "#d8433a" }, { petal: "#e8779a" }, { petal: "#f0b83a" }, { petal: "#f4efe6" }],
    lavender: [{ petal: "#8f7fd6" }, { petal: "#6f5fc0" }, { petal: "#c98fd0" }],
    hydrangea: [{ petal: "#7a8fe0" }, { petal: "#c08ad8" }, { petal: "#f0a0c0" }, { petal: "#f6f4ee" }]
  };
  const plantRand = makeRand(4711);
  const pickKind = () => {
    let x = plantRand() * KINDS.reduce((s, k) => s + k.w, 0);
    for (const k of KINDS) { if ((x -= k.w) <= 0) return k; }
    return KINDS[0];
  };
  const plantBuilder = new PlantBuilder();
  drifts.forEach(d => {
    const main = pickKind(), second = plantRand() < 0.65 ? pickKind() : main;
    const count = Math.round(d.r * d.r * 1.5);
    for (let i = 0; i < count; i++) {
      const a = plantRand() * TAU, d2 = Math.sqrt(plantRand()) * d.r;
      const kind = plantRand() < 0.72 ? main : second, pal = PALETTES[kind.name] ? plantRand.pick(PALETTES[kind.name]) : {};
      plantBuilder.push(translate(d.x + Math.cos(a) * d2, 0, d.z + Math.sin(a) * d2));
      plantBuilder.push(rotY(plantRand() * TAU, 0));
      plantBuilder.push(scaleBy(plantRand.range(1.0, 1.4)));
      kind.fn(plantBuilder, plantRand, pal);
      plantBuilder.pop(); plantBuilder.pop(); plantBuilder.pop();
    }
    for (let i = 0; i < 2; i++) {                                              // 花丛边缘铺一点地被
      const a = plantRand() * TAU, d2 = d.r * plantRand.range(0.5, 1.0);
      plantBuilder.push(translate(d.x + Math.cos(a) * d2, 0, d.z + Math.sin(a) * d2));
      groundCover(plantBuilder, plantRand, {});
      plantBuilder.pop();
    }
  });
  // 绿篱外侧各一条花带：沿步道两侧交替种几种花，是正面视角里最显眼的一段
  const RIBBONS = [[-17.4, ['daisy', 'lavender', 'grass']], [17.4, ['tulip', 'hydrangea', 'grass']]];
  for (const [x0, names] of RIBBONS) {
    let k = 0;
    for (let z = 37; z < 96; z += plantRand.range(1.5, 2.2)) {
      const wanted = names[k++ % names.length];
      const kind = KINDS.find(item => item.name === wanted);
      const pal = PALETTES[kind.name] ? plantRand.pick(PALETTES[kind.name]) : {};
      plantBuilder.push(translate(x0 + plantRand.range(-0.4, 0.4), 0, z + plantRand.range(-0.4, 0.4)));
      plantBuilder.push(rotY(plantRand() * TAU, 0));
      plantBuilder.push(scaleBy(plantRand.range(1.0, 1.35)));
      kind.fn(plantBuilder, plantRand, pal);
      plantBuilder.pop(); plantBuilder.pop(); plantBuilder.pop();
    }
  }
  const plantMesh = new THREE.Mesh(plantBuilder.build(), plantMaterial);
  plantMesh.customDepthMaterial = plantDepth;
  plantMesh.castShadow = true;
  plantMesh.receiveShadow = true;
  plantMesh.frustumCulled = false;                 // 顶点着色器里会摆动，包围盒不可靠
  scene.add(plantMesh);
  farObjects.push(plantMesh);                      // 草坪在水景南侧，倒影那一遍不必画
  /* ---------- 相机与渲染 ---------- */
  // 预览用的近景：?view=library 把相机推到平台前，?view=facade 再贴近主楼正立面，便于检查窗洞、窗台线脚与雨水管
  // ?view=sundial 贴近时光广场的日晷，便于核对晷影方向与时辰刻度
  const closeUp = /[?&]view=library\b/.test(query);
  const facade = /[?&]view=facade\b/.test(query);
  const dialView = /[?&]view=sundial\b/.test(query);
  const lookY = facade ? 14.5 : closeUp ? 11 : dialView ? 3.4 : 7, lookZ = dialView ? 44 : 0;
  const lookAt = new THREE.Vector3(0, lookY, lookZ);
  const basePos = facade ? new THREE.Vector3(9, 14.5, 20) : dialView ? new THREE.Vector3(2, 12, 58) : closeUp ? new THREE.Vector3(0, 11, 40) : new THREE.Vector3(0, 16, 108);
  const sway = dialView ? 0.18 : 1;                                   // 近景里大幅横移会把主体甩出画面
  let pointerX = 0, pointerY = 0, smoothX = 0, smoothY = 0;
  window.addEventListener("pointermove", event => {
    pointerX = (event.clientX / window.innerWidth - 0.5) * 2;
    pointerY = (event.clientY / window.innerHeight - 0.5) * 2;
  }, { passive: true });

  const applyCamera = time => {
    smoothX += (pointerX - smoothX) * 0.04;
    smoothY += (pointerY - smoothY) * 0.04;
    const t = time * 0.00006;               // 约 105 秒一个来回的缓慢横移
    camera.position.set(
      basePos.x + (Math.sin(t) * 7 + smoothX * 3) * sway,
      basePos.y + (Math.sin(t * 1.7) * 0.8 - smoothY * 0.8) * sway,
      basePos.z + Math.cos(t) * 4 * sway
    );
    lookAt.set(smoothX * 1.6 * sway, lookY + smoothY * 1.1 * sway, lookZ);
    camera.lookAt(lookAt);
  };

  const resize = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(w, h, false);
    reflectTarget.setSize(Math.max(64, Math.round(w * pixelRatio * 0.5)), Math.max(64, Math.round(h * pixelRatio * 0.5)));
    const aspect = w / h;
    camera.aspect = aspect;
    const fov = facade ? 40 : dialView ? 36 : closeUp ? 50 : 42;
    camera.fov = aspect < 1.25 ? Math.min(72, fov * Math.pow(1.25 / aspect, 0.62)) : fov;
    camera.updateProjectionMatrix();
    renderer.shadowMap.needsUpdate = true;
    render();
  };

  let reflectEnabled = true;
  const render = () => {
    if (!canvas.clientWidth) return;
    if (reflectEnabled && updateReflection()) {
      pool.visible = false;
      reflectPlane.visible = false;
      for (const node of farObjects) node.visible = false;
      renderer.clippingPlanes = [waterClip];
      renderer.setRenderTarget(reflectTarget);
      renderer.render(scene, mirrorCamera);
      renderer.setRenderTarget(null);
      renderer.clippingPlanes = [];
      for (const node of farObjects) node.visible = true;
      pool.visible = true;
      reflectPlane.visible = true;
    }
    renderer.render(scene, camera);
  };

  let raf = 0, lastTime = 0, acc = 0, frames = 0, slow = 0, degradeStep = 0;
  const loop = now => {
    raf = requestAnimationFrame(loop);
    if (document.hidden || !canvas.clientWidth) { lastTime = now; return; }
    const dt = Math.min(120, now - lastTime);
    lastTime = now;
    acc += dt;
    if (acc < 32) return;                      // 约 30fps，背景不必抢满帧率
    const step = acc / 1000;
    acc = 0;
    applyCamera(now);
    waterNormal.offset.x += step * 0.012;
    waterNormal.offset.y += step * 0.007;
    skyUniforms.uTime.value = now * 0.001;                 // 云层缓慢流动
    windUniforms.uTime.value = now * 0.001;                // 花草随风摆动
    for (const sprite of mistSprites) {                     // 薄雾横向漂移，到头折返
      sprite.position.x += sprite.userData.speed * step;
      if (sprite.position.x > 620) sprite.position.x = -620;
      else if (sprite.position.x < -620) sprite.position.x = 620;
    }
    render();
    // 自适应降级：帧间隔长期过长时先降分辨率并关掉卡片毛玻璃，再不行就停成静帧
    frames++;
    if (dt > 60) slow++;
    if (frames >= 45) {
      if (slow > 28 && degradeStep < 2) {
        degradeStep++;
        if (degradeStep === 1) {
          pixelRatio = 1;
          reflectEnabled = false;                    // 降级时先关掉倒影这一遍额外渲染
          for (const node of forestMeshes) node.count = Math.floor(node.count * 0.6);   // 林冠实例数减到六成
          reflectPlane.visible = false;
          document.documentElement.classList.add("campus-lite");
        } else {
          cancelAnimationFrame(raf);
          raf = 0;
        }
        resize();
      }
      frames = 0;
      slow = 0;
    }
  };

  applyCamera(0);
  resize();
  new ResizeObserver(resize).observe(canvas);
  document.documentElement.classList.add("campus-on");
  if (live) raf = requestAnimationFrame(loop);
  window.__campus = { renderer, scene, camera, render, resize };   // 调试用：控制台里可查看渲染统计
  return { render, resize };
}

startCampus3D();
