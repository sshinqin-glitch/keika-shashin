// 経過写真ツール — 写真も数字もこの端末の中だけ（IndexedDB）に保存する
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL = {
  face: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  pose: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
};
const CLINIC = "S鍼灸整骨院";
const $ = (id) => document.getElementById(id);

// ---------- 保存（IndexedDB） ----------
let dbp;
function db() {
  if (!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open("keika-shashin", 1);
    r.onupgradeneeded = () => {
      const d = r.result;
      d.createObjectStore("patients", { keyPath: "id" });
      const s = d.createObjectStore("photos", { keyPath: "id" });
      s.createIndex("patient", "patientId");
    };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  return dbp;
}
async function tx(store, mode, fn) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, mode);
    const out = fn(t.objectStore(store));
    t.oncomplete = () => res(out && "result" in out ? out.result : out);
    t.onerror = () => rej(t.error);
  });
}
const put = (s, v) => tx(s, "readwrite", (o) => o.put(v));
const del = (s, k) => tx(s, "readwrite", (o) => o.delete(k));
const all = (s) => tx(s, "readonly", (o) => o.getAll());
const photosOf = (pid) => tx("photos", "readonly", (o) => o.index("patient").getAll(pid));
// 変えた時刻（mod）と消した記録（tomb）を残し、「前回から増えた分」のバックアップに使う
async function save(store, v) { v.mod = Date.now(); await put(store, v); }
async function remove(store, id) {
  await del(store, id);
  const t = JSON.parse(localStorage.getItem("tomb") || "[]");
  t.push({ s: store, id, at: Date.now() });
  localStorage.setItem("tomb", JSON.stringify(t));
}
const modOf = (v) => v.mod || v.updated || v.created || 0;
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
if (navigator.storage?.persist) navigator.storage.persist();

// ---------- AI（顔・体の目印さがし） ----------
let vision, detectors = {};
async function detector(kind) {
  if (detectors[kind]) return detectors[kind];
  const lib = await import(`${MP}/vision_bundle.mjs`);
  vision ??= await lib.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const make = async (delegate) => kind === "face"
    ? lib.FaceLandmarker.createFromOptions(vision, { baseOptions: { modelAssetPath: MODEL.face, delegate }, runningMode: "IMAGE", numFaces: 1 })
    : lib.PoseLandmarker.createFromOptions(vision, { baseOptions: { modelAssetPath: MODEL.pose, delegate }, runningMode: "IMAGE", numPoses: 1 });
  try { detectors[kind] = await make("GPU"); } catch { detectors[kind] = await make("CPU"); }
  return detectors[kind];
}
async function findLandmarks(img, mode) {
  const kind = mode === "face" ? "face" : "pose";
  const d = await detector(kind);
  const W = img.width, H = img.height;
  const run = (src) => { const r = d.detect(src); return kind === "face" ? r.faceLandmarks?.[0] : r.landmarks?.[0]; };
  let lm = run(img), box = [0, 0, 1];
  if (!lm) {
    // 小さく写っていて見つからないときは、一部を拡大して探し直す
    const tries = [];
    for (const f of [0.6, 0.4]) {
      const steps = f === 0.6 ? [0.5] : [0.3, 0.5, 0.7];
      for (const cy of steps) for (const cx of steps) tries.push([cx, cy, f]);
    }
    const cv = document.createElement("canvas");
    for (const [cx, cy, f] of tries) {
      const w = W * f, h = H * f, x = Math.min(W - w, Math.max(0, W * cx - w / 2)), y = Math.min(H - h, Math.max(0, H * cy - h / 2));
      cv.width = Math.round(w); cv.height = Math.round(h);
      cv.getContext("2d").drawImage(img, x, y, w, h, 0, 0, cv.width, cv.height);
      lm = run(cv);
      if (lm) { box = [x / W, y / H, f]; break; }
    }
  }
  if (!lm) return null;
  const [ox, oy, f] = box;
  return lm.map((p) => [+(ox + p.x * f).toFixed(5), +(oy + p.y * f).toFixed(5), +(p.visibility ?? 1).toFixed(3)]);
}

// ---------- 数字の計算 ----------
// 患者さんと向かい合って撮る前提：画像の左＝患者さんの右
const deg = (r) => (r * 180) / Math.PI;
const tilt = (a, b) => deg(Math.atan2(b.y - a.y, b.x - a.x)); // ＋なら画像右（患者さんの左）が下
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
function distToLine(p, a, b) {
  return Math.abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / dist(a, b);
}
// 手で回した角度（度）。点も同じだけ回すので、線と数字は見えている向きで出る
const angOf = (ph) => (ph.mode === "video" ? 0 : (ph.adj?.r || 0) + (ph.adj?.q || 0) * 90);
const P = (ph) => {
  const t = (angOf(ph) * Math.PI) / 180, cs = Math.cos(t), sn = Math.sin(t), cx = ph.w / 2, cy = ph.h / 2;
  return (i) => {
    const x = ph.lm[i][0] * ph.w - cx, y = ph.lm[i][1] * ph.h - cy;
    return { x: cx + x * cs - y * sn, y: cy + x * sn + y * cs, v: ph.lm[i][2] };
  };
};

function sideOf(ph) {
  const p = P(ph);
  const vis = (ids) => ids.reduce((s, i) => s + p(i).v, 0);
  const L = vis([7, 11, 23, 27]) >= vis([8, 12, 24, 28]);
  const ids = L ? { ear: 7, sh: 11, hip: 23, knee: 25, ank: 27 } : { ear: 8, sh: 12, hip: 24, knee: 26, ank: 28 };
  const fwd = Math.sign(p(0).x - p(ids.ear).x) || 1; // 鼻のある方が前
  return { ids, fwd };
}

// 各項目: key, 名前, 単位, 説明, better: "zero"(0に近いほど良い) | "none"
const METRICS = {
  face: [
    { key: "eye", name: "目の高さの左右差", unit: "°", better: "zero", side: true },
    { key: "mouth", name: "口角の高さの左右差", unit: "°", better: "zero", side: true },
    { key: "balance", name: "顔の左右のはば差", unit: "%", better: "zero", wide: true },
    { key: "ratio", name: "顔のはば÷長さ", unit: "", better: "none" },
  ],
  front: [
    { key: "shoulder", name: "肩の高さの左右差", unit: "°", better: "zero", side: true },
    { key: "pelvis", name: "腰（骨盤）の高さの左右差", unit: "°", better: "zero", side: true },
    { key: "head", name: "頭の傾き", unit: "°", better: "zero", side: true },
    { key: "shift", name: "上半身の左右のずれ", unit: "%", better: "zero", shift: true },
  ],
  side: [
    { key: "headFwd", name: "頭の前への出かた", unit: "°", better: "zero", fwd: true },
    { key: "trunk", name: "上半身の前への傾き", unit: "°", better: "zero", fwd: true },
    { key: "pelvisPos", name: "腰の前後の位置", unit: "°", better: "zero", fwd: true },
  ],
};
function computeMetrics(ph) {
  if (!ph.lm) return null;
  const p = P(ph);
  if (ph.mode === "face") {
    const cR = p(234), cL = p(454), top = p(10), chin = p(152), bridge = p(168);
    const dR = distToLine(cR, bridge, chin), dL = distToLine(cL, bridge, chin);
    return {
      eye: tilt(p(33), p(263)),
      mouth: tilt(p(61), p(291)),
      balance: ((dL - dR) / ((dL + dR) / 2)) * 100, // ＋なら患者さんの左が広い
      ratio: dist(cR, cL) / dist(top, chin),
      yaw: ((p(1).x - mid(cR, cL).x) / dist(cR, cL)) * 100, // 顔の向き（0なら正面）
    };
  }
  if (ph.mode === "front") {
    const shM = mid(p(11), p(12)), hipM = mid(p(23), p(24));
    const seen = (...ids) => ids.every((i) => p(i).v >= 0.5); // 写っていない所は数字を出さない
    return {
      shoulder: seen(11, 12) ? tilt(p(12), p(11)) : null,
      pelvis: seen(23, 24) ? tilt(p(24), p(23)) : null,
      head: seen(7, 8) ? tilt(p(8), p(7)) : null,
      shift: seen(11, 12, 23, 24) ? ((shM.x - hipM.x) / dist(shM, hipM)) * 100 : null, // ＋なら患者さんの左へ
    };
  }
  const { ids, fwd } = sideOf(ph);
  const ear = p(ids.ear), sh = p(ids.sh), hip = p(ids.hip), ank = p(ids.ank);
  const lean = (top, bot) => (top.v < 0.5 || bot.v < 0.5 ? null : deg(Math.atan2(fwd * (top.x - bot.x), bot.y - top.y))); // ＋なら前へ
  return { headFwd: lean(ear, sh), trunk: lean(sh, hip), pelvisPos: lean(hip, ank) };
}
function describe(m, v) {
  if (v == null || isNaN(v)) return "—";
  const a = Math.abs(v);
  const n = m.unit === "" ? v.toFixed(2) : a.toFixed(1) + m.unit;
  if (m.unit === "" || a < 0.3) return n;
  if (m.side) return `${v > 0 ? "左" : "右"}が下 ${n}`;
  if (m.wide) return `${v > 0 ? "左" : "右"}が広い ${n}`;
  if (m.shift) return `${v > 0 ? "左" : "右"}へ ${n}`;
  if (m.fwd) return `${v > 0 ? "前" : "後ろ"}へ ${n}`;
  return n;
}
function judge(m, a, b) {
  if (m.better !== "zero" || a == null || b == null) return { t: "", c: "neu" };
  const d = Math.abs(a) - Math.abs(b);
  const th = m.unit === "%" ? 1.5 : 0.7;
  if (d > th) return { t: `差が ${d.toFixed(1)}${m.unit} 縮小`, c: "good" };
  if (d < -th) return { t: `差が ${(-d).toFixed(1)}${m.unit} 拡大`, c: "bad" };
  return { t: "ほぼ同じ", c: "neu" };
}

// ---------- そろえて描く ----------
// 基準点と基準の長さをそろえる（自動では回さない＝傾きの数字を消さないため。手で回したときだけ回す）
function anchorOf(ph) {
  if (!ph.lm) return null;
  const p = P(ph);
  if (ph.mode === "face") return { a: p(168), L: dist(p(10), p(152)), fx: 0.5, fy: 0.4, t: 0.36 };
  if (ph.mode === "front") {
    const s = mid(p(11), p(12)), h = mid(p(23), p(24));
    const L = p(23).v >= 0.5 && p(24).v >= 0.5 ? dist(s, h) : dist(p(11), p(12)) * 1.4;
    return { a: s, L, fx: 0.5, fy: 0.26, t: 0.26 };
  }
  const { ids } = sideOf(ph);
  return { a: p(ids.sh), L: dist(p(ids.sh), p(ids.hip)), fx: 0.5, fy: 0.26, t: 0.26 };
}
function placement(ph, W, H) {
  const an = anchorOf(ph);
  if (!an || !an.L) { const odd = Math.round(angOf(ph) / 90) % 2 !== 0, bw = odd ? ph.h : ph.w, bh = odd ? ph.w : ph.h, k = Math.max(W / bw, H / bh); return withAdj(ph, W, H, { k, dx: (W - ph.w * k) / 2, dy: (H - ph.h * k) / 2 }); }
  const k = (an.t * H) / an.L;
  return withAdj(ph, W, H, { k, dx: W * an.fx - an.a.x * k, dy: H * an.fy - an.a.y * k });
}
// 手で直した大きさ（s倍・画面の中心から）と位置（x,y＝画面のはばに対する割合）
function withAdj(ph, W, H, pl) {
  const a = ph.adj;
  if (!a) return pl;
  return { k: pl.k * a.s, dx: W / 2 + (pl.dx - W / 2) * a.s + a.x * W, dy: H / 2 + (pl.dy - H / 2) * a.s + a.y * H };
}
const imgCache = new Map();
function loadImg(ph) {
  if (imgCache.has(ph.id)) return imgCache.get(ph.id);
  const src = ph.mode === "video" ? ph.poster : ph.blob; // 動画は最初の場面の画像
  const pr = new Promise((res) => { if (!src) return res(null); const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = URL.createObjectURL(src); });
  imgCache.set(ph.id, pr);
  return pr;
}
async function drawAligned(cv, ph, lines, W = 900, H = 1200) {
  cv.width = W; cv.height = H;
  const c = cv.getContext("2d");
  c.fillStyle = "#e9e5da"; c.fillRect(0, 0, W, H);
  const img = await loadImg(ph);
  if (!img) return;
  const pl = placement(ph, W, H);
  const k = pl.k, cx = (ph.w * k) / 2, cy = (ph.h * k) / 2;
  c.save(); c.translate(pl.dx + cx, pl.dy + cy); c.rotate((angOf(ph) * Math.PI) / 180);
  c.drawImage(img, -cx, -cy, ph.w * k, ph.h * k); c.restore();
  if (lines && ph.lm) drawLines(c, ph, pl, W, H);
}
function drawLines(c, ph, pl, W, H) {
  const p0 = P(ph);
  const p = (i) => { const q = p0(i); return { x: q.x * pl.k + pl.dx, y: q.y * pl.k + pl.dy }; };
  const lw = W / 220;
  const seg = (a, b, col, ext = 0) => {
    const dx = b.x - a.x, dy = b.y - a.y;
    c.strokeStyle = col; c.lineWidth = lw; c.beginPath();
    c.moveTo(a.x - dx * ext, a.y - dy * ext); c.lineTo(b.x + dx * ext, b.y + dy * ext); c.stroke();
  };
  const dot = (a, col) => { c.fillStyle = col; c.beginPath(); c.arc(a.x, a.y, lw * 1.6, 0, 7); c.fill(); };
  const hline = (y) => { c.setLineDash([lw * 3, lw * 3]); c.strokeStyle = "#ffffffcc"; c.lineWidth = lw * 0.6; c.beginPath(); c.moveTo(0, y); c.lineTo(W, y); c.stroke(); c.setLineDash([]); };
  const vline = (x) => { c.setLineDash([lw * 3, lw * 3]); c.strokeStyle = "#ffffffcc"; c.lineWidth = lw * 0.6; c.beginPath(); c.moveTo(x, 0); c.lineTo(x, H); c.stroke(); c.setLineDash([]); };
  const Y = "#ffd400", B = "#3fa9f5", R = "#ff5a5a";
  if (ph.mode === "face") {
    const e1 = p(33), e2 = p(263), m1 = p(61), m2 = p(291);
    hline(mid(e1, e2).y); hline(mid(m1, m2).y); vline(p(168).x);
    seg(e1, e2, Y, 0.25); seg(m1, m2, B, 0.4); seg(p(168), p(152), R, 0.15);
    [e1, e2, m1, m2, p(234), p(454)].forEach((q) => dot(q, "#fff"));
  } else if (ph.mode === "front") {
    const s1 = p(12), s2 = p(11), h1 = p(24), h2 = p(23), a1 = p(8), a2 = p(7);
    const hipOk = p0(23).v >= 0.5 && p0(24).v >= 0.5;
    hline(mid(s1, s2).y); seg(a1, a2, R, 0.3); seg(s1, s2, Y, 0.15);
    [s1, s2, a1, a2].forEach((q) => dot(q, "#fff"));
    if (hipOk) { hline(mid(h1, h2).y); vline(mid(h1, h2).x); seg(h1, h2, B, 0.3); seg(mid(s1, s2), mid(h1, h2), "#fff"); [h1, h2].forEach((q) => dot(q, "#fff")); }
  } else {
    const { ids } = sideOf(ph);
    const e = p(ids.ear), s = p(ids.sh), h = p(ids.hip), k = p(ids.knee), a = p(ids.ank);
    vline(a.x);
    seg(e, s, R); seg(s, h, Y); seg(h, k, B); seg(k, a, B);
    [e, s, h, k, a].forEach((q) => dot(q, "#fff"));
  }
}

// ---------- 画像の取り込み ----------
async function toPhoto(source, sw, sh, mode, pid, date, stage) {
  // 3:4 の縦長に切り出し、長辺1600pxまでに縮める
  let cw = sw, ch = sh;
  if (cw / ch > 3 / 4) cw = ch * 3 / 4; else ch = cw * 4 / 3;
  const scale = Math.min(1, 1600 / ch);
  const W = Math.round(cw * scale), H = Math.round(ch * scale);
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  cv.getContext("2d").drawImage(source, (sw - cw) / 2, (sh - ch) / 2, cw, ch, 0, 0, W, H);
  const blob = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.88));
  let lm = null;
  try { lm = await findLandmarks(cv, mode); } catch (e) { console.error(e); }
  const ph = { id: uid(), patientId: pid, mode, date: date || today(), stage: stage || "", created: Date.now(), w: W, h: H, blob, lm };
  ph.metrics = computeMetrics(ph);
  await save("photos", ph);
  return ph;
}
const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
const fmtDate = (d) => d.replace(/^\d{4}-0?(\d+)-0?(\d+)$/, "$1/$2");
const STAGE = { pre: "施術前", post: "施術後" };
// 同じ日の写真は同じ「回」として数える
const visitNo = (ph) => [...new Set(cur.photos.map((p) => p.date))].indexOf(ph.date) + 1;
const label = (ph) => `${visitNo(ph)}回目 ${fmtDate(ph.date)}${ph.stage ? " " + STAGE[ph.stage] : ""}${ph.motion ? " " + ph.motion : ""}`;
const shortLabel = (ph) => `${visitNo(ph)}回目${ph.stage ? "・" + STAGE[ph.stage].slice(2) : ""}`;
const stageOrder = (s) => (s === "pre" ? 0 : s === "post" ? 2 : 1);
function busy(msg) { $("busyMsg").textContent = msg; $("busy").classList.toggle("hidden", !msg); }

// ---------- 画面 ----------
let cur = { patient: null, mode: "face", photos: [], a: null, b: null, view: "sbs" };
const MODE_NAME = { face: "顔（正面）", front: "姿勢（正面）", side: "姿勢（横）", video: "動画" };
const isVid = () => cur.mode === "video";

function show(id) {
  ["home", "menu", "patient"].forEach((s) => $(s).classList.toggle("hidden", s !== id));
  $("back").classList.toggle("hidden", id === "home");
  $("menuBtn").classList.toggle("hidden", id !== "home");
  $("renameBtn").classList.toggle("hidden", id !== "patient");
  if (id === "home") { $("title").textContent = "経過写真"; renderHome(); }
  if (id === "menu") { $("title").textContent = "設定・バックアップ"; renderBackupInfo(); }
  window.scrollTo(0, 0);
}
$("back").onclick = () => show("home");
$("menuBtn").onclick = () => show("menu");

async function renderHome() {
  const ps = (await all("patients")).sort((a, b) => (b.updated || 0) - (a.updated || 0));
  const q = $("search").value.trim();
  const list = $("plist"); list.textContent = "";
  for (const p of ps.filter((p) => !q || p.name.includes(q))) {
    const d = document.createElement("div"); d.className = "card";
    const b = document.createElement("b"); b.textContent = p.name;
    const s = document.createElement("small"); s.textContent = p.updated ? "最終 " + new Date(p.updated).toLocaleDateString("ja-JP") : "";
    d.append(b, s, "›");
    d.onclick = () => openPatient(p);
    list.append(d);
  }
  if (!ps.length) list.innerHTML = '<p class="note">まだ患者さんがいません。上のボタンから追加してください。</p>';
}
$("search").oninput = renderHome;
$("newPatient").onclick = async () => {
  const name = prompt("患者さんの名前か番号（例：No.12 山田さん）");
  if (!name?.trim()) return;
  const p = { id: uid(), name: name.trim(), memo: "", created: Date.now(), updated: Date.now() };
  await save("patients", p);
  openPatient(p);
};

async function openPatient(p) {
  cur.patient = p;
  $("title").textContent = p.name;
  $("pName").value = p.name; $("pMemo").value = p.memo || "";
  show("patient");
  $("title").textContent = p.name;
  await loadMode(cur.mode);
}
async function rename(name) {
  name = (name ?? "").trim();
  if (!name || name === cur.patient.name) return;
  cur.patient.name = name; cur.patient.updated = Date.now();
  $("title").textContent = name; $("pName").value = name;
  await save("patients", cur.patient);
}
$("renameBtn").onclick = $("title").onclick = () => {
  if ($("patient").classList.contains("hidden")) return;
  rename(prompt("新しい名前・番号", cur.patient.name));
};
$("pName").onchange = () => { rename($("pName").value); $("pName").value = cur.patient.name; };
$("pMemo").onchange = async () => { cur.patient.memo = $("pMemo").value; await save("patients", cur.patient); };
$("delPatient").onclick = async () => {
  if (!confirm(`「${cur.patient.name}」さんの写真と記録をすべて削除します。元に戻せません。よろしいですか？`)) return;
  for (const ph of await photosOf(cur.patient.id)) await remove("photos", ph.id);
  await remove("patients", cur.patient.id);
  show("home");
};
$("modeTabs").onclick = (e) => { const m = e.target.dataset.m; if (m) loadMode(m); };
$("viewTabs").onclick = (e) => { const v = e.target.dataset.v; if (v) { cur.view = v; renderCompare(); } };

async function loadMode(mode, keep) {
  stopPlay();
  cur.mode = mode;
  $("pickFile").accept = mode === "video" ? "video/*" : "image/*";
  $("shootBtn").textContent = mode === "video" ? "🎥 動画を撮る" : "📷 撮影する";
  $("pickBtn").textContent = mode === "video" ? "動画から追加" : "写真から追加";
  $("labA").textContent = `比べる${mode === "video" ? "動画" : "写真"}（左）`; $("labB").textContent = `比べる${mode === "video" ? "動画" : "写真"}（右）`;
  [...$("modeTabs").children].forEach((b) => b.classList.toggle("on", b.dataset.m === mode));
  cur.photos = (await photosOf(cur.patient.id)).filter((p) => p.mode === mode).sort((a, b) => a.date.localeCompare(b.date) || stageOrder(a.stage) - stageOrder(b.stage) || (a.created || 0) - (b.created || 0));
  cur.photos.forEach((p) => (p.metrics = computeMetrics(p))); // 計算式を直したときも最新の式で出す
  const has = (id) => cur.photos.some((p) => p.id === id);
  if (!keep || !has(cur.a)) cur.a = cur.photos[0]?.id;
  if (!keep && mode === "video" && cur.photos.length) { // 動画は「最新」と「同じ動きの一番古いもの」を比べる
    const last = cur.photos.at(-1);
    const same = cur.photos.find((p) => p.motion === last.motion && p.id !== last.id);
    cur.a = (same || cur.photos[0]).id;
  }
  if (!keep || !has(cur.b) || cur.b === cur.a) cur.b = cur.photos.at(-1)?.id;
  const ix = (id) => cur.photos.findIndex((p) => p.id === id);
  if (ix(cur.a) > ix(cur.b)) [cur.a, cur.b] = [cur.b, cur.a]; // 古い方を左に
  renderStrip(); renderCompare();
}
function renderStrip() {
  const s = $("strip"); s.textContent = "";
  cur.photos.forEach((ph) => {
    const f = document.createElement("figure");
    if (ph.id === cur.a) f.classList.add("a");
    if (ph.id === cur.b) f.classList.add("b");
    const cv = document.createElement("canvas");
    drawAligned(cv, ph, false, 222, 296); // 一覧も体の大きさ・位置をそろえて出す
    const cap = document.createElement("div"); cap.textContent = `${visitNo(ph)}回目 ${fmtDate(ph.date)}`;
    if (ph.stage) { const st = document.createElement("div"); st.className = "st " + ph.stage; st.textContent = STAGE[ph.stage]; cap.append(st); }
    if (ph.motion) { const mv = document.createElement("div"); mv.className = "mv"; mv.textContent = ph.motion; cap.append(mv); }
    const tag = document.createElement("span"); tag.className = "tag";
    tag.textContent = (ph.id === cur.a ? "左" : ph.id === cur.b ? "右" : "") + (ph.lm || ph.mode === "video" ? "" : "?");
    f.onclick = () => editPhoto(ph);
    f.append(cv, cap); if (tag.textContent) f.append(tag);
    s.append(f);
  });
  const noLm = isVid() ? 0 : cur.photos.filter((p) => !p.lm).length;
  $("stripNote").textContent = !cur.photos.length ? `${MODE_NAME[cur.mode]}の写真はまだありません。`
    : (cur.photos.length < 2 ? "2回目を撮ると、比べられます。" : "")
      + (isVid() ? "動画をタップすると、撮影日・施術前後・動きの名前・開始の場面の変更や、比べる動画の選択ができます。動画は1本20秒までです。"
        : "写真をタップすると、撮影日・施術前後の変更や、比べる写真の選択ができます。体の大きさと位置は自動でそろえて表示します。")
      + (noLm ? `「?」の写真は${cur.mode === "face" ? "顔" : "体"}が見つからず、そろえる・数字を出すことができません。` : "");
}

// ---------- 写真の情報（撮影日・施術前後）の入力 ----------
// ph があれば編集（プレビュー・比べる・保存・削除つき）、なければ取り込み時の入力
function askInfo({ ph, date, stage, title, video, motion, cancelText }) {
  return new Promise((done) => {
    let st = stage || "", start = ph?.start || 0;
    $("dlgCancel").textContent = cancelText || "やめる";
    $("dlgMotionWrap").classList.toggle("hidden", !video);
    $("dlgMotion").value = motion || "";
    const dv = $("dlgVid");
    $("dlgVidWrap").classList.toggle("hidden", !(ph && video));
    if (ph && video) {
      dv.src = vurl(ph);
      dv.onloadedmetadata = () => { dv.currentTime = start; };
      $("dlgStart").onclick = () => { start = dv.currentTime; $("dlgNote").textContent = `開始：${start.toFixed(1)}秒の場面`; };
    }
    $("dlgTitle").textContent = title;
    $("dlgDate").value = date;
    const paint = () => [...$("dlgStage").children].forEach((b) => b.classList.toggle("on", b.dataset.s === st));
    paint();
    $("dlgStage").onclick = (e) => { if (e.target.dataset.s != null) { st = e.target.dataset.s; paint(); } };
    $("dlgEdit").classList.toggle("hidden", !ph);
    $("dlgCv").classList.toggle("hidden", !ph || video);
    $("dlgSave").classList.toggle("hidden", !!video);
    $("dlgAdj").classList.toggle("hidden", !ph || !!video);
    let adj = { s: 1, x: 0, y: 0, r: 0, q: 0, ...(ph?.adj || {}) };
    const refId = ph && (ph.id === cur.a ? cur.b : cur.a), ref = cur.photos.find((p) => p.id === refId);
    $("adjRef").parentElement.classList.toggle("hidden", !ref);
    if (ref) $("adjRefTxt").textContent = `${label(ref)} をうすく重ねる（大きさ合わせの目安）`;
    let drawing = false, again = false;
    const preview = async () => { // 調整を見ながら描き直す
      if (drawing) { again = true; return; }
      drawing = true;
      const cv = $("dlgCv");
      await drawAligned(cv, { ...ph, adj }, false, 600, 800);
      if (ref && $("adjRef").checked) {
        const t = document.createElement("canvas"); await drawAligned(t, ref, false, 600, 800);
        const c = cv.getContext("2d"); c.globalAlpha = 0.4; c.drawImage(t, 0, 0); c.globalAlpha = 1;
      }
      drawing = false;
      if (again) { again = false; preview(); }
    };
    const showS = () => { $("adjS").value = Math.round((Math.log(adj.s) / Math.log(4)) * 100); $("adjTxt").textContent = Math.round(adj.s * 100) + "%"; };
    $("adjS").oninput = () => { adj.s = Math.pow(4, $("adjS").value / 100); $("adjTxt").textContent = Math.round(adj.s * 100) + "%"; preview(); };
    const showR = () => { $("adjR").value = adj.r; $("adjRTxt").textContent = (adj.r > 0 ? "+" : "") + adj.r.toFixed(1) + "°"; };
    $("adjR").oninput = () => { adj.r = +$("adjR").value; showR(); preview(); };
    $("adjRL").onclick = () => { adj.q = (adj.q + 3) % 4; preview(); };
    $("adjRR").onclick = () => { adj.q = (adj.q + 1) % 4; preview(); };
    $("adjRef").onchange = preview;
    $("adjReset").onclick = () => { adj = { s: 1, x: 0, y: 0, r: 0, q: 0 }; showS(); showR(); preview(); };
    $("dlgCv").onpointerdown = (e) => {
      const r = $("dlgCv").getBoundingClientRect(), x0 = e.clientX, y0 = e.clientY, ax = adj.x, ay = adj.y;
      const mv = (ev) => { adj.x = ax + (ev.clientX - x0) / r.width; adj.y = ay + (ev.clientY - y0) / r.height; preview(); };
      const up = () => { removeEventListener("pointermove", mv); removeEventListener("pointerup", up); removeEventListener("pointercancel", up); };
      addEventListener("pointermove", mv); addEventListener("pointerup", up); addEventListener("pointercancel", up);
    };
    showS(); showR();
    $("dlgNote").textContent = video ? (ph ? `開始：${start.toFixed(1)}秒の場面` : "") : ph ? (ph.lm ? "大きさと位置をそろえた状態" : "体が見つからないため、そろえていません") : "";
    if (ph && !video) preview();
    $("dlg").classList.remove("hidden");
    const fin = (action) => () => {
      $("dlg").classList.add("hidden");
      dv.pause(); dv.removeAttribute("src"); dv.load();
      const d = $("dlgDate").value;
      done({ action, date: /^\d{4}-\d{2}-\d{2}$/.test(d) ? d : date, stage: st, motion: $("dlgMotion").value.trim(), start,
        adj: adj.s === 1 && !adj.x && !adj.y && !adj.r && !adj.q ? null : adj });
    };
    $("dlgOk").onclick = fin("ok"); $("dlgCancel").onclick = fin("cancel");
    $("dlgL").onclick = fin("left"); $("dlgR").onclick = fin("right");
    $("dlgDel").onclick = fin("delete");
    $("dlgSave").onclick = () => saveAligned({ ...ph, adj });
  });
}
async function editPhoto(ph) {
  const video = ph.mode === "video";
  const r = await askInfo({ ph, date: ph.date, stage: ph.stage, title: label(ph), video, motion: ph.motion });
  if (r.action === "cancel") return;
  if (r.action === "delete") {
    if (!confirm(`この${video ? "動画" : "写真"}を削除しますか？（元に戻せません）`)) return;
    await remove("photos", ph.id); return loadMode(cur.mode, true);
  }
  {
    const { metrics, ...rest } = ph;
    const upd = { ...rest, date: r.date, stage: r.stage };
    if (video) { upd.motion = r.motion; upd.start = r.start; }
    else if (r.action !== "cancel") {
      if (r.adj?.q) { await turnPhoto(upd, r.adj.q); r.adj.q = 0; if (r.adj.s === 1 && !r.adj.x && !r.adj.y && !r.adj.r) r.adj = null; }
      if (r.adj) upd.adj = r.adj; else delete upd.adj;
    }
    await save("photos", upd);
  }
  if (r.action === "left") cur.a = ph.id;
  if (r.action === "right") cur.b = ph.id;
  if (cur.a === cur.b) { // 同じ写真が左右にならないように
    const o = cur.photos.find((p) => p.id !== ph.id);
    if (r.action === "left") cur.b = o?.id; else cur.a = o?.id;
  }
  await loadMode(cur.mode, true);
}
// 90°ずつ回すときは画像そのものを回す（横向きで体が見つからなかった写真も、探し直せるように）
async function turnPhoto(ph, q) {
  const img = await loadImg(ph);
  if (!img) return;
  const odd = q % 2 === 1, W = odd ? ph.h : ph.w, H = odd ? ph.w : ph.h;
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const c = cv.getContext("2d");
  c.translate(W / 2, H / 2); c.rotate((q * Math.PI) / 2); c.drawImage(img, -ph.w / 2, -ph.h / 2);
  const blob = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.92));
  if (!blob) return;
  const turn = ([x, y, v]) => (q === 1 ? [1 - y, x, v] : q === 2 ? [1 - x, 1 - y, v] : [y, 1 - x, v]);
  let lm = ph.lm ? ph.lm.map(turn) : null;
  if (!lm) { try { lm = await findLandmarks(cv, ph.mode); } catch (e) { console.error(e); } }
  Object.assign(ph, { blob, w: W, h: H, lm });
  imgCache.delete(ph.id);
}
async function saveAligned(ph) {
  const cv = document.createElement("canvas");
  await drawAligned(cv, ph, false, 1200, 1600);
  const blob = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.92));
  const file = new File([blob], `${cur.patient.name}_${ph.date}${ph.stage ? "_" + STAGE[ph.stage] : ""}.jpg`, { type: "image/jpeg" });
  if (navigator.canShare?.({ files: [file] })) { try { await navigator.share({ files: [file] }); } catch {} }
  else { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = file.name; a.click(); }
}
function fillSelect(sel, val) {
  sel.textContent = "";
  cur.photos.forEach((ph) => sel.append(new Option(label(ph), ph.id)));
  sel.value = val;
}
$("selA").onchange = () => { cur.a = $("selA").value; renderStrip(); renderCompare(); };
$("selB").onchange = () => { cur.b = $("selB").value; renderStrip(); renderCompare(); };
$("showLines").onchange = () => renderCompare();

let slideX = 0.5;
async function renderCompare() {
  const ok = cur.photos.length >= 2;
  $("cmpArea").classList.toggle("hidden", !ok);
  if (!ok) return;
  fillSelect($("selA"), cur.a); fillSelect($("selB"), cur.b);
  const A = cur.photos.find((p) => p.id === cur.a), B = cur.photos.find((p) => p.id === cur.b);
  $("photoCmp").classList.toggle("hidden", isVid());
  $("vVid").classList.toggle("hidden", !isVid());
  if (isVid()) return setupVideos(A, B);
  const lines = $("showLines").checked;
  [...$("viewTabs").children].forEach((b) => b.classList.toggle("on", b.dataset.v === cur.view));
  $("vSbs").classList.toggle("hidden", cur.view !== "sbs");
  $("vSlide").classList.toggle("hidden", cur.view !== "slide");
  $("vOver").classList.toggle("hidden", cur.view !== "over");
  if (cur.view === "sbs") {
    await Promise.all([drawAligned($("cvA"), A, lines), drawAligned($("cvB"), B, lines)]);
    $("capA").textContent = label(A); $("capB").textContent = label(B);
  } else if (cur.view === "slide") {
    await Promise.all([drawAligned($("cvS1"), A, lines), drawAligned($("cvS2"), B, lines)]);
    setSlide(slideX);
  } else {
    const a = document.createElement("canvas"), b = document.createElement("canvas");
    await Promise.all([drawAligned(a, A, lines), drawAligned(b, B, lines)]);
    const o = $("cvO"); o.width = a.width; o.height = a.height;
    const draw = () => { const c = o.getContext("2d"); c.globalAlpha = 1; c.drawImage(a, 0, 0); c.globalAlpha = $("overR").value / 100; c.drawImage(b, 0, 0); c.globalAlpha = 1; };
    $("overR").oninput = draw; draw();
  }
  renderMetrics(A, B);
  renderChart();
}
function setSlide(x) {
  slideX = Math.min(1, Math.max(0, x));
  $("cvS2").style.clipPath = `inset(0 0 0 ${slideX * 100}%)`;
  $("handle").style.left = slideX * 100 + "%";
}
$("vSlide").addEventListener("pointerdown", (e) => {
  const r = $("vSlide").getBoundingClientRect();
  const mv = (ev) => setSlide((ev.clientX - r.left) / r.width);
  mv(e);
  const up = () => { removeEventListener("pointermove", mv); removeEventListener("pointerup", up); removeEventListener("pointercancel", up); };
  addEventListener("pointermove", mv); addEventListener("pointerup", up); addEventListener("pointercancel", up);
});

function renderMetrics(A, B) {
  const t = $("mTable"); t.textContent = "";
  const head = t.insertRow();
  ["", shortLabel(A), shortLabel(B), "変化"].forEach((h) => { const th = document.createElement("th"); th.textContent = h; head.append(th); });
  const turned = (ph) => cur.mode === "face" && Math.abs(ph.metrics?.yaw ?? 0) > 6;
  for (const m of METRICS[cur.mode]) {
    let a = A.metrics?.[m.key], b = B.metrics?.[m.key];
    if (m.key === "balance") { if (turned(A)) a = null; if (turned(B)) b = null; }
    const j = judge(m, a, b);
    const r = t.insertRow();
    [m.name, describe(m, a), describe(m, b)].forEach((v) => (r.insertCell().textContent = v));
    const c = r.insertCell(); c.textContent = m.unit === "" && a != null && b != null ? `${(b - a >= 0 ? "+" : "")}${(b - a).toFixed(2)}` : j.t; c.className = j.c;
  }
  $("mNote").textContent = (cur.mode === "side" ? "0°に近いほど、耳・肩・腰・くるぶしが縦にそろっています。" : "0に近いほど左右がそろっています。「右・左」は患者さんから見た向きです。")
    + " AIが写真から見つけた目印を結んだ線の角度・長さで、骨そのものの測定ではありません。撮り方でも変わる目安です。"
    + (turned(A) || turned(B) ? " 顔が少し横を向いている写真があるため、「はば差」は出していません（正面を向いて撮ると出ます）。" : "");
}
function renderChart() {
  const ms = METRICS[cur.mode].filter((m) => m.better === "zero");
  const pts = cur.photos.filter((p) => p.metrics);
  const val = (p, m) => { const v = p.metrics[m.key]; return v == null || (m.key === "balance" && Math.abs(p.metrics.yaw ?? 0) > 6) ? null : Math.abs(v); };
  if (pts.length < 2) { $("chart").innerHTML = '<p class="note">数字の出た写真が2枚以上で表示します。</p>'; return; }
  const W = 640, H = 260, L = 40, R = 14, T = 14, Bm = 44;
  const cols = ["#e0a100", "#3f7fd6", "#d9534f", "#2e8b57"];
  let maxV = 1;
  ms.forEach((m) => pts.forEach((p) => (maxV = Math.max(maxV, val(p, m) ?? 0))));
  maxV = Math.ceil(maxV);
  const x = (i) => L + (i * (W - L - R)) / (pts.length - 1), y = (v) => T + (1 - v / maxV) * (H - T - Bm);
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-size="12" font-family="-apple-system,sans-serif">`;
  for (let k = 0; k <= 2; k++) { const v = (maxV * k) / 2; s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#eee"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" fill="#999">${v}</text>`; }
  pts.forEach((p, i) => (s += `<text x="${x(i)}" y="${H - Bm + 16}" text-anchor="middle" fill="#999">${shortLabel(p)}</text>`));
  ms.forEach((m, k) => {
    let d = "", pen = false; // 測れなかった回は線をつながない
    pts.forEach((p, i) => { const v = val(p, m); if (v == null) { pen = false; return; } d += `${pen ? "L" : "M"}${x(i)},${y(v)}`; pen = true; s += `<circle cx="${x(i)}" cy="${y(v)}" r="3.5" fill="${cols[k]}"/>`; });
    s += `<path d="${d}" fill="none" stroke="${cols[k]}" stroke-width="2.5"/>`;
    s += `<rect x="${L + k * 150}" y="${H - 16}" width="10" height="10" fill="${cols[k]}"/><text x="${L + k * 150 + 14}" y="${H - 7}" fill="#555">${m.name.replace("の左右差", "").replace("顔の", "")}</text>`;
  });
  $("chart").innerHTML = s + "</svg>";
  $("chart").insertAdjacentHTML("beforeend", '<p class="note">左右差・傾きの大きさ（0に近いほどそろっている）</p>');
}

// ---------- 動画 ----------
const vidURL = new Map();
function vurl(ph) { if (!vidURL.has(ph.id)) vidURL.set(ph.id, URL.createObjectURL(ph.blob)); return vidURL.get(ph.id); }
// 最初の場面を画像にして一覧に使う
async function probeVideo(blob) {
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto";
  const url = URL.createObjectURL(blob);
  v.src = url;
  try {
    await new Promise((res, rej) => {
      const t = setTimeout(() => rej(new Error("timeout")), 10000);
      v.onloadeddata = () => { clearTimeout(t); res(); };
      v.onerror = () => { clearTimeout(t); rej(new Error("動画を読み込めませんでした")); };
      v.play().then(() => v.pause()).catch(() => {});
    });
    v.pause();
    if (!isFinite(v.duration)) { // 長さが分からない動画は、いったん最後まで飛ばして長さを知る
      v.currentTime = 1e7;
      await new Promise((r) => { v.ondurationchange = () => isFinite(v.duration) && r(); setTimeout(r, 3000); });
    }
    const d = isFinite(v.duration) ? v.duration : null;
    v.currentTime = Math.min(0.1, (d || 1) / 2);
    await new Promise((r) => { v.onseeked = r; setTimeout(r, 1500); });
    const s = Math.min(1, 600 / Math.max(v.videoWidth, v.videoHeight));
    const cv = document.createElement("canvas");
    cv.width = Math.round(v.videoWidth * s); cv.height = Math.round(v.videoHeight * s);
    cv.getContext("2d").drawImage(v, 0, 0, cv.width, cv.height);
    const poster = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.8));
    return { poster, w: cv.width, h: cv.height, duration: d };
  } finally { v.removeAttribute("src"); v.load(); URL.revokeObjectURL(url); }
}
async function saveVideo(blob, { date, stage, motion }, durHint) {
  let info = { poster: null, w: 3, h: 4, duration: null };
  try { info = await probeVideo(blob); } catch (e) { console.error(e); }
  const ph = { id: uid(), patientId: cur.patient.id, mode: "video", date, stage: stage || "", motion: motion || "", start: 0,
    created: Date.now(), w: info.w, h: info.h, blob, poster: info.poster, duration: info.duration ?? durHint ?? null, lm: null };
  await save("photos", ph);
}

// 左右を同時に再生（時計を1つにして、ずれたら合わせ直す）
const vp = { t: 0, t0: 0, p0: 0, rate: 1, playing: false, raf: 0, A: null, B: null };
const pairs = () => [[$("vdA"), vp.A], [$("vdB"), vp.B]];
const lenOf = (v, ph) => Math.max(0, ((isFinite(v.duration) && v.duration) || ph.duration || 0) - (ph.start || 0));
const maxLen = () => Math.max(0.1, ...pairs().map(([v, ph]) => (ph ? lenOf(v, ph) : 0)));
async function setupVideos(A, B) {
  stopPlay();
  vp.A = A; vp.B = B;
  for (const [v, ph, cap] of [[$("vdA"), A, "vcapA"], [$("vdB"), B, "vcapB"]]) {
    $(cap).textContent = label(ph);
    if (v.dataset.id !== ph.id) {
      v.dataset.id = ph.id; v.src = vurl(ph);
      v.poster = (await loadImg(ph))?.src || "";
      v.onloadedmetadata = () => { $("vT").max = maxLen(); seekBoth(vp.t); };
    }
  }
  $("vT").max = maxLen();
  seekBoth(0);
}
function seekBoth(t) {
  vp.t = t; $("vT").value = t;
  for (const [v, ph] of pairs()) if (ph && v.readyState >= 1) v.currentTime = (ph.start || 0) + Math.min(t, lenOf(v, ph));
}
function stopPlay() {
  cancelAnimationFrame(vp.raf); vp.playing = false;
  $("vdA").pause(); $("vdB").pause();
  $("vPlay").textContent = "▶ 同時に再生";
}
function tick() {
  const t = vp.t0 + ((performance.now() - vp.p0) / 1000) * vp.rate, max = maxLen();
  if (t >= max) { stopPlay(); seekBoth(max); return; }
  vp.t = t; $("vT").value = t;
  for (const [v, ph] of pairs()) {
    const L = lenOf(v, ph), want = (ph.start || 0) + Math.min(t, L);
    if (t >= L) { if (!v.paused) v.pause(); continue; }
    if (v.paused) v.play().catch(() => {});
    if (Math.abs(v.currentTime - want) > 0.25) v.currentTime = want;
  }
  vp.raf = requestAnimationFrame(tick);
}
$("vPlay").onclick = () => {
  if (vp.playing) return stopPlay();
  if (vp.t >= maxLen() - 0.05) seekBoth(0);
  vp.playing = true; vp.t0 = vp.t; vp.p0 = performance.now();
  for (const [v] of pairs()) { v.playbackRate = vp.rate; v.play().catch(() => {}); }
  $("vPlay").textContent = "❚❚ 止める";
  tick();
};
$("vSpeed").onclick = () => {
  vp.rate = vp.rate === 1 ? 0.5 : 1;
  $("vSpeed").textContent = vp.rate === 1 ? "ゆっくり（½）" : "ふつうの速さ";
  vp.t0 = vp.t; vp.p0 = performance.now();
  for (const [v] of pairs()) v.playbackRate = vp.rate;
};
$("vT").oninput = () => { stopPlay(); seekBoth(+$("vT").value); };

// ---------- 結果シート ----------
$("sheetBtn").onclick = async () => {
  const A = cur.photos.find((p) => p.id === cur.a), B = cur.photos.find((p) => p.id === cur.b);
  const W = 1080, H = 1500, cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const c = cv.getContext("2d");
  c.fillStyle = "#fff8e1"; c.fillRect(0, 0, W, H);
  c.fillStyle = "#f6c945"; c.fillRect(0, 0, W, 130);
  c.fillStyle = "#2b2b2b"; c.font = "bold 46px -apple-system,'Hiragino Sans',sans-serif"; c.fillText(`${MODE_NAME[cur.mode]}の変化`, 50, 82);
  c.font = "26px -apple-system,'Hiragino Sans',sans-serif"; c.textAlign = "right"; c.fillText(`${cur.patient.name} 様`, W - 50, 82); c.textAlign = "left";
  const pw = 470, phh = 627, py = 170;
  for (const [ph, x, cap] of [[A, 50, label(A)], [B, 560, label(B)]]) {
    const t = document.createElement("canvas"); await drawAligned(t, ph, true, pw * 2, phh * 2);
    c.drawImage(t, x, py, pw, phh);
    c.fillStyle = "#2b2b2b"; c.font = "bold 28px -apple-system,'Hiragino Sans',sans-serif"; c.fillText(cap, x, py + phh + 40);
  }
  let y = py + phh + 100;
  c.font = "bold 30px -apple-system,'Hiragino Sans',sans-serif"; c.fillText("数字で見る変化", 50, y); y += 20;
  c.font = "26px -apple-system,'Hiragino Sans',sans-serif";
  for (const m of METRICS[cur.mode]) {
    y += 62;
    c.strokeStyle = "#e8e0c8"; c.lineWidth = 2; c.beginPath(); c.moveTo(50, y + 20); c.lineTo(W - 50, y + 20); c.stroke();
    let a = A.metrics?.[m.key], b = B.metrics?.[m.key];
    if (m.key === "balance" && cur.mode === "face") { if (Math.abs(A.metrics?.yaw ?? 0) > 6) a = null; if (Math.abs(B.metrics?.yaw ?? 0) > 6) b = null; }
    const j = judge(m, a, b);
    c.fillStyle = "#2b2b2b"; c.fillText(m.name, 50, y);
    c.fillStyle = "#777"; c.fillText(describe(m, a), 470, y); c.fillText("→", 690, y);
    c.fillStyle = "#2b2b2b"; c.fillText(describe(m, b), 730, y);
    if (j.c === "good") { c.fillStyle = "#2e8b57"; c.font = "bold 24px -apple-system,sans-serif"; c.textAlign = "right"; c.fillText("差が縮小", W - 50, y); c.textAlign = "left"; c.font = "26px -apple-system,'Hiragino Sans',sans-serif"; }
  }
  c.fillStyle = "#777"; c.font = "21px -apple-system,'Hiragino Sans',sans-serif";
  c.fillText("※AIが写真から見つけた目印で測った目安です（診断ではありません）。", 50, H - 80);
  c.fillText("「右・左」はご本人から見た向きです。", 50, H - 50);
  c.textAlign = "right"; c.fillStyle = "#2b2b2b"; c.font = "bold 24px -apple-system,'Hiragino Sans',sans-serif"; c.fillText(CLINIC, W - 50, H - 50); c.textAlign = "left";
  const blob = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.92));
  const file = new File([blob], `経過_${cur.patient.name}_${B.date}.jpg`, { type: "image/jpeg" });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); } catch {}
  } else {
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = file.name; a.click();
  }
};

// ---------- カメラ ----------
let stream, facing = "environment";
async function startCam() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1920 }, height: { ideal: 2560 } }, audio: false });
  $("video").srcObject = stream;
  await $("video").play().catch(() => {});
}
let camStage = "pre";
const paintCamStage = () => [...$("camStage").children].forEach((b) => { b.classList.toggle("on", b.dataset.s === camStage); b.classList.toggle(b.dataset.s, true); });
$("camStage").onclick = (e) => { if (e.target.dataset.s) { camStage = e.target.dataset.s; paintCamStage(); } };
$("shootBtn").onclick = async () => {
  // 今日すでに「施術前」を撮っていれば「施術後」から始める
  camStage = cur.photos.some((p) => p.date === today() && p.stage === "pre") ? "post" : "pre";
  paintCamStage();
  const last = cur.photos.at(-1);
  const im = last && (await loadImg(last));
  if (im) { $("ghost").src = im.src; $("ghost").classList.remove("hidden"); }
  else $("ghost").classList.add("hidden");
  $("ghost").style.opacity = $("ghostR").value / 100;
  $("cam").classList.remove("hidden");
  try { await startCam(); } catch (e) { alert("カメラを使えませんでした。設定でカメラを許可してください。"); closeCam(); }
};
function closeCam() { stream?.getTracks().forEach((t) => t.stop()); stream = null; $("cam").classList.add("hidden"); }
$("camClose").onclick = () => {
  if (rec) { rec.onstop = null; if (rec.state === "recording") rec.stop(); rec = null; resetRecUI(); } // 録画中にやめたら捨てる
  closeCam();
};
$("flipBtn").onclick = () => {
  if (rec) return; facing = facing === "environment" ? "user" : "environment"; startCam(); };
$("ghostR").oninput = () => ($("ghost").style.opacity = $("ghostR").value / 100);
let rec = null, recT0 = 0, recTimer = 0;
function resetRecUI() { clearInterval(recTimer); $("shutter").classList.remove("recording"); $("rec").classList.add("hidden"); }
function toggleRec() {
  if (rec) { if (rec.state === "recording") rec.stop(); return; }
  if (!stream || typeof MediaRecorder === "undefined") return alert("この端末では動画を撮れませんでした。「動画から追加」を使ってください。");
  const type = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported?.(t));
  const chunks = [];
  try { rec = new MediaRecorder(stream, type ? { mimeType: type, videoBitsPerSecond: 2_500_000 } : {}); }
  catch { rec = null; return alert("この端末では動画を撮れませんでした。「動画から追加」を使ってください。"); }
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = async () => {
    const dur = (Date.now() - recT0) / 1000, r0 = rec;
    rec = null; resetRecUI(); closeCam();
    const blob = new Blob(chunks, { type: r0.mimeType || type || "video/mp4" });
    let r = { date: today(), stage: camStage, motion: cur.photos.at(-1)?.motion };
    for (;;) { // 「保存しない」→「いいえ」なら入力にもどる
      r = await askInfo({ ...r, video: true, title: "撮った動画", cancelText: "保存しない" });
      if (r.action !== "cancel") break;
      if (confirm("この動画を保存せずに捨てますか？")) return;
    }
    busy("動画を保存しています…");
    try { await saveVideo(blob, r, dur); await touchPatient(); await loadMode(cur.mode); }
    catch (e) { alert("保存できませんでした：" + e.message); }
    busy("");
  };
  rec.start(250); recT0 = Date.now();
  $("shutter").classList.add("recording"); $("rec").classList.remove("hidden");
  recTimer = setInterval(() => {
    const s = (Date.now() - recT0) / 1000;
    $("rec").textContent = `● 録画中 ${s.toFixed(1)}秒（最長20秒）`;
    if (s >= 20 && rec?.state === "recording") rec.stop();
  }, 100);
}
$("shutter").onclick = async () => {
  if (isVid()) return toggleRec();
  const v = $("video");
  if (!v.videoWidth) return;
  const vw = v.videoWidth, vh = v.videoHeight;
  const snap = document.createElement("canvas"); snap.width = vw; snap.height = vh;
  snap.getContext("2d").drawImage(v, 0, 0);
  closeCam();
  busy("体の目印をしらべています…（初回はAIの読み込みで少し時間がかかります）");
  try { await toPhoto(snap, vw, vh, cur.mode, cur.patient.id, today(), camStage); await touchPatient(); await loadMode(cur.mode); }
  catch (e) { alert("保存できませんでした：" + e.message); }
  busy("");
};
async function touchPatient() { cur.patient.updated = Date.now(); await save("patients", cur.patient); }

// 水平器（iPhoneの傾き）
$("levelBtn").onclick = async () => {
  try { if (typeof DeviceMotionEvent?.requestPermission === "function" && (await DeviceMotionEvent.requestPermission()) !== "granted") throw 0; }
  catch { $("level").textContent = "傾きセンサーを使えませんでした"; return; }
  let sx = 0, sy = 0, sz = 0;
  addEventListener("devicemotion", (e) => {
    const g = e.accelerationIncludingGravity; if (!g || g.x == null) return;
    sx = sx * 0.8 + g.x * 0.2; sy = sy * 0.8 + g.y * 0.2; sz = sz * 0.8 + g.z * 0.2;
    let roll = deg(Math.atan2(sx, -sy)); if (Math.abs(roll) > 90) roll = roll > 0 ? roll - 180 : roll + 180;
    const pitch = deg(Math.atan2(sz, Math.hypot(sx, sy)));
    const ok = Math.abs(roll) < 1 && Math.abs(pitch) < 4;
    $("level").textContent = `${ok ? "✓ まっすぐ　" : ""}左右 ${Math.abs(roll).toFixed(1)}°／前後 ${Math.abs(pitch).toFixed(0)}°`;
    $("level").classList.toggle("ok", ok);
  });
};

// 写真から追加（カメラロール）
$("pickBtn").onclick = () => $("pickFile").click();
$("pickFile").onchange = async () => {
  const files = [...$("pickFile").files]; $("pickFile").value = "";
  if (!files.length) return;
  if (isVid()) {
    const big = files.filter((f) => f.size > 150e6);
    if (big.length && !confirm(`大きい動画があります（${Math.round(big[0].size / 1e6)}MB）。iPhoneの空きが少ないと保存できないことがあります。続けますか？`)) return;
    const r = await askInfo({ date: today(), stage: "", video: true, motion: cur.photos.at(-1)?.motion, title: `${files.length}本の動画を追加` });
    if (r.action !== "ok") return;
    for (const [i, f] of files.entries()) {
      busy(`動画を保存しています…（${i + 1}/${files.length}）`);
      try { await saveVideo(f, r); } catch (e) { alert(`${f.name} を保存できませんでした`); }
    }
    busy(""); await touchPatient(); return loadMode(cur.mode);
  }
  const r = await askInfo({ date: today(), stage: "", title: `${files.length}枚の写真を追加` });
  if (r.action !== "ok") return;
  const { date, stage } = r;
  for (const [i, f] of files.entries()) {
    busy(`体の目印をしらべています…（${i + 1}/${files.length}）`);
    try {
      const img = await new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = URL.createObjectURL(f); });
      await toPhoto(img, img.naturalWidth, img.naturalHeight, cur.mode, cur.patient.id, date, stage);
    } catch (e) { alert(`${f.name} を読み込めませんでした`); }
  }
  busy(""); await touchPatient(); await loadMode(cur.mode);
};

// ---------- バックアップ ----------
const b64 = (blob) => new Promise((r) => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(blob); });
const lastBackup = () => +localStorage.getItem("lastBackup") || 0;
async function changedSince(t) {
  const patients = (await all("patients")).filter((v) => !t || modOf(v) > t);
  const photos = (await all("photos")).filter((v) => !t || modOf(v) > t);
  const deleted = JSON.parse(localStorage.getItem("tomb") || "[]").filter((d) => d.at > t);
  return { patients, photos, deleted };
}
async function renderBackupInfo() {
  const t = lastBackup();
  if (!t) { $("bkInfo").textContent = "まだバックアップしていません。はじめは全部が書き出されます。"; return; }
  const c = await changedSince(t);
  const n = c.photos.length, d = c.deleted.length, pn = c.patients.length;
  $("bkInfo").textContent = `前回のバックアップ：${new Date(t).toLocaleString("ja-JP", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })}　`
    + (n || d || pn ? `その後に増えた・変えた写真と動画 ${n}件${pn ? `、患者さん ${pn}人` : ""}${d ? `、削除 ${d}件` : ""}` : "その後の変更はありません");
}
async function exportBackup(full) {
  const at = Date.now(), since = full ? 0 : lastBackup();
  busy("書き出しています…");
  try {
    const c = await changedSince(since);
    if (!full && !c.patients.length && !c.photos.length && !c.deleted.length) { busy(""); return alert("前回のバックアップから変わったものはありません。"); }
    const photos = [];
    for (const p of c.photos) { const { metrics, ...q } = p; photos.push({ ...q, blob: await b64(p.blob), poster: p.poster ? await b64(p.poster) : null }); }
    const data = { app: "keika-shashin", v: 2, kind: since ? "diff" : "full", since, at, patients: c.patients, photos, deleted: since ? c.deleted : [] };
    const blob = new Blob([JSON.stringify(data)], { type: "application/json" });
    const stamp = new Date(at - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 16).replace("T", "_").replace(":", "");
    const file = new File([blob], `経過写真_${since ? "追加分" : "全部"}_${stamp}.json`, { type: "application/json" });
    busy("");
    if (navigator.canShare?.({ files: [file] })) {
      try { await navigator.share({ files: [file] }); } catch (e) { if (e.name === "AbortError") return; throw e; } // やめたときは記録しない
    } else { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = file.name; a.click(); }
    localStorage.setItem("lastBackup", String(at));
    localStorage.setItem("tomb", JSON.stringify(JSON.parse(localStorage.getItem("tomb") || "[]").filter((d) => d.at > at)));
    renderBackupInfo();
  } catch (e) { busy(""); alert("書き出せませんでした：" + e.message); }
}
$("exportBtn").onclick = () => exportBackup(false);
$("exportAllBtn").onclick = () => exportBackup(true);
$("importBtn").onclick = () => $("importFile").click();
$("importFile").onchange = async () => {
  const files = [...$("importFile").files]; $("importFile").value = "";
  if (!files.length) return;
  try {
    const list = [];
    for (const f of files) {
      const d = JSON.parse(await f.text());
      if (d.app !== "keika-shashin") throw new Error(`${f.name} はこのツールのバックアップではありません`);
      list.push(d);
    }
    list.sort((a, b) => (a.at || 0) - (b.at || 0)); // 古いファイルから順に
    const np = list.reduce((s, d) => s + d.photos.length, 0);
    if (!confirm(`${list.length}個のファイル（写真と動画 ${np}件）を古い順に読み込みます。今このiPhoneにある、より新しいデータは上書きしません。`)) return;
    busy("読み込んでいます…");
    const newer = async (store, v) => { const cur = await tx(store, "readonly", (o) => o.get(v.id)); return !cur || modOf(v) >= modOf(cur); };
    for (const d of list) {
      for (const p of d.patients) if (await newer("patients", p)) await put("patients", p);
      for (const p of d.photos) if (await newer("photos", p)) await put("photos", { ...p, blob: await (await fetch(p.blob)).blob(), poster: p.poster ? await (await fetch(p.poster)).blob() : null });
      for (const x of d.deleted || []) {
        const cur = await tx(x.s, "readonly", (o) => o.get(x.id));
        if (cur && modOf(cur) <= x.at) await del(x.s, x.id);
      }
    }
    imgCache.clear(); vidURL.clear();
    busy(""); alert("読み込みました"); show("home");
  } catch (e) { busy(""); alert("読み込めませんでした：" + e.message); }
};

show("home");
