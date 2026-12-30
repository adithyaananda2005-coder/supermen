// Dunia simulasi rumah sakit Supermen (CCv2 inline, tanpa pustaka luar, tanpa internet).
// Semua posisi, rute, waktu, dan teks berasal dari `data` yang dikirim Python
// (jejak eksekusi graph asli, lihat world_trace.py). File ini hanya menggambar dan memutar.
// Tampilan atas (top-down) dengan sosok manusia tampak depan: paling ringan dan paling
// mudah dibaca dibanding isometrik; semua sosok pasien memakai sprite <use> yang sama.

const SVG_NS = "http://www.w3.org/2000/svg"; // namespace XML SVG, bukan permintaan jaringan
const instances = new WeakMap();
const SKIN = ["#F1C9A5", "#D9A57A", "#C28B62", "#8D5A3B"];
const HAIR = ["#2B2522", "#5A3A26", "#1E1B1A", "#7A5A3A", "#9C958C"];
const WALL = "#55626A";
const GREY = "#A3ABB0";
// Rumah sakit hidup: jam populasi disimpan per sesi tab (sessionStorage), sehingga
// rerun Streamlit atau pemasangan ulang komponen tidak memulai populasi dari awal.
const LIVE_STORE = "supermen-rs-hidup:";
const FOCUS_HOLD = 5;   // detik sorotan tetap setelah pasien chat selesai
const POP_SLOW = 0.35;  // populasi melambat selama pasien chat diputar (bawaan)
const AUTO_READ = 2.5;  // demo otomatis: jeda baca setelah animasi pasien chat, lalu aba-aba "done"
const REPLY = {
  request: "Diterima, saya kerjakan.",
  feedback: "Masukan diterima.",
  decision: "Keputusan dicatat.",
  info: "Diterima.",
};

function el(tag, attrs, parent) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

function txt(parent, x, y, value, attrs) {
  const node = el("text", { x, y, ...(attrs || {}) }, parent);
  node.textContent = value;
  return node;
}

function html(tag, cls, parent, value) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (value !== undefined) node.textContent = value;
  if (parent) parent.appendChild(node);
  return node;
}

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const pct = (p) => (p === null || p === undefined ? "-" : (p * 100).toFixed(2) + "%");

function wrap(value, maxChars, maxLines) {
  const words = String(value).split(/\s+/);
  const lines = [];
  let line = "";
  for (const word of words) {
    if ((line + " " + word).trim().length > maxChars && line) {
      lines.push(line);
      line = word;
    } else {
      line = (line + " " + word).trim();
    }
  }
  if (line) lines.push(line);
  if (lines.length > maxLines) {
    const kept = lines.slice(0, maxLines);
    kept[maxLines - 1] = kept[maxLines - 1].replace(/\s*\S*$/, "") + " ...";
    return kept;
  }
  return lines;
}

// ---------- geometri rute ----------

function polyInfo(points) {
  const segs = [];
  let total = 0;
  for (let i = 0; i + 1 < points.length; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[i + 1];
    const len = Math.hypot(x2 - x1, y2 - y1);
    segs.push({ x1, y1, x2, y2, len, start: total });
    total += len;
  }
  return { points, segs, total };
}

function pointAt(info, d) {
  const p = info.points;
  if (!info.segs.length) return { x: p[0][0], y: p[0][1], dx: 0, dy: 0 };
  d = clamp(d, 0, info.total);
  const last = info.segs[info.segs.length - 1];
  for (const s of info.segs) {
    if (d <= s.start + s.len || s === last) {
      const u = s.len ? (d - s.start) / s.len : 1;
      return { x: s.x1 + (s.x2 - s.x1) * u, y: s.y1 + (s.y2 - s.y1) * u, dx: s.x2 - s.x1, dy: s.y2 - s.y1 };
    }
  }
  return { x: last.x2, y: last.y2, dx: 0, dy: 0 };
}

function partialList(info, d) {
  const out = [info.points[0]];
  for (const s of info.segs) {
    if (d >= s.start + s.len) out.push([s.x2, s.y2]);
    else {
      const q = pointAt(info, d);
      out.push([q.x, q.y]);
      break;
    }
  }
  return out;
}

const pointsAttr = (list) => list.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

// ---------- sprite (dibuat sekali, dipakai ulang lewat <use>) ----------

function buildDefs(svg) {
  const defs = el("defs", {}, svg);
  for (const frame of ["stand", "walk-a", "walk-b"]) patientSymbol(defs, frame);
  const env = el("g", { id: "hw-envelope" }, defs);
  el("rect", { x: -8, y: -5.5, width: 16, height: 11, rx: 1.5, fill: "#FFFFFF", stroke: "currentColor", "stroke-width": 1.8 }, env);
  el("path", { d: "M-8 -5.5L0 1.2L8 -5.5", fill: "none", stroke: "currentColor", "stroke-width": 1.5 }, env);
  const heart = el("g", { id: "hw-heart" }, defs);
  el("path", { d: "M0 4.2C-6.4 -0.6 -5.6 -6.6 -2.6 -6.6C-1.2 -6.6 -0.4 -5.8 0 -4.8C0.4 -5.8 1.2 -6.6 2.6 -6.6C5.6 -6.6 6.4 -0.6 0 4.2Z", fill: "#C5352B" }, heart);
  const loop = el("g", { id: "hw-loop-icon" }, defs);
  el("path", { d: "M3.6 -2.6A4.2 4.2 0 1 0 4.1 1.6", fill: "none", stroke: "currentColor", "stroke-width": 1.7, "stroke-linecap": "round" }, loop);
  el("path", { d: "M5.6 -5.2L4.6 -1.2L1.2 -3.4Z", fill: "currentColor" }, loop);
  return defs;
}

function patientSymbol(defs, frame) {
  // Titik asal di telapak kaki. Baju (gaun pasien) memakai currentColor = warna kategori.
  const g = el("g", { id: "hw-patient-" + frame }, defs);
  el("ellipse", { cx: 0, cy: 0, rx: 7.5, ry: 2.4, fill: "rgba(20,30,35,0.2)" }, g);
  const legs = {
    stand: [[-4.4, 10.5], [0.8, 10.5]],
    "walk-a": [[-5.4, 8.6], [1.2, 10.5]],
    "walk-b": [[-4.8, 10.5], [1.8, 8.6]],
  }[frame];
  for (const [x, h] of legs) {
    el("rect", { x, y: -10.5, width: 3.6, height: h, rx: 1.2, fill: "#3B4750" }, g);
    el("rect", { x: x - 0.4, y: -10.5 + h - 1.6, width: 4.4, height: 2, rx: 1, fill: "#1E262B" }, g);
  }
  const swing = { stand: [0, 0], "walk-a": [-1.6, 1.2], "walk-b": [1.2, -1.6] }[frame];
  el("rect", { x: -9.3, y: -21.5 + swing[0], width: 3, height: 9.6, rx: 1.5, fill: "currentColor", stroke: "rgba(0,0,0,0.25)", "stroke-width": 0.5 }, g);
  el("rect", { x: 6.3, y: -21.5 + swing[1], width: 3, height: 9.6, rx: 1.5, fill: "currentColor", stroke: "rgba(0,0,0,0.25)", "stroke-width": 0.5 }, g);
  el("circle", { cx: -7.8, cy: -11.4 + swing[0], r: 1.7, fill: "#E3B48C" }, g);
  el("circle", { cx: 7.8, cy: -11.4 + swing[1], r: 1.7, fill: "#E3B48C" }, g);
  // gelang identitas pasien di pergelangan kiri
  el("rect", { x: -9.6, y: -14.2 + swing[0], width: 3.6, height: 2, rx: 0.6, fill: "#FFFFFF", stroke: "#2F6DB5", "stroke-width": 0.7 }, g);
  el("path", { d: "M-6.6 -10.5L-6.9 -19.5Q-6.6 -23.2 -2.2 -23.2L2.2 -23.2Q6.6 -23.2 6.9 -19.5L6.6 -10.5Z", fill: "currentColor", stroke: "rgba(0,0,0,0.3)", "stroke-width": 0.6 }, g);
  el("path", { d: "M-2.6 -23.2L0 -20.4L2.6 -23.2", fill: "none", stroke: "rgba(255,255,255,0.7)", "stroke-width": 0.8 }, g);
  el("circle", { cx: 0, cy: -28, r: 5.4, fill: "#E3B48C" }, g);
  el("path", { d: "M-5.5 -28.4A5.5 5.5 0 0 1 5.5 -28.4Q3 -31.4 -0.4 -30.8Q-3.6 -31 -5.5 -28.4Z", fill: "#3A2E28" }, g);
  el("circle", { cx: -1.9, cy: -27.6, r: 0.75, fill: "#2A2522" }, g);
  el("circle", { cx: 1.9, cy: -27.6, r: 0.75, fill: "#2A2522" }, g);
}

// Petugas = agen. Satu sosok per ruangan; seragam dan aksesori berbeda per peran.
const ACCESSORY = {
  lobby: ["headset"],
  registration: ["headset", "collar"],
  lab: ["coat", "glasses"],
  server: ["hoodie", "lanyard"],
  workbench: ["cap"],
  simscreen: ["coat", "glasses"],
  chart: ["tie", "clipboard"],
  nurse: ["nursecap", "stethoscope"],
  counter: ["vest", "lanyard"],
  review: ["glasses", "cardigan"],
  files: ["tie"],
  advice: ["coat", "stethoscope", "lanyard"],
};

function staffSprite(parent, x, y, uniform, kind, index, deskless) {
  const skin = SKIN[index % SKIN.length];
  const hair = HAIR[(index * 3) % HAIR.length];
  const acc = ACCESSORY[kind] || [];
  const g = el("g", { class: "staff", transform: `translate(${x} ${y})` }, parent);
  const delay = `${((index * 0.37) % 3).toFixed(2)}s`;
  const body = el("g", { class: "st-body", style: `animation-delay:-${delay}` }, g);
  const coat = acc.includes("coat");
  const torsoFill = coat ? "#FAFAF7" : uniform;
  el("path", { d: "M-11 2L-11 -13Q-11 -21 -4 -21L4 -21Q11 -21 11 -13L11 2Z", fill: torsoFill, stroke: "rgba(0,0,0,0.25)", "stroke-width": 0.8 }, body);
  if (coat) {
    el("path", { d: "M-3.5 -21L0 -13L3.5 -21Z", fill: uniform }, body);
    el("path", { d: "M0 -13L0 2", stroke: "rgba(0,0,0,0.2)", "stroke-width": 0.8 }, body);
  }
  if (acc.includes("vest")) el("path", { d: "M-9 -16L-4 -21L0 -12L4 -21L9 -16L9 2L-9 2Z", fill: "#3E4A52", opacity: 0.85 }, body);
  if (acc.includes("cardigan")) el("path", { d: "M-2 -21L-2 2M2 -21L2 2", stroke: "#F2E6D8", "stroke-width": 1.4 }, body);
  if (acc.includes("hoodie")) el("path", { d: "M-6 -21Q0 -16 6 -21", fill: "none", stroke: "rgba(255,255,255,0.5)", "stroke-width": 1.4 }, body);
  if (acc.includes("collar")) el("path", { d: "M-4 -21L0 -16L4 -21", fill: "#FFFFFF" }, body);
  if (acc.includes("tie")) el("path", { d: "M-1.6 -20L1.6 -20L1 -9L0 -7.5L-1 -9Z", fill: "#8A3B2E" }, body);
  if (acc.includes("lanyard")) {
    el("path", { d: "M-4 -21L0 -11L4 -21", fill: "none", stroke: "#2F6DB5", "stroke-width": 1 }, body);
    el("rect", { x: -2.4, y: -11, width: 4.8, height: 6, rx: 0.8, fill: "#FFFFFF", stroke: "#2F6DB5", "stroke-width": 0.6 }, body);
  }
  if (acc.includes("stethoscope")) el("path", { d: "M-5 -21Q-6 -12 0 -10Q6 -12 5 -21", fill: "none", stroke: "#2A3439", "stroke-width": 1.1 }, body);
  const armFill = coat ? "#FAFAF7" : uniform;
  const armL = el("g", { class: "st-arm-l" }, body);
  el("rect", { x: -15, y: -19, width: 5, height: 18, rx: 2.5, fill: armFill, stroke: "rgba(0,0,0,0.25)", "stroke-width": 0.7 }, armL);
  el("circle", { cx: -12.5, cy: 0, r: 2.6, fill: skin }, armL);
  const armR = el("g", { class: "st-arm-r" }, body);
  el("rect", { x: 10, y: -19, width: 5, height: 18, rx: 2.5, fill: armFill, stroke: "rgba(0,0,0,0.25)", "stroke-width": 0.7 }, armR);
  el("circle", { cx: 12.5, cy: 0, r: 2.6, fill: skin }, armR);
  if (acc.includes("clipboard")) {
    el("rect", { x: 9, y: -9, width: 9, height: 11, rx: 1, fill: "#C9A77C", stroke: "#7A5A3A", "stroke-width": 0.6 }, armR);
    el("rect", { x: 10.4, y: -7.4, width: 6.2, height: 8, fill: "#FFFFFF" }, armR);
  }
  const head = el("g", { class: "st-head", style: `animation-delay:-${delay}` }, body);
  el("rect", { x: -2.2, y: -24.5, width: 4.4, height: 4.5, fill: skin }, head);
  el("circle", { cx: 0, cy: -30, r: 7.4, fill: skin }, head);
  el("path", { d: "M-7.6 -30.5A7.6 7.6 0 0 1 7.6 -30.5Q4.2 -35.6 -0.6 -34.6Q-5 -35 -7.6 -30.5Z", fill: hair }, head);
  el("circle", { cx: -2.6, cy: -29.6, r: 0.95, fill: "#2A2522" }, head);
  el("circle", { cx: 2.6, cy: -29.6, r: 0.95, fill: "#2A2522" }, head);
  el("path", { d: "M-2 -26Q0 -24.6 2 -26", fill: "none", stroke: "#7A4A3A", "stroke-width": 0.8, "stroke-linecap": "round" }, head);
  if (acc.includes("glasses")) {
    el("circle", { cx: -2.8, cy: -29.6, r: 2.2, fill: "none", stroke: "#2A3439", "stroke-width": 0.8 }, head);
    el("circle", { cx: 2.8, cy: -29.6, r: 2.2, fill: "none", stroke: "#2A3439", "stroke-width": 0.8 }, head);
  }
  if (acc.includes("headset")) {
    el("path", { d: "M-7.6 -30A7.6 7.6 0 0 1 7.6 -30", fill: "none", stroke: "#2A3439", "stroke-width": 1.4 }, head);
    el("rect", { x: -9.4, y: -32, width: 3, height: 5, rx: 1.2, fill: "#2A3439" }, head);
    el("path", { d: "M-8 -27Q-7 -23 -3 -24", fill: "none", stroke: "#2A3439", "stroke-width": 0.9 }, head);
  }
  if (acc.includes("nursecap")) {
    el("path", { d: "M-6 -36L6 -36L5 -40L-5 -40Z", fill: "#FFFFFF", stroke: "#C9C3B6", "stroke-width": 0.6 }, head);
    el("use", { href: "#hw-heart", transform: "translate(0 -38.2) scale(0.28)" }, head);
  }
  if (acc.includes("cap")) el("path", { d: "M-7.8 -32Q0 -41 7.8 -32Z M7.8 -32L12 -31", fill: uniform, stroke: uniform, "stroke-width": 1 }, head);
  if (!deskless) {
    el("rect", { x: -38, y: 0, width: 76, height: 18, rx: 3, fill: "#C9A77C", stroke: "#8E6F4A", "stroke-width": 1 }, g);
    el("rect", { x: -11, y: 2.5, width: 22, height: 5, rx: 1, fill: "#2A3439" }, g);
    el("rect", { x: -9, y: 3.3, width: 18, height: 3.2, rx: 0.6, fill: "#8FB8C9" }, g);
  }
  // ikon "sedang memproses" saat petugas bekerja
  const work = el("g", { class: "st-work", transform: "translate(24 -44)" }, g);
  el("rect", { x: -2, y: -7, width: 22, height: 12, rx: 6, fill: "#FFFFFF", stroke: "#0F6E6A", "stroke-width": 1 }, work);
  for (const cx of [4, 9, 14]) el("circle", { class: "dot", cx, cy: -1, r: 1.8, fill: "#0F6E6A" }, work);
  return g;
}

// ---------- perabot per ruangan (koordinat lokal ruangan 250 x 150) ----------

// Monitor EKG dengan garis denyut bergerak (animasi CSS, tanpa JS per frame).
function ekg(g, x, y, w, h) {
  const m = el("g", { class: "ekg", transform: `translate(${x} ${y})` }, g);
  el("rect", { width: w, height: h, rx: 3, fill: "#10292E", stroke: "#0B1C20" }, m);
  const mid = h * 0.58;
  const pts = [];
  for (let bx = 4; bx < w - 4; bx += 26) {
    pts.push(`${bx},${mid}`, `${bx + 8},${mid}`, `${bx + 10},${mid - 3}`, `${bx + 12},${mid}`,
      `${bx + 14},${mid + 3}`, `${bx + 16},${mid - h * 0.42}`, `${bx + 18},${mid + h * 0.22}`, `${bx + 20},${mid}`);
  }
  el("polyline", { class: "ekg-line", points: pts.join(" "), fill: "none", stroke: "#4CE0A8", "stroke-width": 1.4, "stroke-linejoin": "round" }, m);
  el("use", { href: "#hw-heart", transform: `translate(${w - 7} 7) scale(0.55)` }, m);
  return m;
}

// Alat ekokardiografi kecil (troli dengan layar dan probe).
function echoCart(g, x, y) {
  const c = el("g", { transform: `translate(${x} ${y})` }, g);
  el("rect", { x: 0, y: 14, width: 22, height: 26, rx: 2, fill: "#DDE6EA", stroke: "#8FA3AD" }, c);
  el("rect", { x: -2, y: 0, width: 26, height: 16, rx: 2, fill: "#10292E" }, c);
  el("path", { d: "M3 12Q8 3 12 8Q16 13 21 4", fill: "none", stroke: "#8FD3FF", "stroke-width": 1.2 }, c);
  el("path", { d: "M22 24q8 2 6 10", fill: "none", stroke: "#55626A", "stroke-width": 1.2 }, c);
  el("rect", { x: 25, y: 33, width: 5, height: 7, rx: 2, fill: "#55626A" }, c);
  el("circle", { cx: 4, cy: 42, r: 2, fill: "#55626A" }, c);
  el("circle", { cx: 18, cy: 42, r: 2, fill: "#55626A" }, c);
  return c;
}

function furniture(g, kind, accent) {
  const wood = "#C9A77C";
  const dark = "#2A3439";
  const add = (tag, attrs) => el(tag, attrs, g);
  if (kind === "lobby") {
    for (const row of [0, 1]) for (let i = 0; i < 6; i++) {
      add("rect", { x: 13 + i * 19, y: 92 + row * 38, width: 14, height: 9, rx: 2.5, fill: "#7FA3AE", stroke: "#4E7C8A", "stroke-width": 0.8 });
      add("rect", { x: 13 + i * 19, y: 88 + row * 38, width: 14, height: 4, rx: 1.5, fill: "#4E7C8A" });
    }
    add("rect", { x: 12, y: 46, width: 116, height: 22, rx: 3, fill: "#FFFFFF", stroke: "#C9C3B6" });
    el("use", { href: "#hw-heart", transform: "translate(21 57) scale(0.85)" }, g);
    txt(g, 30, 61, "Tunggu poli jantung", { class: "hw-small" });
    // papan "i" meja informasi
    add("circle", { cx: 236, cy: 52, r: 8, fill: "#0F6E6A" });
    txt(g, 236, 56, "i", { "text-anchor": "middle", class: "hw-tag", fill: "#FFFFFF" });
  } else if (kind === "registration") {
    add("rect", { x: 14, y: 52, width: 92, height: 20, rx: 3, fill: wood, stroke: "#8E6F4A" });
    add("rect", { x: 22, y: 44, width: 18, height: 10, rx: 1.5, fill: dark });
    add("circle", { cx: 92, cy: 58, r: 4, fill: "#D9A21B" });
    echoCart(g, 214, 44);
    for (const x of [20, 60, 100]) {
      add("rect", { x: x - 2, y: 92, width: 4, height: 18, fill: "#8A8F93" });
      add("circle", { cx: x, cy: 92, r: 3.4, fill: "#8A8F93" });
    }
    add("path", { d: "M20 95Q40 102 60 95Q80 102 100 95", fill: "none", stroke: "#0F6E6A", "stroke-width": 2 });
    el("use", { href: "#hw-heart", transform: "translate(60 82) scale(0.8)" }, g);
  } else if (kind === "lab") {
    add("rect", { x: 12, y: 52, width: 100, height: 24, rx: 3, fill: "#E6EEF2", stroke: "#9DB2BD" });
    add("rect", { x: 18, y: 54, width: 46, height: 6, rx: 1, fill: "#9DB2BD" });
    // tabung darah: tutup berwarna sesuai jenis pemeriksaan, isi darah gelap
    ["#6A4C93", "#2F6DB5", "#D9A21B", "#2E8B57", "#8A8F93"].forEach((c, i) => {
      add("rect", { x: 20 + i * 9, y: 44, width: 5, height: 14, rx: 2.5, fill: "#FFFFFF", stroke: "#9DB2BD", "stroke-width": 0.7 });
      add("rect", { x: 20 + i * 9, y: 50, width: 5, height: 8, rx: 2.5, fill: "#7A3A3A" });
      add("rect", { x: 19.5 + i * 9, y: 42, width: 6, height: 3.5, rx: 1, fill: c });
    });
    txt(g, 41, 72, "sampel darah", { "text-anchor": "middle", class: "hw-small" });
    add("rect", { x: 80, y: 46, width: 8, height: 18, rx: 2, fill: dark });
    add("circle", { cx: 84, cy: 46, r: 5, fill: "#55626A" });
    add("rect", { x: 74, y: 64, width: 20, height: 4, rx: 1, fill: dark });
  } else if (kind === "server") {
    ekg(g, 14, 106, 100, 18);
    for (const x of [14, 42]) {
      add("rect", { x, y: 42, width: 24, height: 60, rx: 2, fill: "#24343A", stroke: "#11191C" });
      for (let i = 0; i < 6; i++) {
        add("rect", { x: x + 3, y: 46 + i * 9, width: 18, height: 5, rx: 1, fill: "#33464D" });
        add("circle", { cx: x + 18, cy: 48.5 + i * 9, r: 1.1, fill: i % 2 ? "#4CC38A" : "#8FD3FF" });
      }
    }
    add("rect", { x: 72, y: 44, width: 44, height: 30, rx: 2, fill: "#12333A" });
    el("use", { href: "#hw-heart", transform: "translate(84 58) scale(1.1)" }, g);
    [8, 13, 18].forEach((h, i) => add("rect", { x: 94 + i * 6, y: 70 - h, width: 4, height: h, fill: "#4CC38A" }));
  } else if (kind === "workbench") {
    add("rect", { x: 12, y: 54, width: 100, height: 22, rx: 3, fill: wood, stroke: "#8E6F4A" });
    // map rekam medis dan formulir yang sedang diperbaiki
    for (let i = 0; i < 3; i++) add("rect", { x: 20 + i * 4, y: 46 - i * 2, width: 34, height: 26, rx: 2, fill: ["#E8DCC2", "#DCCDAE", "#FFFFFF"][i], stroke: "#B5AE9F", "stroke-width": 0.8 });
    for (let i = 0; i < 4; i++) add("rect", { x: 33, y: 47 + i * 5, width: 18, height: 1.6, fill: "#9AA3A9" });
    add("rect", { x: 66, y: 52, width: 36, height: 20, rx: 2, fill: "#2F6DB5" });
    txt(g, 84, 66, "RM", { "text-anchor": "middle", class: "hw-tag", fill: "#FFFFFF" });
  } else if (kind === "simscreen") {
    add("rect", { x: 12, y: 42, width: 98, height: 46, rx: 3, fill: "#1E2440", stroke: "#11152A" });
    add("polyline", { points: "18,78 30,64 40,70 52,54 62,62 74,50 86,58 104,48", fill: "none", stroke: "#B9A4E6", "stroke-width": 2 });
    el("use", { href: "#hw-heart", transform: "translate(101 50) scale(0.6)" }, g);
    add("polyline", { points: "18,82 34,74 50,78 66,68 82,72 104,64", fill: "none", stroke: "#4CC38A", "stroke-width": 1.4, opacity: 0.8 });
    add("rect", { x: 46, y: 88, width: 30, height: 4, fill: "#55626A" });
  } else if (kind === "chart") {
    add("rect", { x: 16, y: 42, width: 80, height: 54, rx: 3, fill: "#FFFFFF", stroke: "#9AA3A9", "stroke-width": 1.2 });
    [18, 30, 24, 40].forEach((h, i) => add("rect", { x: 26 + i * 15, y: 90 - h, width: 9, height: h, fill: i === 3 ? accent : "#B6BEC4" }));
    add("path", { d: "M24 96L18 112M88 96L94 112", stroke: "#8E6F4A", "stroke-width": 2.5 });
  } else if (kind === "nurse") {
    add("rect", { x: 12, y: 56, width: 84, height: 34, rx: 5, fill: "#FFFFFF", stroke: "#B6BEC4" });
    add("rect", { x: 16, y: 60, width: 18, height: 26, rx: 4, fill: "#E8EEF2" });
    add("rect", { x: 38, y: 58, width: 56, height: 30, rx: 4, fill: "#BFE0DA" });
    ekg(g, 12, 38, 66, 16);
    echoCart(g, 102, 50);
  } else if (kind === "counter") {
    add("rect", { x: 12, y: 50, width: 100, height: 28, rx: 3, fill: "#DCE7EC", stroke: "#9DB2BD" });
    add("path", { d: "M40 50V78M70 50V78", stroke: "#9DB2BD" });
    add("rect", { x: 12, y: 78, width: 100, height: 8, rx: 2, fill: wood });
    add("rect", { x: 30, y: 40, width: 64, height: 12, rx: 2, fill: "#12333A" });
    el("use", { href: "#hw-heart", transform: "translate(38 46) scale(0.55)" }, g);
    txt(g, 62, 49.5, "LOKET", { "text-anchor": "middle", class: "hw-tag", fill: "#FFFFFF" });
  } else if (kind === "review") {
    add("rect", { x: 14, y: 54, width: 90, height: 24, rx: 3, fill: wood, stroke: "#8E6F4A" });
    for (let i = 0; i < 3; i++) add("rect", { x: 22 + i * 3, y: 48 - i * 3, width: 26, height: 30, rx: 1, fill: "#FFFFFF", stroke: "#C9C3B6", "stroke-width": 0.8 });
    add("circle", { cx: 76, cy: 60, r: 7, fill: "#E8F2F5", stroke: dark, "stroke-width": 2 });
    add("path", { d: "M81 65L90 74", stroke: dark, "stroke-width": 3, "stroke-linecap": "round" });
  } else if (kind === "files") {
    for (const x of [12, 44, 76]) {
      add("rect", { x, y: 42, width: 28, height: 62, rx: 2, fill: "#B59A6A", stroke: "#7A6248" });
      for (let i = 0; i < 4; i++) {
        add("rect", { x: x + 3, y: 46 + i * 14.5, width: 22, height: 11, rx: 1, fill: "#CDB68A" });
        add("rect", { x: x + 10, y: 50 + i * 14.5, width: 8, height: 2.4, rx: 1, fill: "#7A6248" });
      }
    }
  } else if (kind === "advice") {
    add("rect", { x: 12, y: 42, width: 60, height: 50, rx: 2, fill: "#8E6F4A" });
    ["#0F6E6A", "#2F6DB5", "#2E8B57", "#D9A21B", "#6A4C93", "#7D868B"].forEach((c, i) => {
      add("rect", { x: 16 + i * 9, y: 46, width: 7, height: 19, fill: c });
      add("rect", { x: 16 + i * 9, y: 69, width: 7, height: 19, fill: c, opacity: 0.75 });
    });
    // poster anatomi jantung (gambar sendiri)
    add("rect", { x: 80, y: 42, width: 34, height: 40, rx: 2, fill: "#FFFFFF", stroke: "#B6BEC4" });
    el("use", { href: "#hw-heart", transform: "translate(97 60) scale(1.6)" }, g);
    add("path", { d: "M92 52q5 -6 10 0", fill: "none", stroke: "#2F6DB5", "stroke-width": 1.5 });
  }
}

// ---------- dunia ----------

function buildWorld(root, data) {
  const svg = root.querySelector(".hw-map");
  svg.replaceChildren();
  const W = data.view.w;
  const H = data.view.h;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  buildDefs(svg);
  const roomsById = Object.fromEntries(data.rooms.map((r) => [r.node, r]));
  const exit = data.exit;
  const stubs = new Set(data.stub_nodes || []);

  // Lantai: halaman luar, gedung, ubin koridor.
  const floor = el("g", {}, svg);
  el("rect", { x: 0, y: 0, width: W, height: H, fill: "#E9ECE6" }, floor);
  const b = data.building;
  el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, fill: "#F2EFE8" }, floor);
  let tiles = "";
  for (let x = b.x + 22; x < b.x + b.w; x += 22) tiles += `M${x} ${b.y}V${b.y + b.h}`;
  for (let y = b.y + 22; y < b.y + b.h; y += 22) tiles += `M${b.x} ${y}H${b.x + b.w}`;
  el("path", { d: tiles, stroke: "#E2DDD2", "stroke-width": 1 }, floor);
  // dinding luar gedung dengan pintu utama menuju pintu keluar
  const half = 22;
  const bottom = b.y + b.h;
  el("path", {
    d: `M${exit.door.x - half} ${bottom}H${b.x}V${b.y}H${b.x + b.w}V${bottom}H${exit.door.x + half}`,
    fill: "none", stroke: WALL, "stroke-width": 6, "stroke-linejoin": "round",
  }, floor);
  el("rect", { x: exit.x, y: exit.y, width: exit.w, height: exit.h, rx: 12, fill: "#F7F6F2", stroke: "#C9C3B6", "stroke-dasharray": "6 6" }, floor);
  txt(floor, exit.x + 330, exit.y + 22, "Pintu Keluar", { class: "room-label" });
  txt(floor, exit.x + 330, exit.y + 36, "hasil akhir pasien poli jantung", { class: "room-node" });
  txt(floor, W - 30, exit.y + 20, "Simulasi akademik, bukan alat diagnosis", { class: "hw-small", "text-anchor": "end", "font-weight": "700" });

  // Ruangan: lantai, perabot, dinding berpintu, label, petugas.
  const roomLayer = el("g", {}, svg);
  const roomEls = {};
  data.rooms.forEach((room, index) => {
    const g = el("g", { class: "room", transform: `translate(${room.x} ${room.y})` }, roomLayer);
    el("rect", { width: room.w, height: room.h, fill: room.fill }, g);
    let grid = "";
    for (let x = 25; x < room.w; x += 25) grid += `M${x} 0V${room.h}`;
    for (let y = 25; y < room.h; y += 25) grid += `M0 ${y}H${room.w}`;
    el("path", { d: grid, stroke: "rgba(40,50,60,0.06)", "stroke-width": 1 }, g);
    el("rect", { class: "room-floor-tint", width: room.w, height: room.h, fill: room.accent }, g);
    el("rect", { width: room.w, height: 5, fill: room.accent }, g);
    furniture(g, room.furniture, room.accent);
    const dl = room.door.x - room.x - data.door_w / 2;
    const dr = dl + data.door_w;
    el("path", {
      d: `M${dl} ${room.h}H0V0H${room.w}V${room.h}H${dr}`,
      fill: "none", stroke: WALL, "stroke-width": 4, "stroke-linejoin": "round",
    }, g);
    el("path", { d: `M${dl} ${room.h}A${data.door_w} ${data.door_w} 0 0 1 ${dr} ${room.h - data.door_w}`, fill: "none", stroke: "#B6AE9F", "stroke-width": 1, "stroke-dasharray": "2 2" }, g);
    el("rect", { class: "room-glow", x: 2, y: 2, width: room.w - 4, height: room.h - 4, rx: 4, stroke: room.accent }, g);
    el("use", { href: "#hw-heart", transform: "translate(15 15) scale(0.75)" }, g);
    const lines = room.lines || [room.label];
    lines.forEach((line, i) => txt(g, i === 0 ? 24 : 10, 19 + i * 13, line, { class: "room-label" }));
    if (room.subtitle) txt(g, 10, 19 + lines.length * 13, room.subtitle, { class: "room-sub" });
    txt(g, room.w - 8, 16, room.node, { class: "room-node", "text-anchor": "end" });
    if (stubs.has(room.node)) txt(g, room.w - 8, 27, "STUB", { class: "room-node", "text-anchor": "end", "font-weight": "700" });
    const counter = el("g", { transform: `translate(${room.w - 6} ${room.h - 12})`, visibility: "hidden" }, g);
    el("rect", { x: -84, y: -9, width: 84, height: 16, rx: 8, fill: room.accent }, counter);
    const counterText = txt(counter, -42, 3, "", { class: "count-text", "text-anchor": "middle" });
    const staff = staffSprite(roomLayer, room.staff.x, room.staff.y, room.uniform, room.furniture, index, false);
    roomEls[room.node] = { g, staff, counter, counterText, room };
  });
  // Pengguna (orang yang mengetik di chat) berdiri di depan meja informasi lobi.
  if (data.mode === "single" || data.mode === "live") {
    const lobby = roomsById.entry;
    const user = staffSprite(roomLayer, lobby.user.x, lobby.user.y - 2, "#5D7D9A", "user", 7, true);
    user.classList.add("user");
    txt(roomLayer, lobby.user.x, lobby.user.y + 14, "Pengguna", { class: "hw-small", "text-anchor": "middle", "font-weight": "700" });
  }

  const base = { root, svg, roomsById, roomEls, exit, W, H };
  if (data.mode === "live") {
    // Populasi di bawah, tirai sorotan di tengah, pasien chat dan pesannya di atas.
    const popLayer = el("g", { class: "pop-layer" }, svg);
    const spot = spotlight(svg, W, H);
    const focusLayers = {
      trails: el("g", {}, svg), people: el("g", {}, svg), mail: el("g", {}, svg), bubbles: el("g", {}, svg),
    };
    const popData = { ...data, ...data.population, mode: "population" };
    const empty = { patient: null, events: [], path: [], final_walk: null, loops: [], total: 0, start_at: 0 };
    const focusData = { ...data, ...empty, ...(data.focus || {}), mode: "single" };
    const pop = populationMode({ ...base, data: popData, layers: { people: popLayer } }, { live: true });
    const focus = singleMode({ ...base, data: focusData, layers: focusLayers }, { overlay: true });
    return { live: true, pop, focus, spot };
  }
  const layers = {
    trails: el("g", {}, svg),
    people: el("g", { class: "people-layer" }, svg),
    mail: el("g", {}, svg),
    bubbles: el("g", {}, svg),
  };
  const ctx = { ...base, data, layers };
  return data.mode === "population" ? populationMode(ctx) : singleMode(ctx);
}

// Tirai tipis di atas keramaian dengan lubang lembut di sekitar pasien chat.
function spotlight(svg, W, H) {
  const defs = svg.querySelector("defs");
  const grad = el("radialGradient", { id: "hw-spot-grad" }, defs);
  el("stop", { offset: "0%", "stop-color": "#000" }, grad);
  el("stop", { offset: "62%", "stop-color": "#000" }, grad);
  el("stop", { offset: "100%", "stop-color": "#FFF" }, grad);
  const mask = el("mask", { id: "hw-spot-mask", maskUnits: "userSpaceOnUse", x: 0, y: 0, width: W, height: H }, defs);
  el("rect", { x: 0, y: 0, width: W, height: H, fill: "#FFF" }, mask);
  const hole = el("circle", { r: 92, fill: "url(#hw-spot-grad)" }, mask);
  const veil = el("rect", { class: "hw-veil", x: 0, y: 0, width: W, height: H, mask: "url(#hw-spot-mask)" }, svg);
  let shown = null;
  return {
    show(x, y) {
      hole.setAttribute("cx", x.toFixed(1));
      hole.setAttribute("cy", (y - 14).toFixed(1));
      if (shown !== true) { veil.classList.add("on"); shown = true; }
    },
    hide() {
      if (shown !== false) { veil.classList.remove("on"); shown = false; }
    },
  };
}

function patientUse(parent, color) {
  const g = el("g", { class: "patient" }, parent);
  const use = el("use", { href: "#hw-patient-stand" }, g);
  use.style.color = color;
  return { g, use, frame: "stand", color };
}

function placePerson(p, x, y, dx, frame, color) {
  const flip = dx < -0.01 ? -1 : 1;
  p.g.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${flip} 1)`);
  if (p.frame !== frame) {
    p.use.setAttribute("href", "#hw-patient-" + frame);
    p.frame = frame;
  }
  if (p.color !== color) {
    p.use.style.color = color;
    p.color = color;
  }
}

function walkFrame(distance) {
  return Math.floor(distance / 7) % 2 ? "walk-a" : "walk-b";
}

function loopBadge(parent, round) {
  const g = el("g", { class: "loop-badge" }, parent);
  el("rect", { x: -36, y: -9, width: 72, height: 18, rx: 9, fill: "#FCEBD9", stroke: "#D9822B", "stroke-width": 1.2 }, g);
  const icon = el("use", { href: "#hw-loop-icon", transform: "translate(-25 0)" }, g);
  icon.style.color = "#A2561A";
  txt(g, 7, 3.6, `putaran ${round}`, { class: "hw-tag", "text-anchor": "middle", fill: "#A2561A" });
  return g;
}

function bubble(parent, x, y, title, lines, color, W) {
  // Gelembung di atas kepala (x, y = puncak kepala). Tetap di dalam denah.
  const g = el("g", { class: "bubble" }, parent);
  const width = Math.max(title.length * 5.6, ...lines.map((l) => l.length * 5.8)) + 18;
  const height = 18 + lines.length * 13;
  let top = y - 10 - height;
  let pointer = true;
  if (top < 4) { top = 4; pointer = false; }
  const left = clamp(x - width / 2, 4, W - width - 4);
  el("rect", { x: left, y: top, width, height, rx: 8, fill: "#FFFFFF", stroke: color, "stroke-width": 1.6 }, g);
  if (pointer) {
    el("path", { d: `M${x - 6} ${top + height - 0.8}L${x} ${top + height + 8}L${x + 6} ${top + height - 0.8}Z`, fill: "#FFFFFF", stroke: color, "stroke-width": 1.6, "stroke-linejoin": "round" }, g);
    el("rect", { x: x - 5, y: top + height - 2.4, width: 10, height: 3, fill: "#FFFFFF" }, g);
  }
  txt(g, left + 9, top + 13, title, { class: "bubble-title", fill: color });
  lines.forEach((line, i) => txt(g, left + 9, top + 27 + i * 13, line, { class: "bubble-text" }));
  return g;
}

function avatar(uniform, index) {
  const s = document.createElementNS(SVG_NS, "svg");
  s.setAttribute("viewBox", "-14 -16 28 28");
  s.setAttribute("aria-hidden", "true");
  el("rect", { x: -14, y: -16, width: 28, height: 28, fill: "#E7E4DC" }, s);
  el("path", { d: "M-10 12L-10 4Q-10 -2 -3 -2L3 -2Q10 -2 10 4L10 12Z", fill: uniform, stroke: "rgba(0,0,0,0.2)", "stroke-width": 0.8 }, s);
  el("circle", { cx: 0, cy: -8, r: 6, fill: SKIN[index % SKIN.length] }, s);
  el("path", { d: "M-6.2 -8.4A6.2 6.2 0 0 1 6.2 -8.4Q3.4 -12.6 -0.4 -11.8Q-4 -12.2 -6.2 -8.4Z", fill: HAIR[(index * 3) % HAIR.length] }, s);
  return s;
}

function loopIconSvg() {
  const s = document.createElementNS(SVG_NS, "svg");
  s.setAttribute("viewBox", "-6 -6 12 12");
  s.setAttribute("aria-hidden", "true");
  el("path", { d: "M3.6 -2.6A4.2 4.2 0 1 0 4.1 1.6", fill: "none", stroke: "currentColor", "stroke-width": 1.7, "stroke-linecap": "round" }, s);
  el("path", { d: "M5.6 -5.2L4.6 -1.2L1.2 -3.4Z", fill: "currentColor" }, s);
  return s;
}

// ---------- mode satu pasien: percakapan yang bergerak ----------

function singleMode(ctx, opts = {}) {
  const { root, data, roomsById, roomEls, layers, exit, W } = ctx;
  const overlay = Boolean(opts.overlay);
  const events = data.events;
  const placeName = (room) => (room === "exit" ? "Pintu Keluar" : roomsById[room].label);
  const CHAT = {
    pengguna: "Pengguna",
    chat_intake: "Meja Informasi",
    general_answer: "Meja Informasi",
    out_of_scope: "Meja Informasi",
    chat_response: "Meja Informasi",
  };
  const who = (node, room) => CHAT[node] || placeName(room);
  const pointOf = (node, room) => (node === "pengguna" ? roomsById[room].user : staffAt(room));
  const staffAt = (room) => (room === "exit" ? exit.staff : roomsById[room].staff);
  const kindColor = data.colors.kind;
  const catColor = (c) => data.colors.category[String(c)] || GREY;
  const indexOfRoom = Object.fromEntries(data.rooms.map((r, i) => [r.node, i]));

  // Jalur loop (siku, lewat koridor): tersembunyi sampai mulai dilalui.
  const loops = data.loops.map((loop) => {
    const g = el("g", { class: "loop-path", visibility: "hidden" }, layers.trails);
    const pts = pointsAttr(loop.points);
    el("polyline", { points: pts, fill: "none", stroke: "#FFFFFF", "stroke-width": 7, "stroke-linejoin": "round", opacity: 0.8 }, g);
    el("polyline", { points: pts, fill: "none", stroke: "#D9822B", "stroke-width": 3.2, "stroke-dasharray": "9 6", "stroke-linejoin": "round" }, g);
    const info = polyInfo(loop.points);
    // Penjaga: rute tanpa segmen (satu titik) tetap mendapat badge di titik itu.
    const [px, py] = loop.points[0];
    let best = info.segs[0] || { x1: px, y1: py, x2: px, y2: py, len: 0 };
    for (const s of info.segs) if (s.len > best.len) best = s;
    const badge = loopBadge(g, loop.round);
    // di seperempat segmen terpanjang dan sedikit di bawah garis, agar tidak menutupi pasien
    const bx = best.x1 + (best.x2 - best.x1) * 0.25;
    const by = best.y1 + (best.y2 - best.y1) * 0.25 + (best.y1 === best.y2 ? 15 : 0);
    badge.setAttribute("transform", `translate(${bx} ${by})`);
    return { g, loop };
  });

  // Jejak langkah pasien yang sudah dilalui (tipis, putus-putus).
  const trail = el("polyline", { fill: "none", stroke: "#0F6E6A", "stroke-width": 2.2, opacity: 0.45, "stroke-linejoin": "round", "stroke-dasharray": "1 5", "stroke-linecap": "round" }, layers.trails);

  // Pasien
  const walks = events.map((e) => ({ ...e.walk, info: polyInfo(e.walk.points) }));
  const finalWalk = data.final_walk ? { ...data.final_walk, info: polyInfo(data.final_walk.points) } : null;
  const allWalks = finalWalk ? [...walks, finalWalk] : walks;
  const hasPatient = Boolean(data.patient) && allWalks.length > 0;
  const ring = el("ellipse", { rx: 13, ry: 4.5, fill: "none", "stroke-width": 3, visibility: "hidden" }, layers.people);
  // Pasien chat di rumah sakit hidup: lingkaran sorot biru berdenyut di kakinya.
  const halo = overlay ? el("ellipse", { class: "focus-halo", rx: 17, ry: 6, visibility: "hidden" }, layers.people) : null;
  const patient = patientUse(layers.people, GREY);
  if (overlay) patient.g.classList.add("focus-patient");
  const idTag = el("g", { class: overlay ? "patient-id focus" : "patient-id" }, layers.people);
  const idText = data.patient ? String(data.patient.id) : "";
  const idWidth = Math.max(36, idText.length * 6.2 + 12);
  el("rect", { x: -idWidth / 2, y: 3, width: idWidth, height: 13, rx: 6.5, fill: "#FFFFFF", stroke: "#2F6DB5", "stroke-width": 1 }, idTag);
  txt(idTag, 0, 12.8, idText, { class: "hw-tag", "text-anchor": "middle", fill: "#2F6DB5" });
  const finalLabel = txt(layers.people, 0, 0, "", { class: "room-label", visibility: "hidden" });
  const walkBadge = el("g", { visibility: "hidden" }, layers.people);
  let walkBadgeRound = null;

  // Amplop pesan + jejaknya
  const mailTrail = el("polyline", { fill: "none", "stroke-width": 2.6, "stroke-dasharray": "6 4", "stroke-linejoin": "round", visibility: "hidden" }, layers.mail);
  const arrow = el("path", { d: "M2 0L-10 -6L-10 6Z", visibility: "hidden" }, layers.mail);
  const envelope = el("use", { href: "#hw-envelope", class: "envelope", visibility: "hidden" }, layers.mail);
  const mailInfos = events.map((e) => polyInfo(e.message.route));

  // Panel percakapan: semua butir dibuat sekali, ditampilkan satu per satu.
  // Pesan antaragen tampil di kolom chat (components/agent_log). Daftar di sini tidak
  // dipasang ke halaman; hanya dipakai untuk menghitung langkah yang sudah tampil.
  const log = document.createElement("ol");
  const typing = document.createElement("div");
  log.replaceChildren();
  const api = {};
  if (!events.length) {
    const li = html("li", "hw-empty", log, overlay
      ? "Rumah sakit sedang melayani pasien data uji. Kirim data pasien atau pertanyaan di kolom chat: pasien Anda masuk ke keramaian ini dan disorot."
      : "Belum ada pesan. Kirim data pasien atau pertanyaan di kolom chat; perjalanan pesannya diputar di peta ini.");
    li.setAttribute("role", "note");
  }
  const items = events.map((e, index) => {
    const m = e.message;
    const li = html("li", "hw-msg", log);
    li.hidden = true;
    li.tabIndex = 0;
    li.dataset.step = String(e.step);
    const av = html("div", "hw-av", li);
    const sender = roomsById[m.sender_room];
    av.appendChild(avatar(sender ? sender.uniform : "#5D7D9A", indexOfRoom[m.sender_room] || index));
    const main = html("div", "", li);
    const head = html("div", "hw-msg-head", main);
    html("b", "", head, who(m.sender, m.sender_room));
    html("span", "to", head, " → " + who(m.receiver, m.receiver_room));
    const meta = html("div", "hw-msg-meta", main);
    const chip = html("span", "hw-chip", meta, data.colors.kind_label[m.kind] || m.kind);
    chip.style.setProperty("--k", kindColor[m.kind]);
    if (m.round > 0) {
      const loop = html("span", "hw-loop", meta);
      loop.appendChild(loopIconSvg());
      loop.appendChild(document.createTextNode(`putaran ${m.round}`));
    }
    html("span", "hw-node", meta, `${m.sender} → ${m.receiver}`);
    html("div", "hw-msg-text", main, m.text);
    const jump = () => api.seek(e.t.bubble + 0.01);
    li.addEventListener("click", jump);
    li.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); jump(); }
    });
    return li;
  });
  let shownCount = -1;
  let activeIndex = -2;
  let bubbleKey = "";
  let lastStatus = "";

  function render(t) {
    let k = -1;
    for (let i = 0; i < events.length; i++) if (events[i].t.start <= t) k = i;
    const e = k >= 0 ? events[k] : null;
    // Konsultasi: pesan terakhir tetap tampil (mis. "Mohon lengkapi ...") sampai pengguna membalas.
    const holdLast = data.layout === "compact" && k === events.length - 1;
    const inStep = Boolean(e) && (t < e.t.end || holdLast);

    // (a) ruangan pengirim menyala, petugas bekerja; (d) ruangan penerima menyala.
    // Sebagai sorotan, hanya menambah nyala di atas keadaan populasi (yang digambar lebih dulu).
    if (!overlay || inStep) {
      for (const [node, r] of Object.entries(roomEls)) {
        const active = inStep && t >= e.t.arrive && e.room === node;
        const receiving = inStep && t >= e.t.receive && e.message.receiver_room === node && node !== e.room;
        const working = inStep && e.room === node && t >= e.t.arrive && t < e.t.receive;
        if (overlay) {
          if (active) r.g.classList.add("active");
          if (receiving) r.g.classList.add("receiving");
          if (working) r.staff.classList.add("working");
          continue;
        }
        r.g.classList.toggle("active", active);
        r.g.classList.toggle("receiving", receiving);
        r.staff.classList.toggle("working", working);
      }
    }

    // pasien berjalan lewat koridor (atau berdiri di ruangan terakhir)
    const visible = hasPatient && t >= data.patient.appear;
    for (const node of [patient.g, idTag]) node.setAttribute("visibility", visible ? "visible" : "hidden");
    let walk = null;
    for (const w of allWalks) if (t >= w.t0 && t < w.t1) walk = w;
    let x;
    let y;
    let dx = 0;
    let frame = "stand";
    let dist = 0;
    if (walk && walk.info.total > 1) {
      const u = clamp((t - walk.t0) / (walk.t1 - walk.t0), 0, 1);
      dist = u * walk.info.total;
      const q = pointAt(walk.info, dist);
      x = q.x;
      y = q.y - Math.abs(Math.sin((dist / 7) * Math.PI)) * 1.4;
      dx = q.dx;
      frame = walkFrame(dist);
    } else if (allWalks.length) {
      let at = allWalks[0].points[0];
      for (const w of allWalks) if (t >= w.t1) at = w.points[w.points.length - 1];
      [x, y] = at;
    } else {
      [x, y] = [roomsById.entry.spot.x, roomsById.entry.spot.y];
    }
    let category = null;
    for (const ev of events) if (t >= ev.t.send && ev.category) category = ev.category;
    placePerson(patient, x, y, dx, frame, category ? catColor(category) : GREY);
    idTag.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)})`);
    if (halo) {
      halo.setAttribute("cx", x.toFixed(1));
      halo.setAttribute("cy", y.toFixed(1));
      halo.setAttribute("visibility", visible ? "visible" : "hidden");
    }
    api.pos = { x, y, visible };

    const done = [];
    for (const w of allWalks) {
      if (t >= w.t1) done.push(...w.points);
      else if (t >= w.t0) { done.push(...partialList(w.info, dist)); break; }
      else break;
    }
    trail.setAttribute("points", pointsAttr(done));

    // badge "putaran N" saat pasien berjalan kembali (loop)
    const back = !visible ? null : walk && walk.back ? walk : inStep && e.back_edge && t < e.t.receive ? e.walk : null;
    if (back) {
      if (walkBadgeRound !== back.round) {
        walkBadge.replaceChildren();
        loopBadge(walkBadge, back.round);
        walkBadgeRound = back.round;
      }
      walkBadge.setAttribute("transform", `translate(${x.toFixed(1)} ${(y - 44).toFixed(1)})`);
      walkBadge.setAttribute("visibility", "visible");
    } else walkBadge.setAttribute("visibility", "hidden");

    for (const l of loops) l.g.setAttribute("visibility", t >= l.loop.t_show ? "visible" : "hidden");

    // hasil akhir di pintu keluar
    const finished = Boolean(finalWalk) && visible && t >= finalWalk.t1;
    ring.setAttribute("visibility", finished ? "visible" : "hidden");
    finalLabel.setAttribute("visibility", finished ? "visible" : "hidden");
    if (finished) {
      ring.setAttribute("cx", x);
      ring.setAttribute("cy", y);
      ring.setAttribute("stroke", catColor(data.patient.category));
      finalLabel.setAttribute("x", x + 24);
      finalLabel.setAttribute("y", y - 12);
      const prob = data.patient.probability === null ? "" : ` · ${pct(data.patient.probability)}`;
      finalLabel.textContent = `${data.patient.category}${prob}`;
    }

    // (b) gelembung di atas petugas pengirim; balasan di atas petugas penerima
    const showBubble = inStep && t >= e.t.bubble;
    const showReply = inStep && t >= e.t.receive;
    const key = `${k}|${showBubble}|${showReply}`;
    if (key !== bubbleKey) {
      bubbleKey = key;
      layers.bubbles.replaceChildren();
      if (showBubble) {
        const m = e.message;
        const s = pointOf(m.sender, m.sender_room);
        bubble(layers.bubbles, s.x, s.y - 40, `${who(m.sender, m.sender_room)} → ${who(m.receiver, m.receiver_room)}`, wrap(m.text, 38, 3), kindColor[m.kind], W);
      }
      const m0 = e && e.message;
      const separate = m0 && m0.receiver !== m0.sender && (m0.receiver_room !== m0.sender_room || m0.receiver === "pengguna");
      if (showReply && separate) {
        const m = e.message;
        const r = pointOf(m.receiver, m.receiver_room);
        bubble(layers.bubbles, r.x, r.y - 40, who(m.receiver, m.receiver_room), [m.receiver === "pengguna" ? "Balasan tampil di chat." : REPLY[m.kind] || "Diterima."], kindColor[m.kind], W);
      }
    }

    // (c) amplop menyusuri koridor ke penerima, dengan panah di ujung
    const info = k >= 0 ? mailInfos[k] : null;
    if (inStep && t >= e.t.send && info.total > 1) {
      const u = clamp((t - e.t.send) / (e.t.receive - e.t.send), 0, 1);
      const q = pointAt(info, u * info.total);
      const color = kindColor[e.message.kind];
      mailTrail.setAttribute("points", pointsAttr(partialList(info, u * info.total)));
      mailTrail.setAttribute("stroke", color);
      mailTrail.setAttribute("visibility", "visible");
      envelope.style.color = color;
      envelope.setAttribute("transform", `translate(${q.x.toFixed(1)} ${(q.y - 7).toFixed(1)})`);
      envelope.setAttribute("visibility", u < 1 ? "visible" : "hidden");
      if (u >= 1) {
        const last = info.segs[info.segs.length - 1];
        const angle = (Math.atan2(last.y2 - last.y1, last.x2 - last.x1) * 180) / Math.PI;
        arrow.setAttribute("transform", `translate(${last.x2} ${last.y2}) rotate(${angle})`);
        arrow.setAttribute("fill", color);
        arrow.setAttribute("visibility", "visible");
      } else arrow.setAttribute("visibility", "hidden");
    } else {
      mailTrail.setAttribute("visibility", "hidden");
      envelope.setAttribute("visibility", "hidden");
      arrow.setAttribute("visibility", "hidden");
    }

    // (e) panel: pesan masuk satu per satu ketika amplop tiba
    let shown = 0;
    for (const ev of events) if (t >= ev.t.receive) shown++;
    if (shown !== shownCount) {
      items.forEach((li, i) => { li.hidden = i >= shown; });
      shownCount = shown;
    }
    const active = inStep && k < shown ? k : shown - 1;
    if (active !== activeIndex) {
      items.forEach((li, i) => li.classList.toggle("now", i === active));
      activeIndex = active;
      if (active >= 0) {
        const li = items[active];
        const bottomEdge = li.offsetTop + li.offsetHeight;
        if (bottomEdge > log.scrollTop + log.clientHeight) log.scrollTop = bottomEdge - log.clientHeight + 4;
        else if (li.offsetTop < log.scrollTop) log.scrollTop = li.offsetTop - 4;
      }
    }
    const sending = inStep && t >= e.t.bubble && t < e.t.receive;
    typing.hidden = !sending;
    if (sending) {
      const m = e.message;
      const label = `${who(m.sender, m.sender_room)} mengirim pesan ke ${who(m.receiver, m.receiver_room)}`;
      if (typing.dataset.label !== label) {
        typing.dataset.label = label;
        typing.replaceChildren(document.createTextNode(label + " "));
        const dots = html("span", "hw-dots", typing);
        for (let i = 0; i < 3; i++) html("span", "", dots);
      }
    }

    let status;
    if (finished) {
      const prob = data.patient.probability === null ? "" : ` ${pct(data.patient.probability)}`;
      status = `Selesai: ${data.patient.id} ${data.patient.category}${prob}`;
    } else if (!events.length) status = "Peta siap: menunggu pesan dari chat";
    else if (e && t >= data.total - 0.01) status = `${events.length} pesan · menunggu pesan berikutnya`;
    else if (e) status = `Pesan ${k + 1}/${events.length} · ${who(e.node, e.room)} (${e.node})`;
    else status = hasPatient ? `Pasien ${data.patient.id} masuk lobi · ${events.length} pesan` : `${events.length} pesan`;
    api.statusText = status;
    if (!overlay && status !== lastStatus) {
      root.querySelector(".hw-status").textContent = status;
      lastStatus = status;
    }
  }

  const marks = events.map((e) => e.t.receive);
  Object.assign(api, {
    total: data.total,
    render,
    nextMark(t) {
      for (const m of marks) if (m + 0.05 > t + 0.02) return m + 0.05;
      return data.total;
    },
    prevMark(t) {
      let target = 0;
      for (const m of marks) if (m + 0.05 < t - 0.02) target = m + 0.05;
      return target;
    },
    marks: events.map((e) => ({ step: e.step, node: e.node, back: e.back_edge, ...e.t, walk_t0: e.walk.t0, walk_t1: e.walk.t1 })),
  });
  return api;
}

// ---------- mode populasi: antrean rapi di lobi dan ruangan ----------

function populationMode(ctx, opts = {}) {
  const { root, data, roomsById, roomEls, layers, exit } = ctx;
  const live = Boolean(opts.live);
  const routes = Object.fromEntries(Object.entries(data.routes).map(([k, pts]) => [k, polyInfo(pts)]));
  const catColor = (c) => data.colors.category[String(c)] || GREY;
  const lobby = roomsById.entry;
  const people = data.patients.map((p) => {
    const ring = el("ellipse", { rx: 8.5, ry: 3.2, fill: "none", "stroke-width": p.truth ? 2.4 : 1, stroke: p.truth ? "#B3261E" : "#9AA3A9", visibility: "hidden" }, layers.people);
    return { p, person: patientUse(layers.people, GREY), ring, lobby: false, color: GREY };
  });
  const lobbyMore = txt(layers.people, lobby.x + 132, lobby.y + 112, "", { class: "hw-small", "font-weight": "700" });
  const queueMore = {};
  for (const room of data.rooms) {
    queueMore[room.node] = txt(layers.people, room.x + 16 + 6 * 21 - 12, room.y + room.h - 42, "", { class: "hw-small", "font-weight": "700" });
  }

  const summary = root.querySelector(".hw-summary");
  const strip = root.querySelector(".hw-live");
  if (!live) summary.hidden = false;
  const api = {};
  let lastSummary = "";
  let lastStatus = "";

  const lobbySlot = (i) => [lobby.x + 20 + (i % 6) * 19, lobby.y + 101 + Math.floor(i / 6) * 38];
  const queueSlot = (room, i) => [room.x + 16 + i * 21, room.y + room.h - 6];
  const exitSlot = (rank) => [exit.x + 290 + (rank % 30) * 20, exit.y + 36 + Math.floor(rank / 30) * 32];

  // Strip live di bawah denah: terisi bertahap ketika pasien tiba di pintu keluar.
  const stripCells = {};
  if (live) {
    strip.replaceChildren();
    const cell = (key, label, cls) => {
      const box = html("div", "hw-cell" + (cls ? " " + cls : ""), strip);
      html("span", "hw-cell-label", box, label);
      stripCells[key] = html("b", "hw-cell-value", box, "-");
      return box;
    };
    cell("done", "Selesai");
    cell("loop", "Masuk loop");
    cell("cat", "Kategori", "wide");
    stripCells.cat.replaceChildren();
    for (const c of ["LOW", "UNCERTAIN", "HIGH", "REVIEW"]) {
      const chip = html("span", "hw-cat", stripCells.cat);
      chip.title = c;
      html("i", "", chip).style.background = catColor(c);
      stripCells["cat_" + c] = html("span", "", chip, "0");
    }
    const conf = cell("conf", "Keyakinan");
    conf.title = "TINGGI / SEDANG / RENDAH";
    const acc = cell("acc", "Akurasi");
    acc.title = "Akurasi berjalan terhadap DEATH_EVENT asli (ambang 0.5)";
  }
  let opts2 = {};
  let lastStrip = "";
  function renderStrip(finished, info) {
    const n = finished.length;
    const cats = { LOW: 0, UNCERTAIN: 0, HIGH: 0, REVIEW: 0 };
    const conf = { TINGGI: 0, SEDANG: 0, RENDAH: 0 };
    let looped = 0;
    let scored = 0;
    let correct = 0;
    for (const p of finished) {
      cats[String(p.category)] = (cats[String(p.category)] || 0) + 1;
      if (p.confidence) conf[p.confidence] = (conf[p.confidence] || 0) + 1;
      if (p.looped) looped++;
      if (p.correct !== null && p.correct !== undefined) {
        scored++;
        if (p.correct) correct++;
      }
    }
    const sig = `${n}|${info.cycle || 1}`;
    if (sig === lastStrip) return;
    lastStrip = sig;
    stripCells.done.textContent = `${n}/${people.length}`;
    stripCells.loop.textContent = String(looped);
    for (const c of Object.keys(cats)) if (stripCells["cat_" + c]) stripCells["cat_" + c].textContent = String(cats[c]);
    stripCells.conf.textContent = `${conf.TINGGI}/${conf.SEDANG}/${conf.RENDAH}`;
    stripCells.acc.textContent = scored ? (correct / scored).toFixed(4) : "-";
    strip.classList.toggle("done", n === people.length);
    // Angka mentah untuk uji browser.
    strip.dataset.finished = String(n);
    strip.dataset.looped = String(looped);
    strip.dataset.correct = String(correct);
    strip.dataset.scored = String(scored);
  }

  function render(t, info) {
    opts2 = info || {};
    const waiting = {};
    const inRoom = {};
    const served = {};
    const finished = [];
    let lobbyCount = 0;
    let walking = 0;
    for (const item of people) {
      const { p, person, ring } = item;
      item.color = t >= p.colored_at ? catColor(p.category) : GREY;
      item.lobby = false;
      ring.setAttribute("visibility", "hidden");
      person.g.setAttribute("visibility", "visible");
      const legs = p.legs;
      if (!legs.length || t < legs[0].depart) {
        item.lobby = true;
        lobbyCount++;
        continue;
      }
      let placed = false;
      for (const leg of legs) {
        if (t >= leg.end) {
          served[leg.node] = (served[leg.node] || 0) + 1;
          continue;
        }
        if (t < leg.arrive) {
          const info = routes[leg.route];
          const d = ((t - leg.depart) / Math.max(0.001, leg.arrive - leg.depart)) * info.total;
          const q = pointAt(info, d);
          placePerson(person, q.x, q.y - Math.abs(Math.sin((d / 7) * Math.PI)) * 1.4, q.dx, walkFrame(d), item.color);
          walking++;
        } else if (t < leg.start) {
          (waiting[leg.node] = waiting[leg.node] || []).push({ item, at: leg.arrive });
          inRoom[leg.node] = (inRoom[leg.node] || 0) + 1;
        } else {
          const r = roomsById[leg.node];
          placePerson(person, r.spot.x, r.spot.y, 0, "stand", item.color);
          inRoom[leg.node] = (inRoom[leg.node] || 0) + 1;
        }
        placed = true;
        break;
      }
      if (placed) continue;
      if (t < p.done) {
        const info = routes[p.exit_route];
        const d = ((t - p.exit_depart) / Math.max(0.001, p.done - p.exit_depart)) * info.total;
        const q = pointAt(info, d);
        placePerson(person, q.x, q.y, q.dx, walkFrame(d), item.color);
        walking++;
      } else {
        const [x, y] = exitSlot(p.exit_rank);
        placePerson(person, x, y, 0, "stand", item.color);
        ring.setAttribute("cx", x);
        ring.setAttribute("cy", y);
        ring.setAttribute("visibility", "visible");
        finished.push(p);
      }
    }
    // Lobi: kursi tunggu berurutan; sisanya ditulis sebagai angka (tidak bertumpuk).
    let seat = 0;
    for (const item of people) {
      if (!item.lobby) continue;
      if (seat < 12) {
        const [x, y] = lobbySlot(seat);
        placePerson(item.person, x, y, 0, "stand", item.color);
      } else item.person.g.setAttribute("visibility", "hidden");
      seat++;
    }
    lobbyMore.textContent = seat > 12 ? `+${seat - 12} menunggu` : "";
    // Antrean di ruangan: urut waktu tiba, maksimal 6 terlihat.
    for (const room of data.rooms) {
      const list = (waiting[room.node] || []).sort((a, b) => a.at - b.at);
      list.forEach((w, i) => {
        if (i < 6) {
          const [x, y] = queueSlot(room, i);
          placePerson(w.item.person, x, y, 0, "stand", w.item.color);
        } else w.item.person.g.setAttribute("visibility", "hidden");
      });
      queueMore[room.node].textContent = list.length > 6 ? `+${list.length - 6}` : "";
      const r = roomEls[room.node];
      const here = room.node === "entry" ? lobbyCount : inRoom[room.node] || 0;
      const total = served[room.node] || 0;
      const label = room.node === "entry" ? `${here} antre` : `${here} · ${total} selesai`;
      if (r.counterText.textContent !== label) r.counterText.textContent = label;
      r.counter.setAttribute("visibility", here || total ? "visible" : "hidden");
      const busy = (inRoom[room.node] || 0) > list.length;
      r.g.classList.toggle("active", busy);
      r.staff.classList.toggle("working", busy);
    }
    api.finished = finished.length;
    if (live) {
      renderStrip(finished, opts2);
      api.statusText = (finished.length === people.length
        ? `Populasi ${people.length} pasien selesai`
        : `Populasi ${people.length} · ${finished.length} sampai pintu keluar · ${walking} berjalan`)
        + ` · putaran ke-${opts2.cycle || 1}`;
      return;
    }
    // Ringkasan di panel
    const tally = {};
    for (const p of finished) {
      const c = String(p.category);
      tally[c] = tally[c] || { n: 0, death: 0 };
      tally[c].n++;
      tally[c].death += p.truth;
    }
    const sig = `${finished.length}|${lobbyCount}|${walking}`;
    if (sig !== lastSummary) {
      lastSummary = sig;
      summary.replaceChildren();
      const t1 = html("table", "", summary);
      const row = (table, label, value) => {
        const tr = html("tr", "", table);
        html("td", "", tr, label);
        html("td", "", tr, String(value));
      };
      row(t1, "Menunggu di lobi", lobbyCount);
      row(t1, "Berjalan di koridor", walking);
      row(t1, "Sampai di pintu keluar", `${finished.length}/${people.length}`);
      html("h5", "", summary, "Hasil di pintu keluar");
      const t2 = html("table", "", summary);
      for (const c of ["LOW", "UNCERTAIN", "HIGH", "REVIEW"]) {
        if (!tally[c]) continue;
        const tr = html("tr", "", t2);
        const td = html("td", "", tr);
        html("span", "sw", td).style.background = catColor(c);
        td.appendChild(document.createTextNode(`${c}: ${tally[c].n}`));
        html("td", "", tr, `DEATH_EVENT=1: ${tally[c].death}`);
      }
      html("h5", "", summary, "Arti warna");
      const legend = html("table", "", summary);
      for (const [c, label] of [["None", "abu-abu: belum ditriage"], ["LOW", "hijau: LOW"], ["UNCERTAIN", "kuning: UNCERTAIN"], ["HIGH", "merah: HIGH"], ["REVIEW", "abu gelap: REVIEW"]]) {
        const td = html("td", "", html("tr", "", legend));
        html("span", "sw", td).style.background = data.colors.category[c] || GREY;
        td.appendChild(document.createTextNode("Baju " + label));
      }
      const td = html("td", "", html("tr", "", legend));
      html("span", "ring", td);
      td.appendChild(document.createTextNode("Cincin merah: DEATH_EVENT asli = 1"));
      html("h5", "", summary, "Angka di ruangan");
      html("div", "", summary, "pasien di ruangan · pasien yang sudah selesai dilayani");
    }
    const status = finished.length === people.length
      ? `Populasi ${people.length} pasien selesai`
      : `Populasi ${people.length} · ${finished.length} sampai pintu keluar`;
    if (status !== lastStatus) {
      root.querySelector(".hw-status").textContent = status;
      lastStatus = status;
    }
  }

  const jump = data.service * 4;
  return Object.assign(api, {
    total: data.total,
    render,
    nextMark: (t) => Math.min(data.total, t + jump),
    prevMark: (t) => Math.max(0, t - jump),
    marks: [],
  });
}

// ---------- kendali dan siklus hidup ----------

function scrollChatSoon(data) {
  if (!data.scroll_chat) return;
  // Kolom chat Konsultasi: gulir ke balasan terbaru saat peta memutar giliran baru.
  const scrollChat = () => {
    const box = document.querySelector(data.scroll_chat);
    if (box) box.scrollTop = box.scrollHeight;
  };
  requestAnimationFrame(scrollChat);
  setTimeout(scrollChat, 400);
}

function loadLive(key) {
  try {
    return JSON.parse(window.sessionStorage.getItem(LIVE_STORE + key) || "null");
  } catch (err) {
    return null;
  }
}

function saveLive(key, value) {
  try {
    window.sessionStorage.setItem(LIVE_STORE + key, JSON.stringify(value));
  } catch (err) {
    /* penyimpanan sesi tidak tersedia: populasi tetap berjalan, hanya tidak diingat */
  }
}

// Rumah sakit hidup: satu jam populasi (berulang) + satu jam pasien chat, satu rAF.
function mountLive(root, data, setTriggerValue) {
  const world = buildWorld(root, data);
  const pop = data.population;
  // Epoch berganti saat "Simulasi otomatis" dimulai atau "Kembali ke awal": jam baru dari nol.
  const storeKey = `${pop.key}:${data.live_epoch || 0}`;
  const slow = typeof data.pop_slow === "number" ? data.pop_slow : POP_SLOW;
  const auto = { wait: data.auto_wait || null, fired: null };
  const focus = data.focus || { events: [], total: 0, start_at: 0 };
  const hasFocus = (focus.events || []).length > 0;
  const focusKey = focus.turn_key || "";
  const focusEnd = (focus.total || 0) + FOCUS_HOLD;
  const cycleLen = pop.total + pop.hold;
  const st = { popT: 0, cycle: 1, playing: true, speed: 1, focusT: focus.start_at || 0, raf: 0, last: 0, savedAt: 0 };
  const saved = loadLive(storeKey);
  if (saved) {
    st.playing = saved.playing !== false;
    st.speed = Number(saved.speed) || 1;
    const away = st.playing ? Math.max(0, (Date.now() - saved.wall) / 1000) * st.speed : 0;
    st.popT = Number(saved.popT) + away;
    st.cycle = Number(saved.cycle) || 1;
    // Pasien chat yang sama (rerun tanpa balasan baru) melanjutkan; balasan baru diputar dari awal gilirannya.
    if (saved.focusKey === focusKey) st.focusT = Math.min(focusEnd, Number(saved.focusT) + away);
  }
  const wrapCycle = () => {
    while (st.popT >= cycleLen) { st.popT -= cycleLen; st.cycle++; }
    if (st.popT < 0) st.popT = 0;
  };
  wrapCycle();
  // Jeda dari tombol demo otomatis (Python) dibedakan dari tombol Jeda di denah.
  let demoPaused = false;
  if (data.paused) { st.playing = false; demoPaused = true; }
  const save = () => saveLive(storeKey, {
    popT: st.popT, cycle: st.cycle, playing: st.playing, speed: st.speed,
    focusKey, focusT: st.focusT, wall: Date.now(),
  });

  const play = root.querySelector('[data-act="play"]');
  const scrub = root.querySelector(".hw-scrub");
  const speed = root.querySelector(".hw-speed");
  const statusEl = root.querySelector(".hw-status");
  speed.value = String(st.speed);
  let lastStatus = "";
  const focusing = () => hasFocus && st.focusT < focusEnd;

  function draw() {
    const tPop = Math.min(st.popT, pop.total);
    const holdLeft = st.popT > pop.total ? cycleLen - st.popT : null;
    world.pop.render(tPop, { cycle: st.cycle, holdLeft });
    world.focus.render(Math.min(st.focusT, focus.total || 0));
    const on = focusing();
    root.classList.toggle("focusing", on);
    const pos = world.focus.pos;
    if (on && pos && pos.visible) world.spot.show(pos.x, pos.y);
    else world.spot.hide();
    let status = on ? world.focus.statusText : world.pop.statusText;
    if (!on && holdLeft !== null) status = `Populasi selesai (putaran ke-${st.cycle}) · mulai ulang dalam ${Math.ceil(holdLeft)} dtk`;
    if (!st.playing) status = "Dijeda · " + status;
    if (status !== lastStatus) { statusEl.textContent = status; lastStatus = status; }
    scrub.value = String(Math.round((tPop / pop.total) * 1000));
    play.textContent = st.playing ? "Jeda" : "Lanjut";
  }
  function frame(now) {
    if (!st.playing) return;
    // Paling banyak 1 detik per frame: tab yang tersembunyi tidak melompat jauh.
    const dt = st.last ? Math.min(1, (now - st.last) / 1000) * st.speed : 0;
    st.last = now;
    const on = focusing();
    if (on) st.focusT = Math.min(focusEnd, st.focusT + dt);
    st.popT += dt * (on ? slow : 1);
    wrapCycle();
    draw();
    // Demo otomatis: beri tahu Python bahwa perjalanan pasien chat ini sudah selesai diputar.
    if (auto.wait && auto.fired !== auto.wait && focusKey === auto.wait && st.focusT >= (focus.total || 0) + AUTO_READ) {
      auto.fired = auto.wait;
      if (setTriggerValue) setTriggerValue("done", auto.wait);
    }
    if (now - st.savedAt > 1000) { save(); st.savedAt = now; }
    st.raf = requestAnimationFrame(frame);
  }
  function setPlaying(on) {
    st.playing = on;
    st.last = 0;
    cancelAnimationFrame(st.raf);
    if (on) st.raf = requestAnimationFrame(frame);
    draw();
    save();
  }
  function seekFocus(t) {
    st.focusT = clamp(t, 0, focusEnd);
    draw();
    save();
  }

  play.onclick = () => setPlaying(!st.playing);
  root.querySelector('[data-act="next"]').onclick = () => { if (hasFocus) seekFocus(world.focus.nextMark(st.focusT)); };
  root.querySelector('[data-act="back"]').onclick = () => { if (hasFocus) seekFocus(world.focus.prevMark(st.focusT)); };
  root.querySelector('[data-act="reset"]').onclick = () => { st.popT = 0; st.cycle = 1; st.last = 0; draw(); save(); };
  speed.onchange = () => { st.speed = Number(speed.value) || 1; save(); };
  scrub.oninput = () => { st.popT = (Number(scrub.value) / 1000) * pop.total; draw(); save(); };
  world.focus.seek = seekFocus;  // klik butir percakapan -> lompat di jam pasien chat

  // Kendali untuk uji browser (Playwright).
  root.hwSeek = (t) => { st.popT = clamp(t, 0, cycleLen - 0.001); setPlaying(false); };
  root.hwFocusSeek = (t) => { setPlaying(false); seekFocus(t); };
  root.hwPlay = (on) => setPlaying(Boolean(on));
  root.hwTotal = pop.total;
  root.hwMarks = world.focus.marks;
  root.hwState = () => ({
    t: st.popT, popT: st.popT, cycle: st.cycle, focusT: st.focusT, playing: st.playing, speed: st.speed,
    focusing: focusing(), finished: world.pop.finished || 0, focusTotal: focus.total || 0, hasFocus,
  });

  draw();
  if (st.playing) setPlaying(true);
  const cleanup = () => {
    // Simpan dulu (termasuk "sedang berjalan"), baru hentikan frame: rerun Streamlit
    // memasang ulang dan melanjutkan dari titik yang sama.
    save();
    st.playing = false;
    cancelAnimationFrame(st.raf);
  };
  // Data baru tanpa mengganti dunia (jeda demo, pasien yang ditunggu): tanpa membangun ulang.
  const update = (next) => {
    auto.wait = next.auto_wait || null;
    if (next.paused && st.playing) { demoPaused = true; setPlaying(false); }
    else if (!next.paused && demoPaused) { demoPaused = false; if (!st.playing) setPlaying(true); }
  };
  return { cleanup, update };
}

// ---------- demo otomatis: barisan pasien yang sudah keluar ----------

const EXIT_ROW_X = 560;   // kanan label "Pintu Keluar" (label di exit.x + 330)
const EXIT_ROW_STEP = 58;

function drawExitRow(group, exited, data) {
  // Pasien yang sudah selesai berdiri berjejer kecil di Pintu Keluar (maks. 10, terbaru di kanan).
  group.replaceChildren();
  const exit = data.exit;
  (exited || []).forEach((p, i) => {
    const x = exit.x + EXIT_ROW_X + i * EXIT_ROW_STEP;
    const y = exit.y + 46;
    const g = el("g", { class: "exit-person", transform: `translate(${x} ${y})` }, group);
    // sprite yang sama dengan pasien aktif, diperkecil; bukan kelas "patient" (bukan pasien aktif)
    const person = patientUse(g, data.colors.category[String(p.category)] || GREY);
    person.g.setAttribute("class", "exit-figure");
    person.g.setAttribute("transform", "scale(0.72)");
    txt(g, 0, 13, p.label, { class: "exit-tag", "text-anchor": "middle" });
    txt(g, 0, 21, p.category || "-", { class: "exit-tag cat", "text-anchor": "middle" });
  });
  group.dataset.count = String((exited || []).length);
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".hw");
  if (!root || !data) return;
  const focusSig = data.focus ? [data.focus.turn_key || null, data.focus.total, data.focus.path] : null;
  const signature = JSON.stringify([
    data.mode, data.total, data.path || null, data.patient ? data.patient.id : null,
    data.source || null, data.patients ? data.patients.length : 0, data.turn_key || null,
    data.population ? data.population.key : null, focusSig, data.live_epoch || 0,
    data.demo ? data.demo.epoch || 0 : null,
  ]);
  const existing = instances.get(parentElement);
  if (existing && existing.signature === signature) {
    if (existing.update) existing.update(data);
    return existing.cleanup;   // Streamlit memakai cleanup dari run terakhir saat unmount
  }
  if (existing) existing.cleanup();

  root.classList.toggle("compact", data.layout === "compact");
  root.classList.toggle("live", data.mode === "live");
  root.classList.remove("focusing", "demo-left");
  root.classList.toggle("demo", Boolean(data.demo));
  root.querySelector(".hw-live").hidden = data.mode !== "live";
  root.querySelector('[data-act="reset"]').textContent = data.mode === "live" ? "Mulai ulang" : "Ulang";
  // Sisa mode sebelumnya dibersihkan.
  root.querySelector(".hw-summary").hidden = true;
  root.querySelector(".hw-map").setAttribute("aria-description", data.source || "");

  if (data.mode === "live") {
    const { cleanup, update } = mountLive(root, data, component.setTriggerValue);
    scrollChatSoon(data);
    instances.set(parentElement, { signature, cleanup, update });
    return cleanup;
  }

  const world = buildWorld(root, data);
  const state = { t: 0, playing: false, speed: 1, raf: 0, last: 0, after: 0 };
  // Demo otomatis (mode single): aba-aba "done" setelah balasan selesai diputar
  // (pasien keluar) + jeda baca; jeda/lanjut dan kecepatan dari Python.
  let demo = data.demo || null;
  let fired = null;
  const exitRow = demo ? el("g", { class: "exit-row" }, root.querySelector(".hw-map")) : null;
  if (exitRow) drawExitRow(exitRow, demo.exited, data);
  const demoWaits = () => Boolean(demo && demo.wait && fired !== demo.wait && data.turn_key === demo.wait);
  const play = root.querySelector('[data-act="play"]');
  const scrub = root.querySelector(".hw-scrub");
  const speed = root.querySelector(".hw-speed");
  speed.value = "1";

  function announce() {
    // Posisi denah untuk log agen di chat: pesan muncul satu per satu mengikuti langkah.
    if (!data.turn_key) return;
    window.__supermenHw = { key: data.turn_key, t: state.t };
    window.dispatchEvent(new CustomEvent("supermen-hw", { detail: window.__supermenHw }));
  }
  function draw() {
    world.render(state.t);
    announce();
    scrub.value = String(Math.round((state.t / world.total) * 1000));
    play.textContent = state.playing ? "Jeda" : state.t >= world.total ? "Putar lagi" : "Putar";
  }
  function fireDone() {
    fired = demo.wait;
    state.playing = false;
    if (demo.leave) root.classList.add("demo-left");   // pasien keluar dari denah
    component.setTriggerValue("done", demo.wait);
  }
  function frame(now) {
    if (!state.playing) return;
    const dt = state.last ? ((now - state.last) / 1000) * state.speed : 0;
    state.last = now;
    state.t += dt;
    if (state.t >= world.total) {
      state.t = world.total;
      if (demoWaits()) {
        state.after += dt;
        if (state.after >= AUTO_READ) fireDone();
      } else {
        state.playing = false;
      }
    }
    draw();
    if (state.playing) state.raf = requestAnimationFrame(frame);
  }
  function setPlaying(on) {
    state.playing = on;
    state.last = 0;
    cancelAnimationFrame(state.raf);
    if (on) state.raf = requestAnimationFrame(frame);
    draw();
  }
  function seek(t) {
    state.t = clamp(t, 0, world.total);
    state.last = 0;
    draw();
  }
  world.seek = seek;

  play.onclick = () => {
    if (!state.playing && state.t >= world.total) state.t = 0;
    setPlaying(!state.playing);
  };
  root.querySelector('[data-act="next"]').onclick = () => { setPlaying(false); seek(world.nextMark(state.t)); };
  root.querySelector('[data-act="back"]').onclick = () => { setPlaying(false); seek(world.prevMark(state.t)); };
  root.querySelector('[data-act="reset"]').onclick = () => { setPlaying(false); seek(0); };
  speed.onchange = () => { state.speed = Number(speed.value) || 1; };
  scrub.oninput = () => { setPlaying(false); seek((Number(scrub.value) / 1000) * world.total); };

  // Kendali untuk uji browser (Playwright): lompat ke waktu tertentu tanpa menunggu.
  root.hwSeek = (t) => { setPlaying(false); seek(t); };
  root.hwTotal = world.total;
  root.hwMarks = world.marks;
  root.hwState = () => ({
    t: state.t, playing: state.playing, speed: state.speed, total: world.total, after: state.after,
    demo: Boolean(demo), fired, wait: demo ? demo.wait : null,
    exitRow: exitRow ? exitRow.childElementCount : 0, left: root.classList.contains("demo-left"),
  });

  function applyDemo(next) {
    demo = next;
    state.speed = Number(demo.speed) || 1;
    speed.value = String(state.speed);
    if (exitRow) drawExitRow(exitRow, demo.exited, data);
    if (demo.paused) setPlaying(false);
    else if (!state.playing && (state.t < world.total || demoWaits())) setPlaying(true);
  }

  state.t = clamp(data.start_at || 0, 0, world.total);
  draw();
  if (demo) {
    applyDemo(demo);
  } else if (data.autoplay && state.t < world.total) {
    setPlaying(true);
  }
  scrollChatSoon(data);
  const cleanup = () => {
    state.playing = false;
    cancelAnimationFrame(state.raf);
  };
  // Klik pesan agen di chat: lompat ke langkah itu (hanya untuk giliran yang sedang tampil).
  const onSeek = (ev) => {
    if (!ev.detail || ev.detail.key !== data.turn_key) return;
    setPlaying(false);
    seek(ev.detail.t);
    // Demo otomatis: setelah lompat tetap berjalan, agar aba-aba "done" tetap terkirim.
    if (demo && !demo.paused) setPlaying(true);
  };
  window.addEventListener("supermen-hw-seek", onSeek);
  const cleanupAll = () => {
    cleanup();
    window.removeEventListener("supermen-hw-seek", onSeek);
  };
  const update = (next) => { if (demo && next.demo) applyDemo(next.demo); };
  instances.set(parentElement, { signature, cleanup: cleanupAll, update });
  return cleanupAll;
}
