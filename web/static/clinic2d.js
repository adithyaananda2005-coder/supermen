// Cadangan 2D (SVG) untuk tab Klinik 3D, dipakai jika browser tidak menyediakan WebGL2 atau
// konteks WebGL hilang. Denah, rute, dan antarmukanya sama dengan Scene3D (clinic3d.js),
// jadi pengendali Clinic, label, gelembung, dan antrean Pintu Keluar tetap bekerja sama.
import { svg } from "./ui.js";

const HEIGHT_TO_PLAN = 0.5;   // tinggi 3D -> geser ke atas pada denah 2D (label di atas kepala)
const CATEGORY_FILL = { HIGH: "#7A0E0E", UNCERTAIN: "#F2A900", LOW: "#2E7D32", REVIEW: "#546E7A" };
// Bentuk berbeda per kategori (tidak hanya warna): ▲ HIGH, ◆ UNCERTAIN, ▼ LOW, ■ REVIEW.
const MARKER_POINTS = {
  HIGH: "0,-7 7,5 -7,5",
  UNCERTAIN: "0,-7.5 6,0 0,7.5 -6,0",
  LOW: "0,7 7,-5 -7,-5",
  REVIEW: "-5.5,-5.5 5.5,-5.5 5.5,5.5 -5.5,5.5",
};
const PATIENT_COLOR = "#8EC3E6";
const SKIN = "#F1C9A5";

function ease(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

function polyline(points) {
  return points.map(([x, y]) => `${x},${y}`).join(" ");
}

const FRAME_PAD_Y = 150;   // px, sama dengan Klinik 3D

export class Scene2D {
  constructor(stage, clinic, controller) {
    this.mode = "2d";
    this.stage = stage;
    this.clinic = clinic;
    this.controller = controller;
    this.cw = 1;
    this.ch = 1;
    this.rooms = new Map();
    this.loops = new Map();
    this.box = { x: 0, y: 0, w: clinic.width, h: clinic.height };
    this.rectNow = null;
    this.tween = null;
    this.root = svg("svg", {
      class: "clinic-svg", "aria-hidden": "true", focusable: "false", preserveAspectRatio: "xMidYMid meet",
    });
    stage.prepend(this.root);
    this.build();
  }

  build() {
    const c = this.clinic;
    const b = c.building;
    const ex = c.exit;
    const cw = c.corridors.width;
    const add = (tag, attrs, parent = this.root) => {
      const node = svg(tag, attrs);
      parent.append(node);
      return node;
    };
    add("rect", { x: b.x - 12, y: b.y - 12, width: b.w + 24, height: ex.y + ex.h - b.y + 24, rx: 10, fill: "#EFE6DF" });
    add("rect", { x: b.x, y: b.y, width: b.w, height: b.h, fill: "#F8F2ED", stroke: "#E3D6CD", "stroke-width": 4 });
    for (const y of c.corridors.rows) add("rect", { x: b.x, y: y - cw / 2, width: b.w, height: cw, fill: "#EADFD6" });
    for (const x of c.corridors.cols) add("rect", { x: x - cw / 2, y: b.y, width: cw, height: b.h, fill: "#EADFD6" });
    add("rect", { x: ex.x, y: ex.y, width: ex.w, height: ex.h, rx: 6, fill: "#F7E7E7", stroke: "#EBC9C9" });
    add("rect", { x: ex.door.x - 27, y: ex.door.y - 10, width: 54, height: 8, rx: 2, fill: "#C62828" });
    for (const room of c.rooms) this.buildRoom(room, add);
    const loopLayer = add("g", { class: "c2-loops" });
    for (const [key, points] of Object.entries(this.controller.loopPoints)) {
      const group = add("g", { class: "c2-loop" }, loopLayer);
      add("polyline", { points: polyline(points), class: "c2-loop-halo" }, group);
      add("polyline", { points: polyline(points), class: "c2-loop-core" }, group);
      this.loops.set(key, group);
    }
    this.people = add("g", { class: "c2-people" });
  }

  buildRoom(room, add) {
    const { x, y, w, h } = room;
    const group = add("g", { class: "c2-room", dataset: { node: room.node } });
    add("rect", { x, y, width: w, height: h, fill: room.fill }, group);
    const glow = add("rect", { x: x + 3, y: y + 3, width: w - 6, height: h - 6, fill: room.accent, class: "c2-glow" }, group);
    add("rect", { x, y, width: w, height: 7, fill: room.accent }, group);
    const gap = 46;
    const door = room.door.x;
    const wall = { stroke: "#CDBFB6", "stroke-width": 4, "stroke-linecap": "square" };
    add("line", { x1: x, y1: y, x2: x, y2: y + h, ...wall }, group);
    add("line", { x1: x + w, y1: y, x2: x + w, y2: y + h, ...wall }, group);
    add("line", { x1: x, y1: y + h, x2: door - gap / 2, y2: y + h, ...wall }, group);
    add("line", { x1: door + gap / 2, y1: y + h, x2: x + w, y2: y + h, ...wall }, group);
    const s = room.staff;
    if (room.node !== "entry") add("rect", { x: s.x - 38, y: s.y + 12, width: 76, height: 16, rx: 3, fill: "#B98B62" }, group);
    add("circle", { cx: s.x, cy: s.y, r: 12, fill: room.uniform, stroke: "#FFFFFF", "stroke-width": 2 }, group);
    add("circle", { cx: s.x, cy: s.y - 1, r: 6.2, fill: SKIN }, group);
    group.addEventListener("click", () => this.controller.focus(room.node));
    this.rooms.set(room.node, glow);
  }

  createPatient() {
    const g = svg("g", { class: "c2-patient", display: "none" });
    g.append(
      svg("ellipse", { cx: 0, cy: 11, rx: 11, ry: 4, fill: "#2A1A1A", "fill-opacity": 0.16 }),
      svg("circle", { r: 12, fill: PATIENT_COLOR, stroke: "#2A1A1A", "stroke-width": 1.5 }),
      svg("circle", { cy: -1, r: 6.2, fill: SKIN }),
    );
    const marker = svg("polygon", { transform: "translate(0 -22)", display: "none", stroke: "#FFFFFF", "stroke-width": 1.2 });
    g.append(marker);
    this.people.append(g);
    return { g, marker };
  }

  showPatient(handle, on) {
    handle.g.setAttribute("display", on ? "inline" : "none");
  }

  placePatient(handle, x, y, angle, bob) {
    handle.g.setAttribute("transform", `translate(${x.toFixed(1)} ${(y - (bob || 0)).toFixed(1)})`);
  }

  setMarker(handle, category) {
    if (!category) {
      handle.marker.setAttribute("display", "none");
      return;
    }
    handle.marker.setAttribute("points", MARKER_POINTS[category] || MARKER_POINTS.REVIEW);
    handle.marker.setAttribute("fill", CATEGORY_FILL[category] || CATEGORY_FILL.REVIEW);
    handle.marker.setAttribute("display", "inline");
  }

  setRoom(node, state) {
    const glow = this.rooms.get(node);
    if (glow) glow.setAttribute("class", `c2-glow ${state}`);
  }

  showLoop(key) {
    const loop = this.loops.get(key);
    if (loop) loop.classList.add("on");
  }

  clearLoops() {
    for (const loop of this.loops.values()) loop.classList.remove("on");
  }

  // ---------- tampilan (viewBox) ----------

  // HUD (atas) dan bilah keterangan (bawah) melayang di atas denah: tinggi yang dipakai dikurangi.
  fitBox(rect) {
    const usable = Math.max(120, this.ch - FRAME_PAD_Y);
    const scale = Math.max((rect.x1 - rect.x0) / Math.max(1, this.cw - 24), (rect.y1 - rect.y0) / usable);
    const w = this.cw * scale;
    const h = this.ch * scale;
    return { x: (rect.x0 + rect.x1) / 2 - w / 2, y: (rect.y0 + rect.y1) / 2 - h / 2, w, h };
  }

  apply(box) {
    this.box = box;
    this.root.setAttribute("viewBox", `${box.x.toFixed(1)} ${box.y.toFixed(1)} ${box.w.toFixed(1)} ${box.h.toFixed(1)}`);
  }

  focus(rect, animate) {
    this.rectNow = rect;
    const to = this.fitBox(rect);
    if (!animate) {
      this.tween = null;
      this.apply(to);
      return;
    }
    this.tween = { from: { ...this.box }, to, t: 0, duration: 0.6 };
  }

  refit() {
    if (!this.rectNow) return;
    this.tween = null;
    this.apply(this.fitBox(this.rectNow));
  }

  finishTweens() {
    if (this.tween) {
      this.apply(this.tween.to);
      this.tween = null;
    }
  }

  tick(dt) {
    if (!this.tween) return false;
    const tw = this.tween;
    tw.t += dt;
    const k = ease(Math.min(1, tw.t / tw.duration));
    const mix = (key) => tw.from[key] + (tw.to[key] - tw.from[key]) * k;
    this.apply({ x: mix("x"), y: mix("y"), w: mix("w"), h: mix("h") });
    if (k >= 1) this.tween = null;
    return Boolean(this.tween);
  }

  resize() {
    const width = this.stage.clientWidth;
    const height = this.stage.clientHeight;
    if (!width || !height) return false;
    const changed = width !== this.cw || height !== this.ch;
    this.cw = width;
    this.ch = height;
    return changed;
  }

  render() {}

  // Titik denah (x, y) dan tinggi h -> piksel di panggung (sama dengan preserveAspectRatio meet).
  project(x, y, h) {
    const b = this.box;
    const scale = Math.min(this.cw / b.w, this.ch / b.h);
    const ox = (this.cw - b.w * scale) / 2;
    const oy = (this.ch - b.h * scale) / 2;
    return { x: ox + (x - b.x) * scale, y: oy + (y - h * HEIGHT_TO_PLAN - b.y) * scale };
  }

  stats() {
    return { nodes: this.root.getElementsByTagName("*").length };
  }

  dispose() {
    this.root.remove();
  }
}
