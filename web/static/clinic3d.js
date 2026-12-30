// Halaman Klinik 3D. Denah dan rute dari world_trace (lewat /api/flow), digambar dengan Three.js
// (vendor/three, lokal): kamera perspektif miring yang bisa diputar dan diperbesar (OrbitControls,
// dibatasi), bentuk low-poly dari geometri dasar, tanpa model, tekstur, atau font dari luar.
// Tanpa WebGL2 (atau jika konteksnya hilang): cadangan 2D SVG dari data yang sama (clinic2d.js).
//
// Event SSE yang sama dengan chat menggerakkan klinik: pasien muncul di Ruang Tunggu saat datanya mulai
// diproses, berjalan ke ruang agen, gelembung pesan tampil di atas petugas, loop menyala oranye
// dengan "↺ putaran n", lalu pasien keluar lewat Pintu Keluar; kartu hasil di chat baru muncul
// setelah pasien keluar. Data kurang: pasien menunggu di Agen Penerima. Pertanyaan biasa tidak
// memindahkan pasien.
// Hemat memori: geometri dan material dipakai bersama, pasien dari pool tetap, render hanya saat
// ada gerakan, berhenti saat halaman tersembunyi; Pasien Baru membuang seluruh adegan (dispose)
// lalu membangunnya lagi.
import { Scene2D } from "./clinic2d.js";
import { agentVars, CATEGORY_CLASS, CATEGORY_ICON, el, nt } from "./ui.js";

const WALK_SPEED = 430;      // satuan denah per detik pada 1× (sama dengan world_trace.WALK_SPEED)
const BUBBLE_HIDE_MS = 5000;
const POOL_SIZE = 14;        // 10 di Pintu Keluar + pasien aktif + pasien menunggu + cadangan
const FIGURE_SCALE = 1.4;   // sosok sedikit diperbesar agar terbaca di panel kecil
const PERSON_H = 34 * FIGURE_SCALE;
const WALL_H = 42;
const STAY = new Set(["chat_intake", "general_answer", "out_of_scope"]);   // = events.STAY_FUNCTIONS
const PATIENT_COLOR = "#8EC3E6";
const SLOT_X0 = 262;
const SLOT_DX = 64;
const IDLE_CAPTION = "Kirim data pasien untuk melihat pasien berjalan ke ruang 6 agen. Seret untuk memutar, gulir untuk memperbesar.";
const LABEL_H = PERSON_H + 18;   // label ruangan melayang di atas petugas
const BUBBLE_H = PERSON_H + 46;  // gelembung pesan di atas label ruangan

// ---------- rute ----------

export function pathOf(points) {
  const segments = [];
  let total = 0;
  for (let i = 1; i < (points || []).length; i += 1) {
    const [x1, y1] = points[i - 1];
    const [x2, y2] = points[i];
    const length = Math.hypot(x2 - x1, y2 - y1);
    if (length > 0) {
      segments.push({ x1, y1, x2, y2, length, start: total });
      total += length;
    }
  }
  const last = points && points.length ? points[points.length - 1] : [0, 0];
  return {
    length: total,
    end: { x: last[0], y: last[1] },
    at(distance) {
      const d = Math.max(0, Math.min(total, distance));
      let seg = segments[segments.length - 1];
      for (const s of segments) {
        if (d <= s.start + s.length) {
          seg = s;
          break;
        }
      }
      const t = (d - seg.start) / seg.length;
      return { x: seg.x1 + (seg.x2 - seg.x1) * t, y: seg.y1 + (seg.y2 - seg.y1) * t, angle: Math.atan2(seg.y2 - seg.y1, seg.x2 - seg.x1) };
    },
  };
}

// Label loop: di tengah segmen mendatar paling bawah (koridor) dari rutenya.
function loopAnchor(points) {
  let best = null;
  for (let i = 1; i < points.length; i += 1) {
    const [x1, y1] = points[i - 1];
    const [x2, y2] = points[i];
    if (y1 === y2 && x1 !== x2 && (!best || y1 > best.y)) best = { x: (x1 + x2) / 2, y: y1 };
  }
  return best || { x: points[0][0], y: points[0][1] };
}

function ease(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

// ---------- lapisan HTML di atas kanvas: label tajam, bisa diklik, dan notranslate ----------

class Overlay {
  constructor(stage, clinic, controller) {
    this.items = [];
    this.corners = [];
    this.root = el("div", { class: "clinic-overlay" });
    stage.append(this.root);
    for (const room of clinic.rooms) {
      const label = nt(el("button", {
        type: "button", class: "room-label", dataset: { node: room.node }, "aria-pressed": "false",
        title: `${room.staff_title}. Klik untuk fokus ke ruangan ini.`,
      }, el("strong", null, room.label), el("span", null, room.lines[1] || room.subtitle || "")));
      label.addEventListener("click", () => controller.focus(room.node));
      this.corners.push(this.add(label, room.staff.x, room.staff.y, LABEL_H, "above"));
    }
    this.exitCount = el("span", { class: "exit-count", hidden: true });
    this.add(nt(el("span", { class: "place-label" }, clinic.exit.label, this.exitCount)),
      clinic.exit.x + 12, clinic.exit.y + 8, 2, "corner");
    const lobby = clinic.rooms.find((room) => room.node === "entry");
    if (lobby) this.add(nt(el("span", { class: "place-label user-label" }, "Pengguna")), lobby.staff.x, lobby.staff.y + 10, 0, "below");
    this.bubble = this.add(el("div", { class: "cl-bubble", hidden: true }), 0, 0, BUBBLE_H, "above");
    this.bubbleSize = { w: 0, h: 0 };
    this.loops = new Map();
    for (const [key, points] of Object.entries(controller.loopPoints)) {
      const at = loopAnchor(points);
      this.loops.set(key, this.add(el("span", { class: "cl-loop", hidden: true }), at.x, at.y, 6, "below"));
    }
    this.project = null;
    this.width = 0;
    this.height = 0;
  }

  add(node, x, y, h, align) {
    node.classList.add("cl-pin", `cl-${align}`);
    this.root.append(node);
    const item = { node, x, y, h, align };
    this.items.push(item);
    return item;
  }

  // Label ruangan selalu melayang di atas petugas (3D dan 2D).
  setMode() {}

  update(project, width, height) {
    this.project = project;
    this.width = width;
    this.height = height;
    for (const item of this.items) if (!item.node.hidden) this.place(item);
  }

  place(item) {
    if (!this.project) return;
    let { x, y } = this.project(item.x, item.y, item.h);
    if (item === this.bubble) {
      // Petugas di luar layar (kamera fokus ke ruangan lain): gelembung disembunyikan.
      const off = x < -20 || x > this.width + 20 || y < -20 || y > this.height + 20;
      item.node.classList.toggle("offstage", off);
      // Gelembung tetap di dalam panggung: digeser ke dalam di tepi kiri, kanan, dan atas.
      const { w, h } = this.bubbleSize;
      x = Math.min(Math.max(x, w / 2 + 6), Math.max(w / 2 + 6, this.width - w / 2 - 6));
      y = Math.max(y, h + 6);
    }
    item.node.style.setProperty("--px", `${x.toFixed(1)}px`);
    item.node.style.setProperty("--py", `${y.toFixed(1)}px`);
  }

  showBubble(x, y, header, text, loop, agent) {
    const node = this.bubble.node;
    // replaceChildren bawaan menulis null sebagai teks "null": hanya node yang ada yang dikirim.
    node.replaceChildren(...[nt(el("strong", null, header)), el("span", { class: "cl-text" }, text),
      loop ? nt(el("span", { class: "cl-bubble-loop" }, loop)) : null].filter(Boolean));
    for (const [name, value] of Object.entries(agentVars(agent))) node.style.setProperty(name, value);
    Object.assign(this.bubble, { x, y });
    node.hidden = false;
    this.bubbleSize = { w: node.offsetWidth, h: node.offsetHeight };
    this.place(this.bubble);   // posisi baru langsung, tidak menunggu frame berikutnya
  }

  hideBubble() {
    this.bubble.node.hidden = true;
  }

  showLoop(key, text) {
    const item = this.loops.get(key);
    if (!item) return;
    item.node.textContent = text;
    item.node.hidden = false;
  }

  clearLoops() {
    for (const item of this.loops.values()) item.node.hidden = true;
  }

  setFocused(node) {
    for (const label of this.root.querySelectorAll(".room-label")) {
      label.setAttribute("aria-pressed", String(label.dataset.node === node));
    }
  }

  setExitCount(count) {
    this.exitCount.textContent = count ? `${count} pasien terakhir` : "";
    this.exitCount.hidden = !count;
  }
}

// ---------- pengendali: event SSE -> gerakan ----------

export class Clinic {
  // options.three: modul Three.js (null = langsung 2D); options.controls: kelas OrbitControls;
  // options.speed: () => tempo pemutar.
  constructor(root, flow, options = {}) {
    this.root = root;
    this.three = options.three || null;
    this.Controls = options.controls || null;
    this.lost = false;
    this.clinic = flow.clinic;
    this.agents = Object.fromEntries(flow.agents.map((agent) => [agent.name, agent]));
    this.places = { ...Object.fromEntries(flow.clinic.rooms.map((room) => [room.node, room])), exit: flow.clinic.exit };
    this.loops = Object.fromEntries(flow.loops.map((loop) => [`${loop.from}>${loop.to}`, loop]));
    this.loopPoints = {
      "penerima>penerima": flow.clinic.loop_routes.penerima,
      "laporan>laporan": flow.clinic.loop_routes.laporan,
      "evaluasi>triase": flow.clinic.routes["evaluasi>triase"],
    };
    this.speed = options.speed || (() => 1);
    this.exitKeep = options.exitKeep || 10;   // = auto_demo.EXIT_KEEP (lewat /api/meta)
    this.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.visible = true;
    this.walks = new Set();
    this.raf = 0;
    this.last = 0;
    this.patient = null;       // pasien giliran ini
    this.waiting = null;       // pasien chat yang menunggu di Agen Penerima (data kurang)
    this.exiting = null;
    this.turnPatient = null;
    this.queue = [];           // Pintu Keluar, terbaru di depan
    this.loopCounts = {};
    this.roomStates = {};
    this.shownLoops = new Set();
    this.patientLabel = "";
    this.bubbleTimer = 0;
    this.view = "all";
    this.build(options.three || null);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.settleMotion();
      else this.wake();
    });
  }

  build(three) {
    this.stage = el("div", { class: "clinic-stage" });
    this.caption = el("p", { class: "clinic-caption" }, IDLE_CAPTION);
    this.modeChip = el("span", { class: "clinic-mode", hidden: true, title: "Browser ini tidak menyediakan WebGL2" }, "2D tanpa WebGL");
    const fit = el("button", { type: "button", class: "btn btn-small btn-glass clinic-fit" }, "Lihat semua ruangan");
    fit.addEventListener("click", () => this.fitAll());
    const shape = (category) => el("span", { class: `lg-shape ${CATEGORY_CLASS[category]}`, "aria-hidden": "true" }, CATEGORY_ICON[category]);
    const legend = nt(el("p", { class: "clinic-legend", title: "Penanda kategori pasien di Pintu Keluar" },
      ...["HIGH", "UNCERTAIN", "LOW", "REVIEW"].map((category) => el("span", null, shape(category), category))));
    this.root.replaceChildren(el("div", { class: "clinic" }, this.stage,
      el("div", { class: "clinic-bar" }, this.modeChip, this.caption, legend, fit)));
    this.scene = three ? this.createScene3D(three) : null;
    if (!this.scene) this.scene = new Scene2D(this.stage, this.clinic, this);
    this.overlay = new Overlay(this.stage, this.clinic, this);
    this.setMode(this.scene.mode);
    this.pool = [];
    for (let i = 0; i < POOL_SIZE; i += 1) {
      this.pool.push({
        index: i, handle: this.scene.createPatient(), active: false, place: null, x: 0, y: 0, category: null,
        label: "", aside: false,
        tag: this.overlay.add(el("span", { class: "cl-tag", hidden: true }), 0, 0, PERSON_H + 14, "above"),
      });
    }
    this.observer = new ResizeObserver(() => {
      if (this.scene.resize()) {
        this.scene.refit();
        this.redraw();
      }
    });
    this.observer.observe(this.stage);
    this.scene.resize();
    this.scene.focus(this.rect("all"), false);
    this.redraw();
  }

  createScene3D(three) {
    const canvas = el("canvas", { class: "clinic-canvas", "aria-hidden": "true" });
    let gl = null;
    try {
      gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "low-power" });
    } catch {
      gl = null;
    }
    if (!gl || !this.Controls) return null;
    try {
      return new Scene3D(three, this.Controls, this.stage, canvas, gl, this.clinic, this);
    } catch (error) {
      console.error("Klinik 3D gagal dibuat, memakai tampilan 2D", error);
      canvas.remove();
      return null;
    }
  }

  setMode(mode) {
    this.mode = mode;
    this.overlay.setMode(mode);
    this.modeChip.hidden = mode === "3d";
    this.stage.setAttribute("role", "group");
    this.stage.setAttribute("aria-label", mode === "3d"
      ? "Klinik 3D: 6 ruang agen, Ruang Tunggu, dan Pintu Keluar"
      : "Klinik 2D: 6 ruang agen, Ruang Tunggu, dan Pintu Keluar");
  }

  // Konteks WebGL hilang (GPU direset): lanjut dengan 2D tanpa kehilangan posisi pasien.
  useScene2D() {
    if (this.scene.mode === "2d") return;
    this.lost = true;
    const old = this.scene;
    this.scene = new Scene2D(this.stage, this.clinic, this);
    old.dispose();
    for (const patient of this.pool) {
      patient.handle = this.scene.createPatient();
      this.scene.showPatient(patient.handle, patient.active);
      this.scene.placePatient(patient.handle, patient.x, patient.y, null, 0);
      this.scene.setMarker(patient.handle, patient.category);
    }
    for (const [node, state] of Object.entries(this.roomStates)) this.scene.setRoom(node, state);
    for (const key of this.shownLoops) this.scene.showLoop(key);
    this.setMode("2d");
    this.scene.resize();
    this.scene.focus(this.rect(this.view), false);
    this.redraw();
  }

  // ---------- kamera ----------

  rect(node) {
    const c = this.clinic;
    if (node === "all" || !this.places[node]) {
      return { x0: c.building.x - 6, y0: c.building.y - 12, x1: c.building.x + c.building.w + 6, y1: c.exit.y + c.exit.h + 4 };
    }
    const r = this.places[node];
    return { x0: r.x - 40, y0: r.y - 50, x1: r.x + r.w + 40, y1: r.y + r.h + 36 };
  }

  focus(node) {
    this.view = node;
    this.overlay.setFocused(node);
    this.scene.focus(this.rect(node), this.animated());
    this.kick();
    this.redraw();
  }

  fitAll() {
    this.view = "all";
    this.overlay.setFocused(null);
    this.scene.focus(this.rect("all"), this.animated(), true);
    this.kick();
    this.redraw();
  }

  // ---------- animasi ----------

  shown() {
    return this.visible && !document.hidden;
  }

  animated() {
    return this.shown() && !this.reduced;
  }

  kick() {
    if (!this.raf && this.shown()) this.raf = requestAnimationFrame((now) => this.frameTick(now));
  }

  frameTick(now) {
    this.raf = 0;
    const dt = this.last ? Math.min(0.05, (now - this.last) / 1000) : 1 / 60;
    this.last = now;
    for (const walk of [...this.walks]) this.advance(walk, dt);
    const more = this.scene.tick(dt, now, this.reduced);
    this.draw();
    if (this.walks.size || more) this.kick();
    else this.last = 0;
  }

  draw() {
    this.scene.render();
    this.overlay.update((x, y, h) => this.scene.project(x, y, h), this.scene.cw, this.scene.ch);
  }

  redraw() {
    if (this.shown() && !this.raf) this.draw();
  }

  // Tab disembunyikan atau halaman di latar: jalan selesai seketika, render berhenti.
  settleMotion() {
    for (const walk of [...this.walks]) this.finishWalk(walk);
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.last = 0;
    this.scene.finishTweens();
  }

  wake() {
    if (!this.shown()) return;
    this.scene.resize();
    this.scene.refit();
    this.draw();
    this.kick();
  }

  setVisible(on) {
    this.visible = on;
    if (on) this.wake();
    else this.settleMotion();
  }

  walk(patient, points) {
    const path = pathOf(points);
    for (const walk of [...this.walks]) if (walk.patient === patient) this.finishWalk(walk);
    if (!this.animated() || path.length === 0) {
      this.setAt(patient, path.end.x, path.end.y, null, 0);
      this.redraw();
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      this.walks.add({ patient, path, distance: 0, resolve });
      this.kick();
    });
  }

  advance(walk, dt) {
    walk.distance += WALK_SPEED * this.speed() * dt;
    if (walk.distance >= walk.path.length) {
      this.finishWalk(walk);
      return;
    }
    const p = walk.path.at(walk.distance);
    const phase = walk.distance / 9;
    this.setAt(walk.patient, p.x, p.y, p.angle, Math.abs(Math.sin(phase)) * 2.6, phase);
  }

  finishWalk(walk) {
    this.setAt(walk.patient, walk.path.end.x, walk.path.end.y, null, 0);
    this.walks.delete(walk);
    walk.resolve();
  }

  setAt(patient, x, y, angle, bob, phase = null) {
    patient.x = x;
    patient.y = y;
    patient.tag.x = x;
    patient.tag.y = y;
    this.scene.placePatient(patient.handle, x, y, angle, bob, phase);
  }

  // ---------- ruangan dan loop ----------

  setRoom(node, state) {
    this.roomStates[node] = state;
    this.scene.setRoom(node, state);
  }

  clearTurn() {
    this.loopCounts = {};
    this.shownLoops.clear();
    this.scene.clearLoops();
    this.overlay.clearLoops();
    for (const node of Object.keys(this.places)) if (node !== "exit") this.setRoom(node, "idle");
  }

  // ---------- pasien ----------

  spawn() {
    let patient = this.pool.find((p) => !p.active);
    if (!patient) patient = this.queue[this.queue.length - 1];
    this.release(patient);
    const lobby = this.places.entry.spot;
    Object.assign(patient, { active: true, place: "entry", category: null, label: this.patientLabel, aside: false });
    this.scene.showPatient(patient.handle, true);
    this.scene.setMarker(patient.handle, null);
    this.setAt(patient, lobby.x, lobby.y, null, 0);
    this.setTag(patient, this.patientLabel || "pasien");
    return patient;
  }

  release(patient) {
    if (!patient) return;
    for (const walk of [...this.walks]) if (walk.patient === patient) this.finishWalk(walk);
    Object.assign(patient, { active: false, place: null, category: null, label: "", aside: false });
    this.scene.showPatient(patient.handle, false);
    this.scene.setMarker(patient.handle, null);
    patient.tag.node.hidden = true;
    const index = this.queue.indexOf(patient);
    if (index >= 0) this.queue.splice(index, 1);
    if (this.patient === patient) this.patient = null;
    if (this.waiting === patient) this.waiting = null;
    if (this.exiting === patient) this.exiting = null;
    if (this.turnPatient === patient) this.turnPatient = null;
  }

  setTag(patient, ...content) {
    const node = patient.tag.node;
    node.replaceChildren(...content);
    node.className = "cl-tag cl-pin cl-above";
    node.hidden = false;
  }

  slot(index) {
    return { x: SLOT_X0 + SLOT_DX * index, y: this.places.exit.spot.y };
  }

  restack() {
    this.queue.forEach((patient, index) => {
      const slot = this.slot(index);
      this.walk(patient, [[patient.x, patient.y], [slot.x, slot.y]]);
      this.resultTag(patient, index === 0);
    });
    this.overlay.setExitCount(this.queue.length);
  }

  resultTag(patient, full) {
    const category = patient.category;
    const icon = el("span", { "aria-hidden": "true" }, CATEGORY_ICON[category] || "•");
    if (full) this.setTag(patient, icon, ` ${category}${patient.label ? ` · ${patient.label}` : ""}`);
    else this.setTag(patient, icon);
    patient.tag.node.classList.add("cl-tag-result", CATEGORY_CLASS[category] || "cat-rev", ...(full ? [] : ["cl-tag-mini"]));
    nt(patient.tag.node);
  }

  enqueue(patient, result) {
    patient.category = result.category;
    patient.label = result.patient_id || patient.label || "";
    this.scene.setMarker(patient.handle, result.category);
    this.queue.unshift(patient);
    while (this.queue.length > this.exitKeep) this.release(this.queue[this.queue.length - 1]);
    this.restack();
  }

  // Pasien chat yang menunggu menepi ke sisi ruangan agar pasien contoh bisa lewat.
  stepAside(patient) {
    const room = this.places[patient.place];
    if (!room || !room.user || patient.aside) return;
    patient.aside = true;
    this.walk(patient, [[patient.x, patient.y], [room.user.x, room.user.y]]);
  }

  stepBack(patient) {
    const room = this.places[patient.place];
    if (!room || !patient.aside) return;
    patient.aside = false;
    this.walk(patient, [[patient.x, patient.y], [room.spot.x, room.spot.y]]);
  }

  // ---------- event pemutar ----------

  handle(event) {
    switch (event.type) {
      case "turn_start": this.onTurn(event); return null;
      case "agent_start": return this.onStart(event);
      case "agent_message": return this.onMessage(event);
      case "card_update": this.onCard(event); return null;
      case "agent_end": return this.onEnd(event);
      case "result": this.onResult(event); return null;
      case "done": this.onDone(event); return null;
      default: return null;
    }
  }

  // Event lokal dari app.js sebelum event server: chat melanjutkan pasien yang menunggu,
  // pasien contoh/populasi/demo selalu pasien baru.
  onTurn(event) {
    this.turnPatient = null;
    this.patientLabel = "";
    if (event.source === "chat" && this.waiting) {
      this.patient = this.waiting;
      this.waiting = null;
      this.turnPatient = this.patient;
      this.patientLabel = this.patient.label || "";
      this.stepBack(this.patient);
    } else if (this.waiting) {
      // Pasien demo baru: kasus sebelumnya sudah ditinggalkan. Pasien contoh: yang menunggu menepi.
      if (event.source === "demo") this.release(this.waiting);
      else this.stepAside(this.waiting);
    }
  }

  onStart(event) {
    if (event.step === 1) this.clearTurn();
    this.setRoom(event.agent, "active");
    let loopText = "";
    if (event.back_edge) {
      const key = `${event.from}>${event.agent}`;
      const loop = this.loops[key];
      this.loopCounts[key] = (this.loopCounts[key] || 0) + 1;
      loopText = `↺ putaran ${this.loopCounts[key]} · ${loop ? loop.name : "loop"}`;
      this.shownLoops.add(key);
      this.scene.showLoop(key);
      this.overlay.showLoop(key, loopText);
    }
    this.setCaption(`Langkah ${event.step} · ${event.label}`, loopText);
    this.kick();
    const patient = this.patient;
    if (!patient || (patient.place === event.agent && !event.back_edge)) {
      this.redraw();
      return null;
    }
    const points = event.from === event.agent && event.back_edge
      ? this.clinic.loop_routes[event.agent]
      : this.clinic.routes[`${patient.place}>${event.agent}`];
    patient.place = event.agent;
    return this.walk(patient, points);
  }

  onMessage(event) {
    const involved = (event.parts || []).some((part) => !STAY.has(part.function));
    let arrive = null;
    if (involved && !this.patient && this.places[event.sender]) {
      const patient = this.spawn();
      this.patient = patient;
      this.turnPatient = patient;
      arrive = this.walk(patient, this.clinic.routes[`entry>${event.sender}`]);
      patient.place = event.sender;
    }
    if (!arrive) {
      this.showBubble(event);
      return null;
    }
    return arrive.then(() => this.showBubble(event));
  }

  showBubble(event) {
    const place = this.places[event.sender] || this.places.entry;
    const loop = event.round > 0 && event.loop ? `↺ putaran ${event.round} · ${event.loop}` : null;
    clearTimeout(this.bubbleTimer);
    this.overlay.showBubble(place.staff.x, place.staff.y, `${event.sender_label} → ${event.receiver_label}`, event.text, loop,
      this.agents[event.sender]);
    this.redraw();
  }

  onCard(event) {
    if (!event.patient_id) return;
    this.patientLabel = event.patient_id;
    if (this.patient) {
      this.patient.label = event.patient_id;
      this.setTag(this.patient, event.patient_id);
      this.redraw();
    }
  }

  onEnd(event) {
    this.setRoom(event.agent, "done");
    this.redraw();
    if (event.next !== "__end__" || event.agent !== "laporan" || !this.patient) return null;
    const patient = this.patient;
    this.patient = null;
    this.exiting = patient;
    const points = this.clinic.routes[`${patient.place}>exit`];
    patient.place = "exit";
    this.setCaption("Pasien menuju Pintu Keluar", "");
    return this.walk(patient, points);
  }

  onResult(event) {
    let patient = this.exiting;
    if (!patient && this.patient) {
      patient = this.patient;
      this.patient = null;
      this.setAt(patient, this.places.exit.spot.x, this.places.exit.spot.y, null, 0);
    }
    this.exiting = null;
    if (!patient) return;
    patient.place = "exit";
    this.enqueue(patient, event);
    this.setCaption(`${event.patient_id || "Pasien"} keluar: ${CATEGORY_ICON[event.category] || ""} ${event.category}`,
      event.probability_text ? `probabilitas RF ${event.probability_text}` : "");
    this.redraw();
  }

  onDone(event) {
    for (const [node, state] of Object.entries(this.roomStates)) if (state === "active") this.setRoom(node, "done");
    if (this.exiting) this.release(this.exiting);
    if (event.stopped) {
      this.release(this.patient);
      this.setCaption("Demo dihentikan", "giliran yang sedang berjalan dibatalkan");
    } else if (this.patient) {
      if (event.ok === false) {
        this.release(this.patient);
        this.setCaption("Giliran gagal diproses", "");
      } else {
        if (this.waiting && this.waiting !== this.patient) this.release(this.waiting);
        this.waiting = this.patient;
        this.patient = null;
        this.setCaption("Pasien menunggu di Agen Penerima", "data belum lengkap");
      }
    } else if (event.ok === false) {
      this.setCaption("Giliran gagal diproses", "");
    } else if (!event.exit && (event.path || []).length) {
      this.setCaption("Agen Penerima menjawab", "bukan data pasien, jadi tidak ada pasien yang berjalan");
    }
    clearTimeout(this.bubbleTimer);
    this.bubbleTimer = setTimeout(() => {
      this.overlay.hideBubble();
      this.redraw();
    }, BUBBLE_HIDE_MS);
    this.redraw();
  }

  setCaption(main, detail) {
    this.caption.replaceChildren(nt(el("strong", null, main)), detail ? ` · ${detail}` : "");
    this.caption.title = this.caption.textContent;
  }

  // Ulangi perjalanan: pasien giliran terakhir ditarik kembali, lalu giliran diputar dari awal.
  prepareReplay() {
    this.release(this.turnPatient);
    this.release(this.patient);
    this.restack();
    this.clearTurn();
    clearTimeout(this.bubbleTimer);
    this.overlay.hideBubble();
    this.redraw();
  }

  // Pasien Baru (dan mulai demo): adegan lama dibuang seluruhnya (geometri, material, renderer,
  // kanvas), lalu klinik kosong dibangun lagi. Tanpa WebGL (atau setelah konteks hilang): 2D.
  reset() {
    this.settleMotion();
    clearTimeout(this.bubbleTimer);
    this.observer.disconnect();
    this.scene.dispose();
    Object.assign(this, {
      patient: null, waiting: null, exiting: null, turnPatient: null, queue: [], patientLabel: "",
      loopCounts: {}, roomStates: {}, view: "all", walks: new Set(),
    });
    this.shownLoops.clear();
    this.build(this.lost ? null : this.three);
    this.rebuilds = (this.rebuilds || 0) + 1;
  }

  stats() {
    return {
      mode: this.mode, active: this.pool.filter((p) => p.active).length, queue: this.queue.length,
      waiting: Boolean(this.waiting), walking: this.walks.size, rendering: Boolean(this.raf), rebuilds: this.rebuilds || 0,
      overlay: this.stage.querySelectorAll(".clinic-overlay > *").length, canvases: this.root.querySelectorAll("canvas").length,
      ...this.scene.stats(),
    };
  }

  dispose() {
    this.settleMotion();
    this.observer.disconnect();
    this.scene.dispose();
    this.root.replaceChildren();
  }
}

// ---------- Three.js ----------
// Kamera perspektif miring (±40°), bisa diputar dan diperbesar dengan OrbitControls (vendor/three,
// lokal) yang dibatasi: tidak bisa ke bawah lantai, jarak dan geser dibatasi ke gedung.
// Ruangan model "cutaway": dinding belakang dan samping tinggi, dinding depan rendah dengan pintu
// dan kusen, lantai berwarna per agen, bayangan lembut dari satu lampu matahari, lampu dinding,
// dan satu lampu sorot yang pindah ke ruangan agen yang aktif. Petugas dan pasien figur low-poly
// (kaki, badan, lengan, kepala); pasien berjalan naik-turun dengan langkah kaki.

const FOV = 36;
const DEFAULT_POLAR = (48 * Math.PI) / 180;      // 42° di atas lantai
const DEFAULT_AZIMUTH = (-16 * Math.PI) / 180;
const MIN_POLAR = (14 * Math.PI) / 180;
const MAX_POLAR = (66 * Math.PI) / 180;          // tetap di atas lantai
const FRAME_PAD_Y = 150;                          // HUD (atas) + bilah keterangan (bawah), px

function shade(color, toward, amount, T) {
  return `#${new T.Color(color).lerp(new T.Color(toward), amount).getHexString()}`;
}

class Scene3D {
  constructor(THREE, Controls, stage, canvas, gl, clinic, controller) {
    const T = THREE;
    this.T = T;
    this.mode = "3d";
    this.clinic = clinic;
    this.controller = controller;
    this.stage = stage;
    this.canvas = canvas;
    this.disposed = false;
    stage.prepend(canvas);
    this.renderer = new T.WebGLRenderer({ canvas, context: gl, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;   // r188: PCF sudah lembut (PCFSoft dihapus)
    this.onLost = (event) => {
      event.preventDefault();
      if (!this.disposed) controller.useScene2D();
    };
    canvas.addEventListener("webglcontextlost", this.onLost);
    this.scene = new T.Scene();
    this.scene.background = new T.Color("#1B0D10");
    this.scene.fog = new T.Fog("#1B0D10", 2600, 4800);
    this.camera = new T.PerspectiveCamera(FOV, 1, 5, 8000);
    this.ox = clinic.building.x + clinic.building.w / 2;
    this.oy = (clinic.building.y + clinic.exit.y + clinic.exit.h) / 2;
    this.tmp = new T.Vector3();
    this.cw = 1;
    this.ch = 1;
    this.geo = {
      box: new T.BoxGeometry(1, 1, 1), cyl: new T.CylinderGeometry(1, 1, 1, 14), body: new T.CylinderGeometry(0.8, 1, 1, 7),
      ico: new T.IcosahedronGeometry(1, 0), disc: new T.CircleGeometry(1, 24), cone: new T.ConeGeometry(1, 1, 4),
      oct: new T.OctahedronGeometry(1), sphere: new T.SphereGeometry(1, 10, 8),
    };
    this.extraGeo = [];
    this.mats = new Map();
    this.extraMats = [];
    this.loopCore = this.keep(new T.MeshBasicMaterial({ color: "#FF9A2E" }));
    this.loopHalo = this.keep(new T.MeshBasicMaterial({ color: "#E8820E", transparent: true, opacity: 0.3, depthWrite: false }));
    this.lampMat = this.keep(new T.MeshBasicMaterial({ color: "#FFF1C9" }));
    this.markerMats = {
      HIGH: this.keep(new T.MeshLambertMaterial({ color: "#C62828", emissive: "#5A0A0E" })),
      UNCERTAIN: this.keep(new T.MeshLambertMaterial({ color: "#F2A900", emissive: "#4A3300" })),
      LOW: this.keep(new T.MeshLambertMaterial({ color: "#2E7D32", emissive: "#0E2A10" })),
      REVIEW: this.keep(new T.MeshLambertMaterial({ color: "#78909C", emissive: "#1E282D" })),
    };
    this.rooms = new Map();
    this.loops = new Map();
    this.pickables = [];
    this.current = null;
    this.rectNow = null;
    this.tween = null;
    this.build();
    this.controls = new Controls(this.camera, canvas);
    this.setupControls();
    this.bindPointer();
  }

  keep(material) {
    this.extraMats.push(material);
    return material;
  }

  mat(color, flat = false) {
    const key = `${color}${flat ? "-f" : ""}`;
    if (!this.mats.has(key)) this.mats.set(key, new this.T.MeshLambertMaterial({ color, flatShading: flat }));
    return this.mats.get(key);
  }

  world(x, y) {
    return [x - this.ox, y - this.oy];
  }

  mesh(geometry, material, shadow = true) {
    const mesh = new this.T.Mesh(geometry, material);
    mesh.castShadow = shadow;
    mesh.receiveShadow = true;
    return mesh;
  }

  // Balok dari pojok kiri-atas denah (x, y): lebar w, kedalaman d, tinggi h, mulai dari ketinggian z0.
  box(x, y, w, d, h, color, z0 = 0, material = null, shadow = true) {
    const mesh = this.mesh(this.geo.box, material || this.mat(color), shadow);
    const [wx, wz] = this.world(x + w / 2, y + d / 2);
    mesh.position.set(wx, z0 + h / 2, wz);
    mesh.scale.set(w, h, d);
    this.scene.add(mesh);
    return mesh;
  }

  cylinder(x, y, r, h, color, z0 = 0) {
    const mesh = this.mesh(this.geo.cyl, this.mat(color));
    const [wx, wz] = this.world(x, y);
    mesh.position.set(wx, z0 + h / 2, wz);
    mesh.scale.set(r, h, r);
    this.scene.add(mesh);
    return mesh;
  }

  plant(x, y) {
    this.cylinder(x, y, 7, 12, "#8D5B3A");
    const leaves = this.mesh(this.geo.ico, this.mat("#3F8E55", true));
    const [wx, wz] = this.world(x, y);
    leaves.position.set(wx, 24, wz);
    leaves.scale.set(12, 14, 12);
    this.scene.add(leaves);
  }

  // Figur low-poly: kaki, badan, lengan, kepala, rambut. Kaki dan lengan diayun saat berjalan.
  person(color, hair = "#3B2A22") {
    const T = this.T;
    const group = new T.Group();
    const part = (geometry, material, sx, sy, sz, x, y, z = 0, parent = group) => {
      const mesh = this.mesh(geometry, material);
      mesh.scale.set(sx, sy, sz);
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };
    const limb = (x, y, length, width, material) => {
      const pivot = new T.Group();
      pivot.position.set(x, y, 0);
      part(this.geo.box, material, width, length, width, 0, -length / 2, 0, pivot);
      group.add(pivot);
      return pivot;
    };
    const trousers = this.mat("#2F2B33", true);
    const skin = this.mat("#E9BE98", true);
    const legs = [limb(-2.4, 10, 10, 3.4, trousers), limb(2.4, 10, 10, 3.4, trousers)];
    part(this.geo.body, this.mat(color, true), 6.2, 13, 5, 0, 16.5);
    const arms = [limb(-7.4, 22, 11, 2.6, this.mat(color, true)), limb(7.4, 22, 11, 2.6, this.mat(color, true))];
    part(this.geo.ico, skin, 4.9, 5.3, 4.9, 0, 28.6);
    part(this.geo.ico, this.mat(hair, true), 5.1, 2.8, 5.1, 0, 31.6, -0.8);
    group.scale.setScalar(FIGURE_SCALE);
    group.userData = { legs, arms };
    return group;
  }

  build() {
    const T = this.T;
    const c = this.clinic;
    const b = c.building;
    const ex = c.exit;
    const cw = c.corridors.width;
    this.scene.add(new T.HemisphereLight("#FFF3EA", "#3A2427", 1.5));
    const sun = new T.DirectionalLight("#FFF8EE", 2.1);
    sun.position.set(-380, 820, 520);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -720, right: 720, top: 480, bottom: -480, near: 100, far: 2200 });
    sun.shadow.bias = -0.0006;
    sun.shadow.normalBias = 0.6;
    this.scene.add(sun);
    // Lampu sorot: pindah ke ruangan agen yang sedang bekerja.
    this.spot = new T.PointLight("#FFD9A8", 0, 340, 1.4);
    this.spot.position.set(0, 90, 0);
    this.scene.add(this.spot);
    // Halaman, lantai gedung, koridor.
    this.box(b.x - 70, b.y - 60, b.w + 140, ex.y + ex.h - b.y + 120, 2, "#2A171B", -2, null, false);
    this.box(b.x, b.y, b.w, b.h, 2, "#EFE5DC");
    for (const y of c.corridors.rows) this.box(b.x, y - cw / 2, b.w, cw, 2.4, "#DCCDC1");
    for (const x of c.corridors.cols) this.box(x - cw / 2, b.y, cw, b.h, 2.4, "#DCCDC1");
    // Dinding luar gedung: belakang tinggi, samping menurun, depan rendah dengan bukaan Pintu Keluar.
    const t = 6;
    const outer = "#D9C7BA";
    this.box(b.x - t, b.y - t, b.w + 2 * t, t, WALL_H + 6, outer);
    this.box(b.x - t, b.y, t, b.h * 0.55, WALL_H + 6, outer);
    this.box(b.x + b.w, b.y, t, b.h * 0.55, WALL_H + 6, outer);
    this.box(b.x - t, b.y + b.h * 0.55, t, b.h * 0.45, 14, outer);
    this.box(b.x + b.w, b.y + b.h * 0.55, t, b.h * 0.45, 14, outer);
    this.box(b.x, b.y + b.h, ex.door.x - 30 - b.x, t, 10, outer);
    this.box(ex.door.x + 30, b.y + b.h, b.x + b.w - ex.door.x - 30, t, 10, outer);
    // Ruang tunggu kosong di kiri bawah (dekorasi).
    this.plant(60, 262);
    this.plant(250, 352);
    this.box(70, 318, 96, 16, 10, "#8C6A4F");
    this.box(70, 330, 96, 4, 18, "#7A5B43", 10);
    for (const room of c.rooms) this.buildRoom(room);
    // Pintu Keluar: lantai, kusen merah, dan lampu.
    this.box(ex.x, ex.y, ex.w, ex.h, 2.2, "#F3DADA");
    this.box(ex.door.x - 30, ex.door.y - 4, 8, 8, 50, "#B71C1C");
    this.box(ex.door.x + 22, ex.door.y - 4, 8, 8, 50, "#B71C1C");
    this.box(ex.door.x - 30, ex.door.y - 4, 60, 8, 8, "#B71C1C", 50);
    this.box(ex.door.x - 10, ex.door.y - 5, 20, 2, 5, null, 52, this.lampMat, false);
    for (const room of c.rooms) {
      const figure = this.person(room.uniform);
      const [wx, wz] = this.world(room.staff.x, room.staff.y);
      figure.position.set(wx, 0, wz);
      this.scene.add(figure);
    }
    for (const [key, points] of Object.entries(this.controller.loopPoints)) this.buildLoop(key, points);
  }

  buildRoom(room) {
    const T = this.T;
    const { x, y, w, h } = room;
    const floorColor = shade(room.fill, room.accent, 0.22, T);
    const floor = this.box(x, y, w, h, 3, floorColor);
    floor.userData.node = room.node;
    this.pickables.push(floor);
    const glow = this.keep(new T.MeshBasicMaterial({ color: room.accent, transparent: true, opacity: 0, depthWrite: false }));
    this.box(x + 4, y + 4, w - 8, h - 8, 0.6, null, 3.05, glow, false);
    const t = 6;
    const wall = shade("#FFFFFF", room.accent, 0.06, T);
    const side = shade("#F4ECE6", room.accent, 0.05, T);
    // belakang: tinggi dengan pita warna agen dan lampu dinding
    this.box(x - t, y - t, w + 2 * t, t, WALL_H, wall);
    this.box(x - t, y - t - 0.5, w + 2 * t, t + 1, 5, room.accent, WALL_H);
    this.box(x + w / 2 - 14, y - 1, 28, 2, 6, null, WALL_H - 12, this.lampMat, false);
    // samping: tinggi di belakang, menurun ke depan
    for (const sx of [x - t, x + w]) {
      this.box(sx, y, t, h * 0.5, WALL_H, side);
      this.box(sx, y + h * 0.5, t, h * 0.5, 16, side);
    }
    // depan: rendah, dengan bukaan pintu dan kusen berwarna agen
    const gap = 48;
    const door = room.door.x;
    this.box(x - t, y + h - t / 2, door - gap / 2 - x + t, t, 10, side);
    this.box(door + gap / 2, y + h - t / 2, x + w + t - door - gap / 2, t, 10, side);
    this.box(door - gap / 2 - 5, y + h - t / 2 - 1, 5, t + 2, 44, room.accent);
    this.box(door + gap / 2, y + h - t / 2 - 1, 5, t + 2, 44, room.accent);
    this.box(door - gap / 2 - 5, y + h - t / 2 - 1, gap + 10, t + 2, 5, room.accent, 44);
    this.furniture(room);
    const [cx, cz] = this.world(x + w / 2, y + h / 2);
    this.rooms.set(room.node, { glow, state: "idle", center: new T.Vector3(cx, 92, cz) });
  }

  furniture(room) {
    const { x, y, h } = room;
    const s = room.staff;
    const desk = (color = "#A9784F") => {
      this.box(s.x - 38, s.y + 12, 76, 16, 15, color);
      this.box(s.x - 38, s.y + 12, 76, 16, 2, shade(color, "#FFFFFF", 0.25, this.T), 15);
    };
    switch (room.furniture) {
      case "lobby":
        this.box(x + 20, y + 30, 84, 14, 10, "#8C6A4F");
        this.box(x + 20, y + 42, 84, 4, 20, "#7A5B43", 10);
        this.box(x + 20, y + 84, 84, 14, 10, "#8C6A4F");
        this.box(x + 20, y + 96, 84, 4, 20, "#7A5B43", 10);
        this.plant(x + 230, y + 22);
        this.box(room.door.x - 24, y + h - 22, 48, 16, 0.6, "#E57373", 3, null, false);
        break;
      case "registration":
        desk();
        this.box(s.x - 10, s.y + 14, 20, 3, 12, "#263238", 17);
        this.box(x + 34, y + 30, 26, 18, 34, "#3D6890");
        this.box(x + 37, y + 29, 20, 1, 14, "#B3D4F5", 16);
        break;
      case "lab":
        desk("#C9D3DC");
        this.box(x + 18, y + 12, 104, 26, 18, "#DCE4EA");
        ["#E57373", "#64B5F6", "#81C784", "#FFD54F"].forEach((color, i) => this.cylinder(x + 34 + i * 22, y + 25, 3.5, 14, color, 18));
        break;
      case "server":
        for (let i = 0; i < 3; i += 1) {
          this.box(x + 16 + i * 32, y + 10, 26, 22, 56, "#1F2A30");
          for (let k = 0; k < 4; k += 1) this.box(x + 19 + i * 32, y + 32, 20, 1, 2.5, null, 10 + k * 11, this.keepMat("#4DD0E1"), false);
        }
        desk("#455A64");
        break;
      case "files":
        this.box(x + 16, y + 10, 34, 22, 44, "#C9B48D");
        this.box(x + 56, y + 10, 34, 22, 44, "#BFA57A");
        desk();
        this.box(s.x - 30, s.y + 14, 18, 12, 4, "#FFFFFF", 17);
        break;
      case "chart":
        this.box(x + 20, y - 1, 112, 3, 46, "#FFFFFF", 6);
        [["#6A4C93", 24], ["#F2A900", 32], ["#2E7D32", 16]].forEach(([color, height], i) => this.box(x + 38 + i * 28, y + 2, 16, 2, height, color, 12));
        desk();
        break;
      case "nurse":
        this.box(x + 20, y + 30, 56, 96, 14, "#E3E8EB");
        this.box(x + 28, y + 34, 40, 16, 5, "#FFFFFF", 14);
        this.cylinder(x + 98, y + 44, 1.6, 50, "#90A4AE");
        this.box(x + 89, y + 40, 18, 5, 13, "#263238", 44);
        this.box(x + 91, y + 39, 14, 1, 9, null, 46, this.keepMat("#7CFFB0"), false);
        desk();
        break;
      default:
        desk();
    }
  }

  // Material menyala (layar, lampu server) tanpa ikut pencahayaan.
  keepMat(color) {
    const key = `basic-${color}`;
    if (!this.mats.has(key)) this.mats.set(key, new this.T.MeshBasicMaterial({ color }));
    return this.mats.get(key);
  }

  buildLoop(key, points) {
    const T = this.T;
    const path = new T.CurvePath();
    for (let i = 1; i < points.length; i += 1) {
      const [ax, ay] = points[i - 1];
      const [bx, by] = points[i];
      if (ax === bx && ay === by) continue;
      const [x1, z1] = this.world(ax, ay);
      const [x2, z2] = this.world(bx, by);
      path.add(new T.LineCurve3(new T.Vector3(x1, 6, z1), new T.Vector3(x2, 6, z2)));
    }
    const segments = Math.max(16, points.length * 10);
    const halo = new T.TubeGeometry(path, segments, 7, 8, false);
    const core = new T.TubeGeometry(path, segments, 2.4, 6, false);
    this.extraGeo.push(halo, core);
    const group = new T.Group();
    group.add(new T.Mesh(halo, this.loopHalo), new T.Mesh(core, this.loopCore));
    group.visible = false;
    this.scene.add(group);
    this.loops.set(key, group);
  }

  createPatient() {
    const group = this.person(PATIENT_COLOR, "#4A3426");
    const marker = this.mesh(this.geo.cone, this.markerMats.REVIEW);
    marker.position.set(0, 44, 0);
    marker.visible = false;
    group.add(marker);
    group.visible = false;
    this.scene.add(group);
    return { group, marker, legs: group.userData.legs, arms: group.userData.arms };
  }

  showPatient(handle, on) {
    handle.group.visible = on;
  }

  // bob: tinggi lompatan langkah; phase: fase langkah (kaki dan lengan berayun berlawanan).
  placePatient(handle, x, y, angle, bob, phase) {
    const [wx, wz] = this.world(x, y);
    handle.group.position.set(wx, bob || 0, wz);
    if (angle !== null && angle !== undefined) handle.group.rotation.y = Math.PI / 2 - angle;
    const swing = phase === undefined || phase === null ? 0 : Math.sin(phase) * 0.62;
    handle.legs[0].rotation.x = swing;
    handle.legs[1].rotation.x = -swing;
    handle.arms[0].rotation.x = -swing * 0.8;
    handle.arms[1].rotation.x = swing * 0.8;
  }

  // Penanda kategori di atas kepala pasien yang sudah keluar: bentuk berbeda per kategori
  // (▲ HIGH, ◆ UNCERTAIN, ▼ LOW, ■ REVIEW), tidak hanya warna.
  setMarker(handle, category) {
    const marker = handle.marker;
    if (!category) {
      marker.visible = false;
      return;
    }
    marker.visible = true;
    marker.material = this.markerMats[category] || this.markerMats.REVIEW;
    marker.rotation.set(0, Math.PI / 4, 0);
    if (category === "UNCERTAIN") {
      marker.geometry = this.geo.oct;
      marker.scale.set(5, 6.5, 5);
    } else if (category === "REVIEW") {
      marker.geometry = this.geo.box;
      marker.scale.set(7, 7, 7);
    } else {
      marker.geometry = this.geo.cone;
      marker.scale.set(6.5, 9, 6.5);
      if (category === "LOW") marker.rotation.set(Math.PI, Math.PI / 4, 0);
    }
  }

  setRoom(node, state) {
    const room = this.rooms.get(node);
    if (!room) return;
    room.state = state;
    room.glow.opacity = state === "done" ? 0.14 : state === "active" ? 0.3 : 0;
    if (state === "active") {
      this.spot.position.copy(room.center);
      this.spot.color.set(shade("#FFE2B8", this.clinic.rooms.find((r) => r.node === node).accent, 0.25, this.T));
      this.spot.intensity = 900;
    } else if (![...this.rooms.values()].some((r) => r.state === "active")) {
      this.spot.intensity = 0;
    }
  }

  showLoop(key) {
    const loop = this.loops.get(key);
    if (loop) loop.visible = true;
  }

  clearLoops() {
    for (const loop of this.loops.values()) loop.visible = false;
  }

  // ---------- kamera ----------

  setupControls() {
    const controls = this.controls;
    Object.assign(controls, {
      enableDamping: true, dampingFactor: 0.14, minPolarAngle: MIN_POLAR, maxPolarAngle: MAX_POLAR,
      minDistance: 260, maxDistance: 3000, screenSpacePanning: false, zoomSpeed: 0.9, rotateSpeed: 0.7, panSpeed: 0.8,
    });
    const b = this.clinic.building;
    const [x0, z0] = this.world(b.x, b.y);
    const [x1, z1] = this.world(b.x + b.w, this.clinic.exit.y + this.clinic.exit.h);
    this.bounds = { x0, z0, x1, z1 };
    controls.addEventListener("start", () => {
      this.tween = null;
      this.controller.kick();
    });
    controls.addEventListener("change", () => {
      const target = controls.target;
      target.x = Math.min(this.bounds.x1, Math.max(this.bounds.x0, target.x));
      target.z = Math.min(this.bounds.z1, Math.max(this.bounds.z0, target.z));
      target.y = 0;
      this.controller.kick();
    });
    this.defaultAngles = { polar: DEFAULT_POLAR, azimuth: DEFAULT_AZIMUTH };
  }

  // Target dan jarak kamera agar persegi denah rect (dengan tinggi dinding) muat di layar.
  fitView(rect, angles) {
    const T = this.T;
    const [cx, cz] = this.world((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2);
    const target = new T.Vector3(cx, 0, cz);
    const polar = angles ? angles.polar : this.controls.getPolarAngle();
    const azimuth = angles ? angles.azimuth : this.controls.getAzimuthalAngle();
    // Ukuran denah setelah diputar azimut, lalu dimiringkan polar; HUD di atas dan bilah di bawah
    // menutupi sebagian layar, jadi tinggi yang dipakai dikurangi.
    const half = Math.tan((FOV * Math.PI) / 360);
    const usableH = Math.max(120, this.ch - FRAME_PAD_Y);
    const aspect = (this.cw - 24) / usableH;
    const w = rect.x1 - rect.x0;
    const d = rect.y1 - rect.y0;
    const cos = Math.abs(Math.cos(azimuth));
    const sin = Math.abs(Math.sin(azimuth));
    const width = w * cos + d * sin;
    const depth = (d * cos + w * sin) * Math.cos(polar) + WALL_H * Math.sin(polar);
    const distance = Math.max(depth / 2 / half, width / 2 / (half * aspect)) * 1.06 + WALL_H;
    return { target, distance: distance * (this.ch / usableH), polar, azimuth };
  }

  apply(view) {
    const offset = new this.T.Vector3().setFromSphericalCoords(view.distance, view.polar, view.azimuth);
    this.controls.target.copy(view.target);
    this.camera.position.copy(view.target).add(offset);
    this.camera.lookAt(view.target);
    this.controls.update();
    this.current = view;
  }

  currentView() {
    return {
      target: this.controls.target.clone(), distance: this.camera.position.distanceTo(this.controls.target),
      polar: this.controls.getPolarAngle(), azimuth: this.controls.getAzimuthalAngle(),
    };
  }

  // rect "all" dan tombol Lihat semua ruangan: sudut awal dipulihkan.
  focus(rect, animate, resetAngles = false) {
    this.rectNow = rect;
    const to = this.fitView(rect, resetAngles || !this.current ? this.defaultAngles : null);
    if (!animate || !this.current) {
      this.tween = null;
      this.apply(to);
      return;
    }
    this.tween = { from: this.currentView(), to, t: 0, duration: 0.7 };
  }

  refit() {
    if (!this.rectNow) return;
    this.tween = null;
    this.apply(this.fitView(this.rectNow, this.current ? null : this.defaultAngles));
  }

  finishTweens() {
    if (this.tween) {
      this.apply(this.tween.to);
      this.tween = null;
    }
  }

  tick(dt, now, reduced) {
    let more = false;
    if (!reduced) {
      for (const room of this.rooms.values()) {
        if (room.state === "active") {
          room.glow.opacity = 0.2 + 0.16 * Math.sin(now / 170);
          this.spot.intensity = 760 + 240 * Math.sin(now / 170);
          more = true;
        }
      }
    }
    if (this.tween) {
      const tw = this.tween;
      tw.t += dt;
      const k = ease(Math.min(1, tw.t / tw.duration));
      const mix = (a, b) => a + (b - a) * k;
      if (k >= 1) {
        this.apply(tw.to);
        this.tween = null;
      } else {
        this.apply({
          target: tw.from.target.clone().lerp(tw.to.target, k), distance: mix(tw.from.distance, tw.to.distance),
          polar: mix(tw.from.polar, tw.to.polar), azimuth: mix(tw.from.azimuth, tw.to.azimuth),
        });
        more = true;
      }
    } else if (this.controls.update()) {
      more = true;   // redaman putaran/zoom masih berjalan
    }
    return more;
  }

  resize() {
    const width = this.stage.clientWidth;
    const height = this.stage.clientHeight;
    if (!width || !height || (width === this.cw && height === this.ch)) return false;
    this.cw = width;
    this.ch = height;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    return true;
  }

  render() {
    if (this.stage.clientWidth) this.renderer.render(this.scene, this.camera);
  }

  project(x, y, h) {
    const [wx, wz] = this.world(x, y);
    const v = this.tmp.set(wx, h, wz).project(this.camera);
    if (v.z > 1) return { x: -9999, y: -9999 };   // di belakang kamera
    return { x: ((v.x + 1) / 2) * this.cw, y: ((1 - v.y) / 2) * this.ch };
  }

  bindPointer() {
    const ray = new this.T.Raycaster();
    const ndc = new this.T.Vector2();
    let down = null;
    this.onDown = (event) => {
      down = [event.clientX, event.clientY];
    };
    this.onUp = (event) => {
      if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 6) return;
      down = null;
      const box = this.canvas.getBoundingClientRect();
      ndc.set(((event.clientX - box.left) / box.width) * 2 - 1, -((event.clientY - box.top) / box.height) * 2 + 1);
      ray.setFromCamera(ndc, this.camera);
      const hit = ray.intersectObjects(this.pickables, false)[0];
      if (hit) this.controller.focus(hit.object.userData.node);
    };
    this.canvas.addEventListener("pointerdown", this.onDown);
    this.canvas.addEventListener("pointerup", this.onUp);
  }

  stats() {
    const info = this.renderer.info;
    return {
      geometries: info.memory.geometries, textures: info.memory.textures, calls: info.render.calls,
      triangles: info.render.triangles, programs: (info.programs || []).length,
    };
  }

  // Pasien Baru dan konteks hilang: semua sumber daya GPU dilepas, kanvas dibuang.
  dispose() {
    this.disposed = true;
    this.controls.dispose();
    this.canvas.removeEventListener("pointerdown", this.onDown);
    this.canvas.removeEventListener("pointerup", this.onUp);
    for (const geometry of [...Object.values(this.geo), ...this.extraGeo]) geometry.dispose();
    for (const material of [...this.mats.values(), ...this.extraMats]) material.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    this.canvas.remove();
    this.scene.clear();
  }
}
