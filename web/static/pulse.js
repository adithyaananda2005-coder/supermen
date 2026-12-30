// Jalur Detak 6 Agen (strip atas halaman Konsultasi): 6 titik agen disambung garis EKG.
// Titik berdenyut saat agennya bekerja, durasi kerja tiap agen (ms dari server) tampil di atas
// titik, dan panah lengkung oranye menyala saat loop dilalui: Penerima ↺ (perbaikan data),
// Triase ⇄ Evaluasi (uji ulang simulasi), Laporan ↺ (revisi laporan), dengan jumlah putarannya.
// Digerakkan event SSE yang sama dengan chat (dan "Ulangi perjalanan").
import { el, nt, svg } from "./ui.js";

export const ORDER = ["penerima", "data", "prediksi", "triase", "evaluasi", "laporan"];
const X0 = 86;
const DX = 166;
const Y = 54;
const NODE_R = 15;

function seconds(ms) {
  return `${(ms / 1000).toFixed(1).replace(".", ",")} s`;
}

export class PulseStrip {
  constructor(root, flow) {
    this.root = root;
    this.agents = Object.fromEntries(flow.agents.map((agent) => [agent.name, agent]));
    this.loopNames = Object.fromEntries(flow.loops.map((loop) => [`${loop.from}>${loop.to}`, loop.name]));
    this.nodes = new Map();
    this.links = new Map();
    this.loops = new Map();
    this.build();
    this.reset();
  }

  x(name) {
    return X0 + DX * ORDER.indexOf(name);
  }

  build() {
    const defs = svg("defs", null, svg("marker", {
      id: "pl-arrow", viewBox: "0 0 10 10", refX: "8", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse",
    }, svg("path", { d: "M0,0 L10,5 L0,10 z", class: "pl-arrow" })));
    const links = [];
    for (let i = 1; i < ORDER.length; i += 1) {
      const a = this.x(ORDER[i - 1]) + NODE_R + 4;
      const b = this.x(ORDER[i]) - NODE_R - 4;
      const m = (a + b) / 2;
      const d = `M${a} ${Y} H${m - 16} l5 -15 l6 27 l5 -12 H${b}`;
      const path = svg("path", { class: "pl-link", d });
      this.links.set(`${ORDER[i - 1]}>${ORDER[i]}`, path);
      links.push(path);
    }
    const loopShape = {
      "penerima>penerima": [this.selfLoop(this.x("penerima")), this.x("penerima"), 10],
      "evaluasi>triase": [`M${this.x("evaluasi") - 10} ${Y - NODE_R - 2} Q${(this.x("evaluasi") + this.x("triase")) / 2} ${Y - 58} ${this.x("triase") + 10} ${Y - NODE_R - 2}`,
        (this.x("evaluasi") + this.x("triase")) / 2, 12],
      "laporan>laporan": [this.selfLoop(this.x("laporan")), this.x("laporan"), 10],
    };
    const loops = Object.entries(loopShape).map(([key, [d, tx, ty]]) => {
      const path = svg("path", { class: "pl-loop", d, "marker-end": "url(#pl-arrow)" });
      const label = svg("text", { class: "pl-loop-text", x: tx, y: ty, "text-anchor": "middle" });
      const group = svg("g", { class: "pl-loop-group" }, svg("title", null, this.loopNames[key] || "loop"), path, label);
      this.loops.set(key, { group, label, count: 0 });
      return group;
    });
    const nodes = ORDER.filter((name) => this.agents[name]).map((name) => {
      const agent = this.agents[name];
      const x = this.x(name);
      const ring = svg("circle", { class: "pl-ring", cx: x, cy: Y, r: NODE_R });
      const dot = svg("circle", { class: "pl-dot", cx: x, cy: Y, r: NODE_R });
      const time = svg("text", { class: "pl-time", x, y: Y - NODE_R - 8, "text-anchor": "middle" });
      const label = svg("text", { class: "pl-label", x, y: Y + NODE_R + 18, "text-anchor": "middle" }, agent.label.replace(/^Agen /, ""));
      const group = svg("g", { class: "pl-node", vars: { "--pl-color": agent.colors.border } },
        svg("title", null, `${agent.label}: ${agent.task}`), ring, dot, svg("text", { class: "pl-num", x, y: Y + 4, "text-anchor": "middle" }, String(ORDER.indexOf(name) + 1)), time, label);
      this.nodes.set(name, { group, time, ms: 0 });
      return group;
    });
    this.now = el("p", { class: "pulse-now", "aria-live": "polite" });
    const chart = nt(svg("svg", { class: "pulse-svg", viewBox: "0 0 1000 96", role: "img", "aria-label": "Jalur 6 agen: Penerima, Data, Prediksi, Triase, Evaluasi, Laporan" },
      defs, ...links, ...loops, ...nodes));
    this.root.replaceChildren(chart, this.now);
  }

  selfLoop(x) {
    const top = Y - NODE_R - 2;
    return `M${x - 9} ${top} C${x - 30} ${Y - 62} ${x + 30} ${Y - 62} ${x + 9} ${top}`;
  }

  handle(event) {
    switch (event.type) {
      case "agent_start": this.onStart(event); break;
      case "agent_end": this.onEnd(event); break;
      case "done": this.onDone(event); break;
      default: break;
    }
    return null;
  }

  setNode(name, state) {
    const node = this.nodes.get(name);
    if (!node) return;
    node.group.classList.remove("active", "done");
    if (state) node.group.classList.add(state);
  }

  onStart(event) {
    if (event.step === 1) this.clearTurn();
    for (const [name, node] of this.nodes) if (node.group.classList.contains("active") && name !== event.agent) this.setNode(name, "done");
    this.setNode(event.agent, "active");
    const key = `${event.from}>${event.agent}`;
    if (event.back_edge && this.loops.has(key)) {
      const loop = this.loops.get(key);
      loop.count += 1;
      loop.label.textContent = `↺ ${loop.count}`;
      loop.group.classList.add("on");
    } else if (this.links.has(key)) {
      this.links.get(key).classList.add("taken");
    }
    this.now.replaceChildren(nt(el("strong", null, `Langkah ${event.step} · ${event.label}`)),
      event.back_edge && event.loop ? ` · ↺ ${event.loop}` : "");
  }

  onEnd(event) {
    const node = this.nodes.get(event.agent);
    if (!node) return;
    node.ms += event.duration_ms || 0;
    node.time.textContent = seconds(node.ms);
    this.setNode(event.agent, "done");
  }

  onDone(event) {
    for (const [name, node] of this.nodes) if (node.group.classList.contains("active")) this.setNode(name, "done");
    if (event.stopped) this.now.replaceChildren(nt(el("strong", null, "Dihentikan")), " · demo dihentikan sebelum giliran selesai");
    else if (event.ok === false) this.now.replaceChildren(nt(el("strong", null, "Gagal")), " · giliran tidak selesai");
    else if ((event.path || []).length) {
      const total = [...this.nodes.values()].reduce((sum, node) => sum + node.ms, 0);
      this.now.replaceChildren(nt(el("strong", null, event.exit ? "Selesai" : "Menunggu")),
        ` · ${event.path.length} langkah · ${seconds(total)}`);
    }
  }

  clearTurn() {
    for (const [name, node] of this.nodes) {
      node.ms = 0;
      node.time.textContent = "";
      this.setNode(name, null);
    }
    for (const link of this.links.values()) link.classList.remove("taken");
    for (const loop of this.loops.values()) {
      loop.count = 0;
      loop.label.textContent = "";
      loop.group.classList.remove("on");
    }
  }

  prepareReplay() {
    this.clearTurn();
  }

  reset() {
    this.clearTurn();
    this.now.replaceChildren("Kirim data pasien: titik agen berdenyut saat bekerja.");
  }
}
