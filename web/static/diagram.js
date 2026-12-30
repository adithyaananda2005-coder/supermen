// Tab Diagram: graph 6 agen sebagai SVG. Edge bersyarat abu putus-putus, 3 loop oranye.
// Setiap kotak menampilkan status (menunggu, aktif bercahaya, selesai), durasi nyata dari
// server (ms), dan putaran. Digerakkan event SSE yang sama dengan chat; "Ulangi perjalanan"
// memutar ulang event giliran terakhir tanpa memanggil server.
import { el, nt, svg } from "./ui.js";

const VIEW = { w: 1000, h: 410 };
const AGENT_BOX = { w: 190, h: 100 };
const END_BOX = { w: 120, h: 56 };
const COL = [75, 368, 621, 874];
const ROW = [110, 300];
// Tata letak berliku seperti denah klinik: baris atas kiri->kanan, baris bawah kanan->kiri.
const SLOTS = {
  __start__: [0, 0], penerima: [1, 0], data: [2, 0], prediksi: [3, 0],
  triase: [3, 1], evaluasi: [2, 1], laporan: [1, 1], __end__: [0, 1],
};
const ENDS = {
  __start__: { label: "Mulai", sub: "pesan pengguna" },
  __end__: { label: "Selesai", sub: "balasan" },
};
const USER = "pengguna";
const MAX_FUNCTIONS_CHARS = 22;   // muat di kotak; urutan lengkap ada di tooltip

function box(name) {
  const [col, row] = SLOTS[name] || [0, 0];
  const size = name in ENDS ? END_BOX : AGENT_BOX;
  const cx = COL[col];
  const cy = ROW[row];
  return {
    cx, cy, w: size.w, h: size.h,
    l: cx - size.w / 2, r: cx + size.w / 2, t: cy - size.h / 2, b: cy + size.h / 2,
  };
}

function selfLoop(node, side) {
  const s = side === "top" ? -1 : 1;
  const y = side === "top" ? node.t : node.b;
  return {
    d: `M${node.cx - 44},${y} C${node.cx - 44},${y + s * 52} ${node.cx + 44},${y + s * 52} ${node.cx + 44},${y}`,
    label: [node.cx, y + s * 39],
  };
}

// Jalur edge dalam koordinat viewBox, dan titik label.
function edgeShape(from, to) {
  const a = box(from);
  const b = box(to);
  const special = {
    "penerima>penerima": () => selfLoop(a, "top"),
    "laporan>laporan": () => selfLoop(a, "bottom"),
    "evaluasi>triase": () => ({
      d: `M${a.cx + 40},${a.b} C${a.cx + 40},${a.b + 58} ${b.cx - 40},${b.b + 58} ${b.cx - 40},${b.b}`,
      label: [(a.cx + b.cx) / 2, a.b + 44],
    }),
    "penerima>__end__": () => {
      const x = a.l + 28;
      const mid = (a.b + box("laporan").t) / 2;
      return { d: `M${x},${a.b} V${mid} H${b.cx} V${b.t}`, label: [(x + b.cx) / 2, mid - 9] };
    },
    "penerima>laporan": () => {
      const x = a.cx + 30;
      return { d: `M${x},${a.b} V${b.t}`, label: [x + 9, (a.b + b.t) / 2 + 4], anchor: "start" };
    },
  };
  const key = `${from}>${to}`;
  if (special[key]) return special[key]();
  if (a.cy === b.cy) {
    const right = b.cx > a.cx;
    const x1 = right ? a.r : a.l;
    const x2 = right ? b.l : b.r;
    return { d: `M${x1},${a.cy} H${x2}`, label: [(x1 + x2) / 2, a.cy - 10] };
  }
  if (a.cx === b.cx) {
    const down = b.cy > a.cy;
    return { d: `M${a.cx},${down ? a.b : a.t} V${down ? b.t : b.b}`, label: [a.cx + 9, (a.cy + b.cy) / 2 + 4], anchor: "start" };
  }
  return { d: `M${a.cx},${a.cy} L${b.cx},${b.cy}`, label: [(a.cx + b.cx) / 2, (a.cy + b.cy) / 2] };
}

function shorten(text, max) {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export class Diagram {
  // prefix: awalan id penanda panah, unik per diagram (halaman Klinik 3D dan Alur 6 Agen).
  constructor(root, flow, prefix = "dg") {
    this.root = root;
    this.prefix = prefix;
    this.agents = Object.fromEntries(flow.agents.map((a) => [a.name, a]));
    this.loops = Object.fromEntries(flow.loops.map((l) => [`${l.from}>${l.to}`, l]));
    this.nodes = new Map();
    this.edges = new Map();
    this.build(flow);
    this.reset();
  }

  build(flow) {
    const defs = svg("defs", null, ["idle", "taken", "loop", "active"].map((kind) => svg("marker", {
      id: `${this.prefix}-arrow-${kind}`, viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7",
      orient: "auto-start-reverse",
    }, svg("path", { d: "M0,0 L10,5 L0,10 z", class: `dg-arrow dg-arrow-${kind}` }))));
    const edgeLayer = svg("g", { class: "dg-edges" });
    const labelLayer = svg("g", { class: "dg-labels" });
    for (const edge of flow.edges) {
      const shape = edgeShape(edge.from, edge.to);
      const kind = edge.loop ? "loop" : "idle";
      const path = svg("path", { d: shape.d, "marker-end": `url(#${this.prefix}-arrow-${kind})` });
      const g = svg("g", { class: `dg-edge${edge.conditional ? " cond" : ""}${edge.loop ? " loop" : ""}` }, path);
      edgeLayer.append(g);
      let label = null;
      if (edge.label) {
        label = svg("text", {
          x: shape.label[0], y: shape.label[1], "text-anchor": shape.anchor || "middle",
          class: `dg-label${edge.loop ? " loop" : ""}`,
        }, this.edgeText(edge, 0));
        labelLayer.append(label);
      }
      this.edges.set(`${edge.from}>${edge.to}`, { g, path, label, edge, kind });
    }
    const nodeLayer = svg("g", { class: "dg-nodes" });
    for (const name of Object.keys(SLOTS)) {
      const agent = this.agents[name];
      if (!agent && !(name in ENDS)) continue;
      nodeLayer.append(this.buildNode(name, agent));
    }
    this.svg = svg("svg", {
      class: "dg-svg", viewBox: `0 0 ${VIEW.w} ${VIEW.h}`, preserveAspectRatio: "xMidYMid meet",
      role: "img", "aria-label": "Diagram alur 6 agen Supermen dengan 3 loop",
    }, defs, edgeLayer, nodeLayer, labelLayer);
    this.caption = el("p", { class: "dg-now", "aria-live": "polite" });
    const legend = el("p", { class: "dg-legend", "aria-hidden": "true" },
      el("span", { class: "lg lg-main" }, "alur utama"), el("span", { class: "lg lg-cond" }, "bersyarat"),
      el("span", { class: "lg lg-loop" }, "loop"), el("span", { class: "lg lg-active" }, "sedang dilalui"));
    this.root.replaceChildren(el("div", { class: "diagram" }, this.svg, el("div", { class: "dg-caption" }, this.caption, legend)));
  }

  buildNode(name, agent) {
    const b = box(name);
    const g = svg("g", { class: `dg-node${agent ? "" : " dg-end"}`, dataset: { node: name } });
    g.append(svg("rect", { x: b.l, y: b.t, width: b.w, height: b.h, rx: agent ? 14 : 28, class: "dg-box" }));
    if (!agent) {
      const info = ENDS[name];
      g.append(svg("text", { x: b.cx, y: b.cy - 2, "text-anchor": "middle", class: "dg-end-label" }, info.label),
        svg("text", { x: b.cx, y: b.cy + 17, "text-anchor": "middle", class: "dg-end-sub" }, info.sub));
      this.nodes.set(name, { g });
      return g;
    }
    g.style.setProperty("--a-fill", agent.colors.fill);
    g.style.setProperty("--a-border", agent.colors.border);
    g.style.setProperty("--a-text", agent.colors.text);
    const title = svg("text", { x: b.l + 14, y: b.t + 28, class: "dg-title" }, agent.label);
    nt(title);
    const status = svg("text", { x: b.l + 14, y: b.t + 54, class: "dg-status" });
    const fns = svg("text", { x: b.l + 14, y: b.t + 80, class: "dg-fns" });
    nt(fns);
    const badge = svg("g", { class: "dg-badge", visibility: "hidden" },
      svg("rect", { x: b.r - 64, y: b.t - 13, width: 70, height: 26, rx: 13 }),
      svg("text", { x: b.r - 29, y: b.t + 5, "text-anchor": "middle" }));
    g.append(svg("title", null, `${agent.label} (${agent.role}): ${agent.task} Pemilik: ${agent.owner}.`),
      title, status, fns, badge);
    this.nodes.set(name, { g, status, fns, badge, badgeText: badge.querySelector("text") });
    return g;
  }

  edgeText(edge, round) {
    if (!edge.loop) return edge.label;
    const loop = this.loops[`${edge.from}>${edge.to}`];
    return round ? `↺ putaran ${round} · ${edge.label}` : `↺ ${edge.label} (maks ${loop ? loop.max : "-"})`;
  }

  // ---------- status ----------

  reset() {
    this.visits = {};
    this.durations = {};
    this.functions = {};
    this.activeEdge = null;
    this.lastAgent = null;
    for (const node of this.nodes.values()) {
      node.g.classList.remove("active", "done");
      if (node.status) {
        node.status.textContent = "menunggu";
        node.fns.textContent = "";
        node.badge.setAttribute("visibility", "hidden");
      }
    }
    for (const entry of this.edges.values()) {
      entry.count = 0;
      this.setEdge(entry, null);
      if (entry.label) entry.label.textContent = this.edgeText(entry.edge, 0);
    }
    this.caption.textContent = "Kirim data pasien untuk melihat alur 6 agen.";
    this.caption.title = "";
  }

  prepareReplay() {
    this.reset();
  }

  setEdge(entry, state) {
    entry.g.classList.toggle("taken", state === "taken");
    entry.g.classList.toggle("active", state === "active");
    // Loop selalu oranye (juga saat dilalui); edge lain merah saat aktif, gelap setelah dilalui.
    const kind = entry.edge.loop ? "loop" : state === "active" ? "active" : state === "taken" ? "taken" : "idle";
    entry.path.setAttribute("marker-end", `url(#${this.prefix}-arrow-${kind})`);
  }

  edge(from, to) {
    return this.edges.get(`${from === USER ? "__start__" : from}>${to}`) || null;
  }

  handle(event, ctx) {
    switch (event.type) {
      case "agent_start": this.onStart(event); break;
      case "agent_message":
        this.caption.replaceChildren(nt(el("strong", null, `Langkah ${event.step} · ${event.sender_label} → ${event.receiver_label}`)),
          `: ${event.text}`);
        this.caption.title = this.caption.textContent;
        break;
      case "agent_end": this.onEnd(event); break;
      case "done": this.onDone(event, ctx); break;
      default: break;
    }
    return null;
  }

  onStart(event) {
    if (event.step === 1) {
      this.reset();
      const start = this.nodes.get("__start__");
      if (start) start.g.classList.add("done");
    }
    const name = event.agent;
    const node = this.nodes.get(name);
    if (this.activeEdge) this.setEdge(this.activeEdge, "taken");
    const entry = this.edge(event.from, name);
    if (entry) {
      this.setEdge(entry, "active");
      // Putaran = berapa kali edge loop ini dilalui dalam giliran ini. (Penghitung di State
      // naik di langkah yang berbeda per loop, jadi round di agent_start tidak dipakai di sini.)
      if (entry.edge.loop) {
        entry.count += 1;
        if (entry.label) entry.label.textContent = this.edgeText(entry.edge, entry.count);
      }
    }
    this.activeEdge = entry;
    this.visits[name] = (this.visits[name] || 0) + 1;
    if (node) {
      node.g.classList.remove("done");
      node.g.classList.add("active");
      node.status.textContent = `langkah ${event.step} · bekerja…`;
      const again = this.visits[name] - 1;
      if (again > 0) {
        node.badge.setAttribute("visibility", "visible");
        node.badgeText.textContent = `↺ ${again}`;
      }
    }
  }

  onEnd(event) {
    const name = event.agent;
    const node = this.nodes.get(name);
    if (this.activeEdge) this.setEdge(this.activeEdge, "taken");
    this.activeEdge = null;
    this.lastAgent = event;
    this.durations[name] = (this.durations[name] || 0) + (event.duration_ms || 0);
    this.functions[name] = [...(this.functions[name] || []), ...(event.functions || [])];
    if (!node) return;
    node.g.classList.remove("active");
    node.g.classList.add("done");
    const visits = this.visits[name] || 1;
    node.status.textContent = `selesai${visits > 1 ? ` ${visits}×` : ""} · ${this.durations[name]} ms`;
    const unique = [...new Set(this.functions[name])].join(" · ");
    node.fns.replaceChildren(shorten(unique, MAX_FUNCTIONS_CHARS), svg("title", null, this.functions[name].join(" → ")));
  }

  onDone(event) {
    if (event.ok === false) this.settle(event.stopped ? "dihentikan" : "gagal");
    if (!event.path || !event.path.length) return;
    const last = this.lastAgent;
    if (last && last.next === "__end__") {
      const entry = this.edge(last.agent, "__end__");
      if (entry) this.setEdge(entry, "taken");
      const end = this.nodes.get("__end__");
      if (end) end.g.classList.add("done");
    }
    const labels = event.path.map((name) => (this.agents[name] ? this.agents[name].label.replace("Agen ", "") : name));
    this.caption.replaceChildren(nt(el("strong", null, "Selesai")),
      `: ${labels.join(" → ")} · ${event.duration_ms} ms di server${event.ok === false ? " (gagal)" : ""}`);
    this.caption.title = this.caption.textContent;
  }

  // Giliran berhenti di tengah: agen yang sedang bekerja ditandai berhenti, edge aktif jadi dilalui.
  settle(word) {
    if (this.activeEdge) this.setEdge(this.activeEdge, "taken");
    this.activeEdge = null;
    for (const node of this.nodes.values()) {
      if (!node.g.classList.contains("active")) continue;
      node.g.classList.remove("active");
      node.g.classList.add("done");
      if (node.status) node.status.textContent = word;
    }
    if (word === "dihentikan") {
      this.caption.replaceChildren(nt(el("strong", null, "Dihentikan")), ": demo otomatis dihentikan sebelum giliran selesai.");
      this.caption.title = this.caption.textContent;
    }
  }

  setVisible() {}
}
