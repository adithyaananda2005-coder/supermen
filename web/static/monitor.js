// Monitor Pasien (halaman Konsultasi): panel gelap bergaya monitor bedside.
// - 6 angka vital besar (fraksi ejeksi, kreatinin, natrium, CPK, trombosit, umur) dan 5 indikator
//   ya/tidak (anemia, diabetes, hipertensi, merokok, jenis kelamin), masing-masing dengan agen
//   yang mengisinya. Nilai kosong yang diimputasi Agen Data ditandai "diimputasi".
// - Meteran risiko setengah lingkaran 0-100% dengan zona ambang triase (30% dan 60%), badge
//   kategori, keyakinan, putaran loop, validasi, rekomendasi, dan laporan.
// Semua isi berasal dari event card_update server (State graph): teks angka apa adanya, jarum dari
// probabilitas Random Forest yang dikirim server. Browser tidak menghitung risiko.
import { categoryBadge, el, nt, svg } from "./ui.js";

const EMPTY = "-";
const VITALS = ["ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase", "platelets", "age"];
const FLAGS = ["anaemia", "diabetes", "high_blood_pressure", "smoking", "sex"];
const STATUS = [["data_pasien", "Data pasien"], ["validasi", "Validasi"], ["rekomendasi", "Rekomendasi"], ["laporan", "Laporan"]];
// Meteran: pusat (100, 100), jari-jari 78; 0% di kiri, 100% di kanan.
const CX = 100;
const CY = 100;
const R = 78;

function point(p, r = R) {
  const angle = Math.PI * (1 - p);
  return [CX + r * Math.cos(angle), CY - r * Math.sin(angle)];
}

function arc(p0, p1, r = R) {
  const [x0, y0] = point(p0, r);
  const [x1, y1] = point(p1, r);
  return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

export class PatientMonitor {
  constructor(root, { features, thresholds, categories, header }) {
    this.root = root;
    this.header = header;
    this.features = Object.fromEntries(features.map((f) => [f.name, f]));
    this.categoryLabels = Object.fromEntries(categories.map((c) => [c.name, c.label]));
    this.thresholds = thresholds;
    this.cells = new Map();
    this.rows = new Map();
    this.build();
    this.reset();
  }

  build() {
    const ekg = svg("svg", { class: "mon-ekg-svg", viewBox: "0 0 400 40", preserveAspectRatio: "none", "aria-hidden": "true", focusable: "false" },
      svg("polyline", { class: "mon-ekg-line", points: this.ekgPoints() }));
    this.ekgWrap = el("div", { class: "mon-ekg" }, ekg);

    const tiles = VITALS.map((name) => {
      const f = this.features[name];
      const value = el("span", { class: "mv-value" }, EMPTY);
      const unit = el("span", { class: "mv-unit" }, f.unit || "");
      const by = el("span", { class: "mv-by" });
      const tile = el("div", { class: "mv", dataset: { feature: name } }, nt(el("span", { class: "mv-label" }, f.label)), el("span", { class: "mv-line" }, value, unit), by);
      this.cells.set(name, { tile, value, unit, by });
      return tile;
    });
    const flags = FLAGS.map((name) => {
      const value = el("span", { class: "mf-value" }, EMPTY);
      const by = el("span", { class: "mf-by" });
      const flag = el("div", { class: "mf", dataset: { feature: name } }, el("span", { class: "mf-dot", "aria-hidden": "true" }),
        nt(el("span", { class: "mf-label" }, this.features[name].label)), value, by);
      this.cells.set(name, { tile: flag, value, by });
      return flag;
    });

    // meteran risiko
    const [low, high] = this.thresholds;
    const zones = [["z-low", 0, low], ["z-unc", low, high], ["z-high", high, 1]]
      .map(([cls, a, b]) => svg("path", { class: `mg-zone ${cls}`, d: arc(a, b) }));
    const ticks = [low, high].map((p) => {
      const [x0, y0] = point(p, R - 12);
      const [x1, y1] = point(p, R + 12);
      const [tx, ty] = point(p, R + 21);
      return svg("g", { class: "mg-tick" },
        svg("line", { x1: x0.toFixed(1), y1: y0.toFixed(1), x2: x1.toFixed(1), y2: y1.toFixed(1) }),
        svg("text", { x: tx.toFixed(1), y: ty.toFixed(1), "text-anchor": "middle" }, `${Math.round(p * 100)}%`));
    });
    this.needle = svg("g", { class: "mg-needle" }, svg("line", { x1: CX, y1: CY, x2: CX, y2: CY - R + 6 }), svg("circle", { cx: CX, cy: CY, r: 6 }));
    this.gaugeText = svg("text", { class: "mg-value", x: CX, y: CY - 22, "text-anchor": "middle" }, EMPTY);
    const gauge = svg("svg", { class: "mg", viewBox: "0 -12 200 124", role: "img", "aria-label": "Meteran risiko: probabilitas DEATH_EVENT dari Random Forest" },
      svg("path", { class: "mg-track", d: arc(0, 1) }), ...zones, ...ticks,
      svg("text", { class: "mg-end", x: CX - R, y: CY + 12, "text-anchor": "middle" }, "0%"),
      svg("text", { class: "mg-end", x: CX + R, y: CY + 12, "text-anchor": "middle" }, "100%"),
      this.gaugeText, this.needle);
    this.gaugeBy = el("span", { class: "mr-by" });

    const sideRow = (key, label) => {
      const value = el("span", { class: "mr-value" }, EMPTY);
      const by = el("span", { class: "mr-by" });
      this.rows.set(key, { value, by });
      return el("div", { class: "mr-row" }, nt(el("span", { class: "mr-label" }, label)), value, by);
    };
    const side = el("div", { class: "mr-side" }, sideRow("kategori", "Kategori"), sideRow("keyakinan", "Keyakinan"), sideRow("simulasi", "Putaran loop"));
    const status = el("dl", { class: "mon-status" }, STATUS.map(([key, label]) => {
      const value = el("span", { class: "ms-value" }, EMPTY);
      const by = el("span", { class: "ms-by" });
      this.rows.set(key, { value, by });
      return el("div", { class: "ms-row" }, nt(el("dt", null, label)), el("dd", null, value, by));
    }));
    this.root.replaceChildren(this.ekgWrap,
      el("div", { class: "mon-vitals" }, tiles),
      el("div", { class: "mon-flags" }, flags),
      el("div", { class: "mon-risk" }, el("div", { class: "mr-gauge" }, gauge, el("span", { class: "mr-caption" }, "Prediksi RF ", this.gaugeBy)), side),
      status);
  }

  // Dua detak per layar; garis berjalan lewat animasi CSS (berhenti jika gerak dikurangi).
  ekgPoints() {
    const beat = (x) => `${x},24 ${x + 40},24 ${x + 48},20 ${x + 56},24 ${x + 70},24 ${x + 76},6 ${x + 82},36 ${x + 88},24 ${x + 104},24 ${x + 114},18 ${x + 126},24 ${x + 200},24`;
    return [0, 200, 400, 600].map(beat).join(" ");
  }

  handle(event, ctx) {
    if (ctx.replay || event.type !== "card_update") return null;
    this.setHeader(event.patient_id, event.name);
    for (const [name, entry] of Object.entries(event.vitals || {})) this.setVital(name, entry);
    for (const [key, entry] of Object.entries(event.fields || {})) this.setRow(key, entry, event.probability);
    return null;
  }

  setHeader(patientId, name) {
    this.root.classList.toggle("has-patient", Boolean(patientId));
    if (!patientId) {
      this.header.replaceChildren("Belum ada pasien");
      return;
    }
    this.header.replaceChildren(nt(el("strong", null, patientId)), name ? ` · ${name}` : "");
    this.header.title = name ? `${patientId} · ${name}` : patientId;
  }

  setVital(name, entry) {
    const cell = this.cells.get(name);
    if (!cell) return;
    const empty = !entry || (entry.value === null && !entry.imputed);
    cell.value.textContent = empty ? EMPTY : entry.text;
    if (cell.unit) cell.unit.textContent = !empty && !entry.imputed ? entry.unit : "";
    cell.by.textContent = !empty && entry.agent_label ? entry.agent_label : "";
    cell.tile.classList.toggle("empty", empty);
    cell.tile.classList.toggle("imputed", Boolean(entry && entry.imputed));
    cell.tile.classList.toggle("yes", Boolean(entry && entry.value === 1 && FLAGS.includes(name) && name !== "sex"));
    cell.tile.classList.toggle("long", !empty && String(entry.text).length > 5);
    if (!empty) this.flash(cell.tile);
  }

  setRow(key, entry, probability) {
    const empty = !entry || entry.value === EMPTY;
    const by = empty || !entry.agent_label ? "" : entry.agent_label;
    if (key === "prediksi_rf") {
      this.setGauge(empty ? null : probability, empty ? EMPTY : entry.value, by);
      return;
    }
    const row = this.rows.get(key);
    if (!row) return;
    if (key === "kategori" && !empty) row.value.replaceChildren(categoryBadge(entry.value, this.categoryLabels[entry.value], true));
    else row.value.replaceChildren(...(empty ? [EMPTY] : [entry.value, entry.detail ? el("span", { class: "detail" }, ` · ${entry.detail}`) : null].filter(Boolean)));
    if (key === "keyakinan") nt(row.value);
    row.value.title = empty ? "" : [entry.value, entry.detail].filter(Boolean).join(" · ");
    row.by.textContent = by;
  }

  setGauge(probability, text, by) {
    const known = typeof probability === "number";
    this.needle.style.setProperty("--angle", `${known ? -90 + 180 * probability : -90}deg`);
    this.needle.classList.toggle("on", known);
    this.gaugeText.textContent = text;
    this.gaugeBy.textContent = by ? `· ${by}` : "";
  }

  flash(node) {
    node.classList.remove("flash");
    void node.offsetWidth; // mulai ulang animasi sorot
    node.classList.add("flash");
  }

  reset() {
    this.setHeader(null, null);
    for (const name of [...VITALS, ...FLAGS]) this.setVital(name, null);
    for (const key of this.rows.keys()) this.setRow(key, null, null);
    this.setGauge(null, EMPTY, "");
  }
}
