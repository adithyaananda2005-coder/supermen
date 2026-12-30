// Tab Populasi: validasi pasien data uji terhadap DEATH_EVENT asli (GET /api/population).
// Semua angka dan teks angka berasal dari server: fungsi evaluasi yang sama dengan tab Populasi
// Streamlit (world_trace), dicocokkan dengan models/population_eval.json. Browser tidak menghitung
// ulang apa pun; ia hanya menampilkan. Setiap baris pasien bisa diputar di Klinik 3D
// (example_id "populasi:<indeks>": graph 6 agen asli, input data, tanpa LLM).
import { categoryBadge, dots, el, nt } from "./ui.js";

const CONFIDENCE = ["TINGGI", "SEDANG", "RENDAH"];

function tile(label, value, sub) {
  return el("div", { class: "pop-tile" },
    nt(el("span", { class: "pop-tile-label" }, label)),
    el("strong", { class: "pop-tile-value" }, value),
    sub ? el("span", { class: "pop-tile-sub" }, sub) : null);
}

function table(caption, head, rows, cls) {
  return el("table", { class: `pop-table ${cls || ""}` },
    el("caption", null, caption),
    el("thead", null, el("tr", null, head.map((text) => nt(el("th", { scope: "col" }, text))))),
    el("tbody", null, rows));
}

export class PopulationView {
  // api: { getJson, describe } dari app.js
  constructor(root, app, api) {
    this.root = root;
    this.app = app;
    this.api = api;
    this.data = null;
    this.loading = null;
    this.current = null;
    this.root.classList.add("pop-view");
    this.root.replaceChildren(el("p", { class: "view-note" }, "Buka halaman ini untuk memuat validasi populasi."));
  }

  setVisible(on) {
    if (on && !this.data && !this.loading) this.load();
  }

  load() {
    this.root.replaceChildren(el("div", { class: "pop-loading", role: "status" },
      el("p", null, "Menjalankan pasien data uji lewat graph 6 agen dengan model Random Forest asli. " +
        "Hanya sekali per server; tunggu sebentar."), dots()));
    this.loading = this.api.getJson("/api/population")
      .then((data) => {
        this.data = data;
        this.render();
      })
      .catch((error) => {
        const retry = el("button", { type: "button", class: "btn btn-ghost btn-small", onclick: () => this.load() }, "Coba lagi");
        this.root.replaceChildren(el("div", { class: "pop-loading" }, el("p", null, this.api.describe(error)), retry));
      })
      .finally(() => {
        this.loading = null;
      });
    return this.loading;
  }

  render() {
    const data = this.data;
    const metrics = data.metrics;
    const summary = data.summary;
    const texts = data.metric_texts;
    const [[tn, fp], [fn, tp]] = metrics.confusion;
    const confidence = CONFIDENCE.map((name) => `${name} ${summary.confidence[name] || 0}`).join(" · ");
    const rounds = Object.entries(summary.simulation_rounds).map(([n, count]) => `${n} putaran: ${count}`).join(" · ");

    const head = el("div", { class: "pop-head" },
      nt(el("h3", { class: "pop-title" }, data.title)),
      el("p", { class: "pop-source" }, data.source));
    const tiles = el("div", { class: "pop-tiles" },
      tile(`Akurasi (ambang ${data.threshold})`, texts.accuracy),
      tile("Presisi", texts.precision),
      tile("Recall", texts.recall),
      tile("Masuk loop", `${summary.looped} dari ${data.n}`, `${summary.entered_simulation} pasien diuji ulang dengan simulasi`),
      tile("Keyakinan", confidence, rounds));

    const confusion = table(`Confusion matrix (ambang ${data.threshold})`, ["", "Prediksi 0", "Prediksi 1"], [
      el("tr", null, nt(el("th", { scope: "row" }, "Aktual 0")), el("td", null, tn), el("td", null, fp)),
      el("tr", null, nt(el("th", { scope: "row" }, "Aktual 1")), el("td", null, fn), el("td", null, tp)),
    ], "pop-confusion");
    const categories = table("Jumlah per kategori triase", ["Kategori", "Jumlah", "Rata-rata prob. RF", "DEATH_EVENT aktual"],
      data.categories.map((row) => el("tr", null,
        el("td", null, categoryBadge(row.category, row.label, true)), el("td", null, row.count),
        el("td", null, row.mean_probability_text), el("td", null, row.death_rate_text))),
      "pop-categories");
    const official = data.matches_official
      ? el("p", { class: "pop-check ok" }, "✓ Loop dan keyakinan cocok dengan models/population_eval.json.")
      : el("p", { class: "pop-check bad", role: "alert" }, "Angka loop atau keyakinan berbeda dengan models/population_eval.json.");

    this.rows = new Map();
    const patients = table(`Pasien data uji (${data.n}); klik untuk memutar di Klinik 3D`,
      ["Pasien", "Nama samaran (fiktif)", "Kategori", "Prob. RF", "DEATH_EVENT asli", `Prediksi (ambang ${data.threshold})`,
        "Keyakinan", "Simulasi"],
      data.patients.map((row) => this.patientRow(row)), "pop-patients");
    this.status = el("p", { class: "pop-status", role: "status" });

    this.root.replaceChildren(head, tiles,
      el("div", { class: "pop-grid" }, confusion, categories),
      official,
      el("div", { class: "pop-patients-wrap" }, patients),
      this.status,
      el("p", { class: "pop-note" }, `${data.note} Nama pasien adalah nama samaran (fiktif).`));
  }

  patientRow(row) {
    const locked = this.app.busy || this.app.demoRunning();
    const button = nt(el("button", {
      type: "button", class: "pop-play", "data-lock": true, disabled: locked,
      "aria-label": `Putar ${row.id} di Klinik 3D`, onclick: () => this.play(row),
    }, el("span", { "aria-hidden": "true" }, "▶ "), row.id));
    const prediction = row.prediction === null ? "-" : `${row.prediction} · ${row.correct ? "benar" : "salah"}`;
    const tr = el("tr", { class: row.correct === false ? "wrong" : null },
      el("th", { scope: "row" }, button),
      nt(el("td", null, row.pseudonym)),
      el("td", null, categoryBadge(row.category, row.category_label, true)),
      el("td", { class: "num" }, row.probability_text),
      el("td", { class: "num" }, row.truth),
      el("td", null, prediction),
      el("td", null, row.confidence || "-"),
      el("td", null, row.simulation_rounds ? `${row.simulation_rounds} putaran` : "-"));
    this.rows.set(row.id, tr);
    return tr;
  }

  play(row) {
    if (!this.app.canSend()) {
      this.status.textContent = "Tunggu giliran yang sedang berjalan selesai, atau hentikan demo dulu.";
      return;
    }
    if (this.current) this.current.removeAttribute("aria-current");
    this.current = this.rows.get(row.id);
    this.current.setAttribute("aria-current", "true");
    this.status.textContent = `${row.id} diputar di Klinik 3D.`;
    this.app.showPage("klinik");
    this.app.runExample({ id: row.example_id, label: `${row.id} · ${row.name}`, prompt: `Putar pasien populasi ${row.id} · ${row.name}` });
  }
}
