// Chat Asisten Jantung Supermen: gelembung pesan, percakapan antaragen per giliran,
// formulir data pasien (lengkap 11 atribut, atau hanya data yang kurang), kartu hasil,
// dan jawaban lokal "Arti kategori" / "Istilah jantung" tanpa LLM.
// Angka dan kategori hanya ditampilkan dari event server; browser tidak menghitung ulang.
import {
  agentAvatar, categoryBadge, CATEGORY_CLASS, dots, el, formatNumber, heartIcon, nt, parseNumber,
} from "./ui.js";

const NEAR_BOTTOM_PX = 96;
let formCount = 0;

function paragraphs(text) {
  return String(text || "").split(/\n{2,}/).map((part) => part.trim()).filter(Boolean)
    .map((part) => el("p", null, part));
}

function button(text, onClick, { title = null, variant = "btn-outline", translate = true } = {}) {
  const node = el("button", { type: "button", class: `btn ${variant} btn-small`, title }, text);
  if (!translate) nt(node);
  node.addEventListener("click", onClick);
  return node;
}

function errorText(event) {
  if (event.code === "rate_limit") {
    return `${event.message} Tunggu sekitar ${Math.round(event.retry_after_s || 60)} detik.`;
  }
  return event.message || "Terjadi kesalahan.";
}

export class Chat {
  // actions: answer(values, dontKnow) -> bool, example(example) -> bool, report(turn, button),
  //          useSample(text), openForm()
  constructor(root, { meta, flow, examples, actions }) {
    this.root = root;
    this.meta = meta;
    this.features = Object.fromEntries(meta.features.map((f) => [f.name, f]));
    this.agents = Object.fromEntries(flow.agents.map((a) => [a.name, a]));
    this.kinds = flow.kinds || {};
    this.examples = examples;
    this.actions = actions;
    this.turn = null;
    this.fullForm = null;
    this.maxBlocks = 90;
  }

  // ---------- gulir ----------

  nearBottom() {
    const r = this.root;
    return r.scrollHeight - r.scrollTop - r.clientHeight < NEAR_BOTTOM_PX;
  }

  toBottom() {
    this.root.scrollTop = this.root.scrollHeight;
  }

  // Tampilkan node dari atas (misalnya balasan + kartu hasil); jika semuanya muat, gulir ke bawah.
  reveal(node) {
    if (!node || !node.isConnected) return;
    const r = this.root;
    const top = node.getBoundingClientRect().top - r.getBoundingClientRect().top + r.scrollTop;
    r.scrollTop = r.scrollHeight - top <= r.clientHeight ? r.scrollHeight : top - 8;
  }

  prune() {
    while (this.root.childElementCount > this.maxBlocks) {
      const first = this.root.firstElementChild;
      if (this.turn && first === this.turn.block) break;
      if (first === this.fullForm) this.fullForm = null;
      first.remove();
    }
  }

  clear() {
    this.root.replaceChildren();
    this.turn = null;
    this.fullForm = null;
  }

  // ---------- gelembung ----------

  addUser(text) {
    const node = el("div", { class: "msg user" }, el("div", { class: "bubble user-bubble" }, text));
    this.root.append(node);
    this.prune();
    this.toBottom();
    return node;
  }

  botMessage(content, { error = false } = {}) {
    const body = el("div", { class: `bubble bot-bubble${error ? " error-bubble" : ""}`, role: error ? "alert" : null },
      nt(el("div", { class: "who" }, this.meta.assistant)), content);
    return el("div", { class: "msg bot" }, el("span", { class: "bot-avatar", "aria-hidden": "true" }, heartIcon()), body);
  }

  addBot(content, { error = false, reveal = true } = {}) {
    const node = this.botMessage(content, { error });
    this.root.append(node);
    this.prune();
    if (reveal) this.reveal(node);
    else this.toBottom();
    return node;
  }

  greet(mode) {
    const parts = paragraphs(
      `Halo, saya ${this.meta.assistant}. Saya membantu memprioritaskan risiko kematian pasien gagal jantung ` +
      "dari 11 data klinis (dataset UCI Heart Failure Clinical Records).");
    if (mode === "groq") {
      parts.push(el("p", null, "Tulis data pasien dalam satu pesan, atau tekan Isi formulir. Kalimat Anda hanya " +
        "dibaca menjadi 11 atribut; probabilitas dan kategori dihitung model Random Forest dan aturan triase."));
    } else {
      parts.push(el("p", null, "Mode tanpa LLM: kalimat bebas tidak dibaca. Tekan Isi formulir untuk mengirim " +
        "11 data pasien, atau Cek risiko pasien untuk menjalankan pasien contoh."));
    }
    parts.push(el("p", null, "Enam agen memproses setiap pasien. Lihat denyut tiap agen di Jalur Detak 6 Agen, atau ikuti pasien berjalan di halaman Klinik 3D."));
    this.addBot(parts, { reveal: false });
  }

  // ---------- satu giliran (event SSE) ----------

  beginTurn() {
    if (this.turn) this.closeTurn(this.turn);
    const turn = {
      block: el("div", { class: "turn" }),
      waiting: el("div", { class: "waiting", role: "status" }, dots(), "Memproses pesan…"),
      reply: el("div", { class: "slot" }),
      extra: el("div", { class: "slot" }),
      log: null, list: null, count: null, typing: null, messages: 0, result: null, report: null,
    };
    turn.block.append(turn.waiting, turn.reply, turn.extra);
    this.root.append(turn.block);
    this.turn = turn;
    this.prune();
    this.toBottom();
    return turn;
  }

  closeTurn(turn) {
    if (turn.log) turn.log.open = false;
    this.clearWaiting(turn);
    if (turn.typing) turn.typing.remove();
  }

  handle(event, ctx) {
    const turn = this.turn;
    if (ctx.replay || !turn) return null;
    const stick = this.nearBottom();
    switch (event.type) {
      case "agent_start":
        this.clearWaiting(turn);
        this.showTyping(turn, event);
        break;
      case "agent_message":
        this.addAgentMessage(turn, event);
        break;
      case "agent_end":
        if (turn.typing) turn.typing.remove();
        break;
      case "ask":
        this.clearWaiting(turn);
        turn.extra.append(this.askForm(event));
        break;
      case "result":
        turn.result = event;
        turn.extra.append(this.resultCard(event, turn));
        break;
      case "reply":
        this.clearWaiting(turn);
        turn.reply.append(this.botMessage(paragraphs(event.text)));
        break;
      case "error":
        this.clearWaiting(turn);
        if (turn.typing) turn.typing.remove();
        turn.extra.append(this.botMessage(el("p", null, errorText(event)), { error: true }));
        break;
      case "done":
        this.clearWaiting(turn);
        if (turn.typing) turn.typing.remove();
        if (turn.result || turn.extra.firstChild) {
          this.reveal(turn.reply.firstChild || turn.extra.firstChild);
          return null;
        }
        break;
      default:
        return null;
    }
    if (stick) this.toBottom();
    return null;
  }

  clearWaiting(turn) {
    if (turn.waiting) {
      turn.waiting.remove();
      turn.waiting = null;
    }
  }

  ensureLog(turn) {
    if (turn.log) return;
    turn.count = el("span", { class: "al-count" });
    turn.list = el("ol", { class: "al-list" });
    // Pesan antaragen tidak dibacakan satu per satu oleh pembaca layar (aria-live off).
    turn.log = el("details", { class: "al", open: true, "aria-live": "off" },
      el("summary", { class: "al-sum" }, "Percakapan agen ", turn.count), turn.list);
    turn.block.insertBefore(turn.log, turn.reply);
  }

  showTyping(turn, event) {
    this.ensureLog(turn);
    if (!turn.typing) turn.typing = el("li", { class: "al-typing", "aria-hidden": "true" });
    turn.typing.replaceChildren(agentAvatar(this.agents[event.agent]),
      el("div", { class: "al-bubble" }, nt(el("span", { class: "al-name" }, event.label)), " sedang bekerja", dots()));
    turn.list.append(turn.typing);
  }

  addAgentMessage(turn, message) {
    this.ensureLog(turn);
    const kind = this.kinds[message.kind] || { label: message.kind || "info", color: "#7D868B" };
    const tags = el("div", { class: "al-tags" }, el("span", { class: "al-kind", vars: { "--k": kind.color } }, kind.label));
    if (message.round > 0 && message.loop) {
      tags.append(el("span", { class: "al-loop" }, `↺ putaran ${message.round} · ${message.loop}`));
    }
    const item = el("li", { class: "al-msg", dataset: { step: String(message.step) } },
      agentAvatar(this.agents[message.sender]),
      el("div", { class: "al-bubble" },
        nt(el("div", { class: "al-name" }, message.sender_label)),
        el("div", { class: "al-to" }, "→ ", nt(el("span", null, message.receiver_label))),
        el("div", { class: "al-text" }, message.text),
        tags));
    turn.list.insertBefore(item, turn.typing && turn.typing.isConnected ? turn.typing : null);
    turn.messages += 1;
    turn.count.textContent = `(${turn.messages} pesan)`;
  }

  // ---------- kartu hasil ----------

  resultCard(result, turn) {
    const category = result.category;
    const parts = [el("div", { class: "rc-head" },
      categoryBadge(category, result.category_label),
      nt(el("span", { class: "rc-id" }, result.patient_id || "")),
      result.name ? el("span", { class: "rc-name" }, result.name) : null)];
    if (result.probability !== null && result.probability !== undefined) {
      parts.push(el("div", { class: "rc-prob" },
        nt(el("span", { class: "rc-num" }, result.probability_text)),
        el("span", { class: "rc-cap" }, "probabilitas DEATH_EVENT menurut Random Forest")));
      parts.push(this.thresholdBar(result));
    } else {
      parts.push(el("p", { class: "rc-note" }, "Prediksi tidak dijalankan karena data tidak valid. Perbaiki data lalu kirim lagi."));
      if (result.validation_notes && result.validation_notes.length) {
        parts.push(el("ul", { class: "notes" }, result.validation_notes.map((note) => el("li", null, note))));
      }
    }
    const facts = el("dl", { class: "rc-facts" });
    const fact = (name, value) => facts.append(el("div", null, el("dt", null, name), el("dd", null, value)));
    const rounds = result.rounds || {};
    if (result.confidence) fact("Keyakinan", nt(el("span", null, result.confidence)));
    if (result.probability !== null && result.probability !== undefined) {
      fact("Simulasi", rounds.simulasi ? `${rounds.simulasi} putaran uji ulang` : "tidak perlu");
    }
    if (rounds.perbaikan_data) fact("Perbaikan data", `${rounds.perbaikan_data} kali`);
    if (rounds.revisi_laporan) fact("Revisi laporan", `${rounds.revisi_laporan} kali`);
    if (result.imputed_labels && result.imputed_labels.length) fact("Diimputasi", result.imputed_labels.join(", "));
    if (facts.childElementCount) parts.push(facts);
    if (result.recommendation) {
      parts.push(el("p", { class: "rc-rec" }, el("strong", null, "Rekomendasi: "), result.recommendation));
    }
    const open = button("Lihat laporan lengkap", () => this.actions.report(turn, open));
    parts.push(el("div", { class: "rc-actions" }, open));
    return el("section", { class: `result-card ${CATEGORY_CLASS[category] || ""}`, "aria-label": `Hasil ${result.patient_id || ""}` }, parts);
  }

  thresholdBar(result) {
    const [low, high] = result.thresholds;
    const pct = (value) => `${Math.max(0, Math.min(100, value * 100))}%`;
    const lowText = `${Math.round(low * 100)}%`;
    const highText = `${Math.round(high * 100)}%`;
    const vars = { "--t1": pct(low), "--t2": pct(high), "--p": pct(result.probability) };
    const bar = el("div", {
      class: "tbar", role: "img", vars,
      "aria-label": `Probabilitas ${result.probability_text}; ambang ${lowText} dan ${highText}`,
    }, el("span", { class: "tz tz-low" }), el("span", { class: "tz tz-unc" }), el("span", { class: "tz tz-high" }),
    el("span", { class: "tmark" }));
    const ticks = el("div", { class: "tticks", vars, "aria-hidden": "true" },
      el("span", { class: "tt t0" }, "0%"), el("span", { class: "tt t1" }, lowText),
      el("span", { class: "tt t2" }, highText), el("span", { class: "tt t100" }, "100%"));
    return el("div", { class: "tbar-wrap" }, bar, ticks);
  }

  // ---------- formulir ----------

  fieldControls(fields) {
    const id = ++formCount;
    const grid = el("div", { class: "pf-grid" });
    const controls = [];
    for (const f of fields) {
      const fid = `pf${id}-${f.name}`;
      if (f.type === "number") {
        const err = el("span", { class: "pf-err", id: `${fid}-e` });
        const input = el("input", {
          id: fid, name: f.name, type: "text", inputmode: "decimal", autocomplete: "off", spellcheck: "false",
          "aria-describedby": `${fid}-h ${fid}-e`,
        });
        const field = el("div", { class: "pf-field" },
          nt(el("label", { class: "pf-label", for: fid, title: f.description }, f.label)),
          el("div", { class: "pf-input" }, input, f.unit ? el("span", { class: "pf-unit" }, f.unit) : null),
          el("span", { class: "pf-hint", id: `${fid}-h` }, f.hint || ""), err);
        controls.push({ name: f.name, type: "number", input, field, err });
        grid.append(field);
      } else {
        const options = f.type === "sex" ? [[1, "Laki-laki"], [0, "Perempuan"]] : [[1, "Ya"], [0, "Tidak"]];
        const chips = el("div", { class: "pf-chips" }, options.map(([value, text]) => el("span", { class: "chip-radio" },
          el("input", { type: "radio", id: `${fid}-${value}`, name: fid, value: String(value) }),
          el("label", { for: `${fid}-${value}` }, text))));
        const field = el("fieldset", { class: "pf-field" },
          nt(el("legend", { class: "pf-label", title: f.description }, f.label)), chips);
        controls.push({ name: f.name, type: "choice", field, group: fid });
        grid.append(field);
      }
    }
    return { grid, controls };
  }

  readControls(form, controls) {
    const values = {};
    let firstBad = null;
    for (const c of controls) {
      if (c.type === "number") {
        const parsed = parseNumber(c.input.value);
        c.err.textContent = parsed.error || "";
        c.field.classList.toggle("invalid", Boolean(parsed.error));
        c.input.setAttribute("aria-invalid", parsed.error ? "true" : "false");
        if (parsed.error) firstBad = firstBad || c.input;
        else if (!parsed.empty) values[c.name] = parsed.value;
      } else {
        const checked = form.querySelector(`input[name="${c.group}"]:checked`);
        if (checked) values[c.name] = Number(checked.value);
      }
    }
    return { values, firstBad };
  }

  formCard({ kind, title, sub, note, fields, submitText, skipText, closeText }) {
    const { grid, controls } = this.fieldControls(fields);
    const status = el("p", { class: "pf-status", role: "status" });
    const all = el("fieldset", { class: "pf-all" }, el("legend", { class: "sr-only" }, title), grid);
    const submit = el("button", { type: "submit", class: "btn btn-primary btn-small" }, submitText);
    const actions = el("div", { class: "pf-actions" }, submit);
    const card = el("section", { class: `form-card ${kind}`, "aria-label": title });
    let skip = null;
    let close = null;
    if (skipText) {
      skip = el("button", { type: "button", class: "btn btn-ghost btn-small" }, skipText);
      actions.append(skip);
    }
    if (closeText) {
      close = button(closeText, () => {
        if (this.fullForm === card) this.fullForm = null;
        card.remove();
      }, { variant: "btn-ghost" });
      actions.append(close);
    }
    actions.append(status);
    const form = el("form", { class: "pf", novalidate: true }, all, actions);
    // append bawaan DOM mengubah null menjadi teks "null": saring dulu.
    card.append(...[el("p", { class: "fc-title" }, title), el("p", { class: "fc-sub" }, sub),
      note ? el("p", { class: "fc-note" }, note) : null, form].filter(Boolean));

    const send = (dontKnow) => {
      const { values, firstBad } = this.readControls(form, controls);
      if (firstBad) {
        status.textContent = "Periksa isian yang ditandai.";
        firstBad.focus();
        return;
      }
      if (!dontKnow && !Object.keys(values).length) {
        status.textContent = "Isi minimal satu data, atau pilih “Saya tidak tahu, lanjutkan saja”.";
        return;
      }
      if (!this.actions.answer(values, dontKnow)) {
        status.textContent = "Tunggu proses sebelumnya selesai.";
        return;
      }
      status.textContent = "";
      all.disabled = true;
      for (const b of actions.querySelectorAll("button")) b.disabled = true;
      card.classList.add("sent");
      if (this.fullForm === card) this.fullForm = null;
    };
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      send(false);
    });
    if (skip) skip.addEventListener("click", () => send(true));
    return card;
  }

  askForm(ask) {
    const missing = ask.fields.length;
    const limit = this.meta.max_missing;
    const sub = `Isi ${missing} data di bawah. Bila tidak tahu, pilih “Saya tidak tahu, lanjutkan saja”: ` +
      `paling banyak ${limit} data kosong boleh diisi nilai tengah data latih (imputasi).`;
    const note = ask.can_skip ? null
      : `Masih kosong ${missing} data, lebih dari batas imputasi ${limit}. Isi minimal ${missing - limit} data lagi.`;
    return this.formCard({
      kind: "ask", title: `Data belum lengkap: ${ask.filled} dari ${ask.total} terisi`, sub, note, fields: ask.fields,
      submitText: "Kirim jawaban", skipText: "Saya tidak tahu, lanjutkan saja",
    });
  }

  openFullForm() {
    if (this.fullForm && this.fullForm.isConnected) {
      this.reveal(this.fullForm);
      this.fullForm.querySelector("input").focus();
      return;
    }
    this.addUser("Isi formulir");
    const card = this.formCard({
      kind: "full", title: `Formulir ${this.meta.features.length} data pasien`, fields: this.meta.features,
      sub: `Isi data yang diketahui. Data yang kosong akan ditanyakan lagi; paling banyak ${this.meta.max_missing} ` +
        "boleh diimputasi. Rentang hanya petunjuk: nilai di luarnya diperiksa Agen Penerima.",
      submitText: "Kirim formulir", closeText: "Tutup",
    });
    this.root.append(card);
    this.fullForm = card;
    this.prune();
    this.reveal(card);
    card.querySelector("input").focus({ preventScroll: true });
  }

  valueText(name, value) {
    const f = this.features[name];
    if (f.type === "sex") return value === 1 ? "laki-laki" : "perempuan";
    if (f.type === "binary") return value === 1 ? "ya" : "tidak";
    const number = formatNumber(value);
    if (f.unit === "%") return `${number}%`;
    return f.unit ? `${number} ${f.unit}` : number;
  }

  formSummary(values, dontKnow) {
    const parts = Object.entries(values).map(([name, value]) => `${this.features[name].label} ${this.valueText(name, value)}`);
    let text = `Formulir: ${parts.length ? parts.join(", ") : "tidak ada nilai baru"}`;
    if (dontKnow) text += ". Saya tidak tahu sisanya, lanjutkan saja.";
    return text;
  }

  // ---------- jawaban lokal (tanpa LLM, tanpa server) ----------

  showCheckRisk(mode) {
    this.addUser("Cek risiko pasien");
    const parts = [el("p", null, "Untuk cek risiko, kirim 11 data pasien: umur, anemia, CPK, diabetes, fraksi ejeksi, " +
      "hipertensi, trombosit, kreatinin serum, natrium serum, jenis kelamin, dan merokok.")];
    const tools = el("div", { class: "bubble-extra" });
    if (mode === "groq") {
      parts.push(el("p", null, "Contoh kalimat:"), el("p", { class: "sample" }, this.meta.sample));
      tools.append(button("Pakai contoh kalimat", () => this.actions.useSample(this.meta.sample)));
    } else {
      parts.push(el("p", null, "Mode tanpa LLM: kalimat bebas tidak dibaca. Gunakan formulir atau pasien contoh."));
    }
    tools.append(button("Isi formulir", () => this.actions.openForm()));
    parts.push(tools, el("p", null, "Atau jalankan pasien contoh (langsung ke graph 6 agen, tanpa LLM):"),
      el("div", { class: "bubble-extra" }, this.examples.map((example) => button(example.label,
        () => this.actions.example(example), { title: example.note, translate: false }))));
    this.addBot(parts);
  }

  showCategories() {
    this.addUser("Arti kategori");
    this.addBot([
      el("p", null, "Empat kategori hasil Supermen:"),
      el("ul", { class: "list-plain" }, this.meta.categories.map((c) => el("li", null,
        categoryBadge(c.name, c.label, true), el("span", null, c.rule)))),
      el("ul", { class: "notes" }, this.meta.category_notes.map((text) => el("li", null, text))),
    ]);
  }

  showGlossary() {
    this.addUser("Istilah jantung");
    this.addBot([
      el("p", null, `Arti ${this.meta.glossary.length} data klinis yang dibaca Supermen:`),
      el("dl", { class: "glossary" }, this.meta.glossary.flatMap((g) => [nt(el("dt", null, g.label)), el("dd", null, g.text)])),
    ]);
  }
}
