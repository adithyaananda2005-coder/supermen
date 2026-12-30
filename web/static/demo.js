// Demo Otomatis (tombol "Demo Otomatis", saat berjalan "Stop Demo"). Browser yang menggerakkan demo: ia mengambil pasien demo
// berikutnya dari server (/api/auto/next), mengetik kalimatnya ke kotak chat, mengirimnya, lalu
// menunggu pasien keluar dari klinik sebelum pasien berikutnya. Jadi tempo demo mengikuti
// animasi, dan Stop langsung berlaku: stream dibatalkan, event yang belum diputar dibuang, dan
// tidak ada request lagi setelah /api/auto/stop.
// Urutan kasus, nama samaran (fiktif), jeda minimal antarpanggilan Groq, tunggu saat kena batas
// (429), jeda baca, dan batas chat berasal dari auto_demo lewat /api/meta (config).
// Setiap pasien demo memakai thread baru di server; chat menyimpan config.chat_keep pasien demo
// terakhir, Pintu Keluar config.exit_keep.
// Mode tanpa LLM: pasien dataset dikirim langsung ke graph 6 agen (step.direct), dan kalimat pasien
// contoh dikirim sebagai nilai formulir (step.fields), sama seperti tombol Isi formulir. Groq tidak
// dipanggil sama sekali, jadi tidak ada jeda Groq.
import { el, nt, sleep } from "./ui.js";

const $ = (selector) => document.querySelector(selector);
const TYPE_MS_PER_CHAR = 22;     // tempo ketik di kotak chat pada 1×
const TYPE_MAX_MS = 2600;        // kalimat panjang tetap selesai diketik dalam waktu ini (1×)
const STOP_ERRORS = new Set(["llm_unavailable", "model_missing", "http"]);

export class AutoDemo {
  // api: { getJson, postJson, describe } dari app.js
  constructor(app, config, api) {
    this.app = app;
    this.config = config;
    this.api = api;
    this.running = false;
    this.runId = null;
    this.lastLlmAt = 0;
    this.wake = null;
    this.patients = 0;      // pasien demo yang sudah selesai (punya hasil akhir)
    this.pending = false;   // pasien terakhir masih menunggu data di Agen Penerima
  }

  speed() {
    return this.app.player.speed || 1;
  }

  // Jeda yang langsung selesai saat Stop.
  wait(ms) {
    if (!this.running || ms <= 0) return Promise.resolve();
    return new Promise((resolve) => {
      const finish = () => {
        clearTimeout(timer);
        if (this.wake === finish) this.wake = null;
        resolve();
      };
      const timer = setTimeout(finish, ms);
      this.wake = finish;
    });
  }

  setButton(running) {
    const button = $("#btn-demo");
    button.setAttribute("aria-pressed", String(running));
    button.querySelector(".btn-icon").textContent = running ? "■" : "▶";
    button.querySelector(".btn-label").textContent = running ? "Stop Demo" : "Demo Otomatis";
    button.title = running ? "Hentikan demo otomatis" : "Jalankan demo otomatis: pasien contoh lalu pasien dataset";
  }

  async start() {
    const app = this.app;
    if (this.running || app.busy || !app.session) return;
    this.running = true;
    this.patients = 0;
    this.pending = false;
    this.lastLlmAt = 0;
    this.setButton(true);
    app.player.clear();
    app.chat.clear();
    app.lastTurn = null;
    if (app.clinic) app.clinic.exitKeep = this.config.exit_keep;
    app.setBusy(false);   // terapkan kunci demo: kotak chat dan tombol cepat dipakai demo
    try {
      const data = await this.api.postJson("/api/auto/start", { session_id: app.session, speed: this.speed() });
      this.runId = data.run_id;
      this.noLlm = data.no_llm;
    } catch (error) {
      this.running = false;
      this.setButton(false);
      app.setBusy(false);
      app.chat.addBot(el("p", null, this.api.describe(error)), { error: true });
      return;
    }
    const gap = this.noLlm ? "" : ` Antarpanggilan Groq ada jeda minimal ${this.config.min_gap_s} detik.`;
    app.chat.addBot([
      el("p", null, "Demo otomatis dimulai: 5 pasien contoh dan pertanyaan penutup, lalu pasien dari dataset UCI " +
        "Heart Failure dengan nama samaran (fiktif). Setiap pasien diketik ke chat dan diproses 6 agen." + gap),
      el("p", null, "Tekan Stop Demo untuk berhenti kapan saja."),
    ], { reveal: false });
    this.loop();
  }

  async loop() {
    const app = this.app;
    while (this.running) {
      let item;
      try {
        const query = `session_id=${encodeURIComponent(app.session)}&run_id=${encodeURIComponent(this.runId)}`;
        item = await this.api.getJson(`/api/auto/next?${query}`);
      } catch (error) {
        if (this.running) await this.stop(error.status === 409 ? "Demo dihentikan." : this.api.describe(error));
        return;
      }
      if (!this.running) return;
      await this.runCase(item);
      if (this.running) await this.wait(this.config.read_ms / this.speed());
    }
  }

  async runCase(item) {
    this.addHeader(item);
    for (const [index, step] of item.steps.entries()) {
      if (!this.running) return;
      // Langkah pertama selalu pasien baru (thread baru); langkah berikutnya melanjutkan chat.
      const ok = await this.runStep(step, index === 0 ? "demo" : "chat");
      if (!ok) {
        if (this.running) {
          this.app.chat.addBot(el("p", null, `${item.title} dilewati karena gilirannya gagal; demo lanjut ke pasien berikutnya.`),
            { reveal: false });
        }
        return;
      }
    }
    if (item.patient) this.patients += 1;
  }

  // Pesan yang benar-benar dikirim: kalimat (Groq), atau ringkasan formulir (tanpa LLM).
  message(step) {
    if (step.direct || !this.noLlm) return { text: step.text, llm: !step.direct };
    const fields = step.fields || {};
    const dontKnow = !Object.keys(fields).length;
    return { text: this.app.chat.formSummary(fields, dontKnow), llm: false, form: { fields, dont_know: dontKnow } };
  }

  async runStep(step, source) {
    const config = this.config;
    const message = this.message(step);
    for (let attempt = 1; this.running; attempt += 1) {
      if (message.llm) await this.wait(this.lastLlmAt + config.min_gap_s * 1000 - Date.now());
      if (!this.running) return false;
      await this.type(message.text);
      if (!this.running) return false;
      this.pending = false;
      const events = await this.send(step, message, source);
      if (message.llm) this.lastLlmAt = Date.now();
      await this.app.player.idle();
      if (!events || !this.running) return false;
      const error = events.find((event) => event.type === "error");
      if (!error) {
        this.pending = events.some((event) => event.type === "ask");
        return true;
      }
      if (STOP_ERRORS.has(error.code)) {
        await this.stop(error.message || "Demo dihentikan karena kesalahan.");
        return false;
      }
      if (error.code !== "rate_limit" || attempt > config.max_rate_waits) return false;
      const seconds = Math.round(error.retry_after_s || config.rate_wait_s);
      this.app.chat.addBot(el("p", null, `Batas pemakaian Groq tercapai. Demo menunggu ${seconds} detik, lalu mencoba lagi ` +
        `(percobaan ${attempt} dari ${config.max_rate_waits}).`), { reveal: false });
      await this.wait(seconds * 1000);
    }
    return false;
  }

  // Kalimat diketik ke kotak chat seperti pengguna, lalu dikirim.
  async type(text) {
    const input = $("#composer-input");
    const total = Math.min(TYPE_MAX_MS, TYPE_MS_PER_CHAR * text.length) / this.speed();
    const frames = Math.max(1, Math.round(total / 40));
    for (let k = 1; k <= frames && this.running; k += 1) {
      input.value = text.slice(0, Math.ceil((text.length * k) / frames));
      input.scrollTop = input.scrollHeight;
      await sleep(total / frames);
    }
  }

  send(step, message, source) {
    const app = this.app;
    $("#composer-input").value = "";
    app.chat.addUser(message.text);
    if (step.direct) {
      return app.runTurn("/api/answer", { fields: step.fields, direct: true, patient_id: step.patient_id }, source);
    }
    if (message.form) return app.runTurn("/api/answer", message.form, source);
    return app.runTurn("/api/chat", { message: step.text }, source);
  }

  // Judul pasien demo di chat; hanya config.chat_keep pasien terakhir yang disimpan.
  addHeader(item) {
    const chat = this.app.chat;
    const head = el("div", { class: "demo-head" },
      nt(el("strong", null, item.title)),
      item.name ? nt(el("span", { class: "demo-name" }, ` · ${item.name}`)) : null,
      el("span", { class: "demo-problem" }, [item.highlights, item.problem].filter(Boolean).join(" · ")));
    chat.root.append(head);
    const heads = chat.root.querySelectorAll(":scope > .demo-head");
    if (heads.length > this.config.chat_keep) {
      const keepFrom = heads[heads.length - this.config.chat_keep];
      while (chat.root.firstElementChild && chat.root.firstElementChild !== keepFrom) {
        if (chat.root.firstElementChild === chat.fullForm) chat.fullForm = null;
        chat.root.firstElementChild.remove();
      }
    }
    chat.prune();
    chat.toBottom();
  }

  // Stop: seketika. Stream yang berjalan dibatalkan, event yang belum diputar dibuang, giliran
  // ditutup di semua tampilan, lalu server diberi tahu. Setelah itu tidak ada request lagi.
  async stop(message = "Demo dihentikan.", { quiet = false } = {}) {
    if (!this.running) return;
    const app = this.app;
    this.running = false;
    if (this.wake) this.wake();
    $("#composer-input").value = "";
    // Giliran yang belum selesai (stream masih jalan, atau event-nya belum habis diputar) ditutup
    // dengan event "done" buatan, supaya Diagram dan Klinik tidak menyisakan agen atau pasien aktif.
    const inFlight = Boolean(app.controller);
    if (app.controller) app.controller.abort();
    const unplayed = app.player.flush();
    if (inFlight || unplayed) app.player.push({ type: "done", ok: false, stopped: true, path: [], functions: [], exit: false });
    this.setButton(false);
    try {
      await this.api.postJson("/api/auto/stop", { session_id: app.session });
    } catch {
      // sesi sudah tidak ada: demo tetap berhenti di browser
    }
    await app.player.idle();
    if (!quiet) {
      // Pasien yang sedang menunggu data tetap di Agen Penerima: formulirnya masih bisa diisi.
      const waiting = this.pending && !inFlight && !unplayed;
      app.chat.addBot([
        el("p", null, message),
        el("p", null, `${this.patients} pasien demo selesai diproses.` +
          (waiting ? " Pasien terakhir masih menunggu data di Agen Penerima; isi formulirnya untuk melanjutkan." : "")),
        el("p", null, "Tekan Pasien Baru untuk mulai lagi dengan chat kosong."),
      ], { reveal: false });
    }
    app.setBusy(false);
  }
}
