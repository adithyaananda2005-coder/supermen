// Web Supermen: memuat metadata, membuat sesi, lalu menghubungkan chat, Monitor Pasien, Jalur
// Detak 6 Agen, Klinik 3D, dan diagram ke server lewat fetch + SSE (POST). Halaman dipilih lewat
// hash (#konsultasi, #klinik, #populasi, #alur). Browser hanya memanggil server ini
// (CSP connect-src 'self'); Groq hanya dipanggil oleh server.
import { Chat } from "./chat.js";
import { Clinic } from "./clinic3d.js";
import { AutoDemo } from "./demo.js";
import { Diagram } from "./diagram.js";
import { ClinicHud } from "./hud.js";
import { PatientMonitor } from "./monitor.js";
import { PopulationView } from "./population.js";
import { Player } from "./player.js";
import { PulseStrip } from "./pulse.js";
import { el, nt } from "./ui.js";

const $ = (selector) => document.querySelector(selector);
const PAGES = ["konsultasi", "klinik", "populasi", "alur"];

class ApiError extends Error {
  constructor(status, detail) {
    super(detail || `HTTP ${status}`);
    this.status = status;
  }
}

async function detailOf(response) {
  try {
    const data = await response.json();
    return typeof data.detail === "string" ? data.detail : "";
  } catch {
    return "";
  }
}

async function getJson(url) {
  const response = await fetch(url, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new ApiError(response.status, await detailOf(response));
  return response.json();
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body),
  });
  if (!response.ok) throw new ApiError(response.status, await detailOf(response));
  return response.json();
}

function parseBlock(block) {
  let type = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) type = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  return data.length ? { type, ...JSON.parse(data.join("\n")) } : null;
}

// SSE lewat POST: fetch + ReadableStream (EventSource hanya mendukung GET dan tidak bisa dibatalkan).
async function streamEvents(url, body, onEvent, signal) {
  const response = await fetch(url, {
    method: "POST", signal, body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
  });
  if (!response.ok) throw new ApiError(response.status, await detailOf(response));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let cut = buffer.indexOf("\n\n");
    while (cut >= 0) {
      const event = parseBlock(buffer.slice(0, cut));
      buffer = buffer.slice(cut + 2);
      if (event) onEvent(event);
      cut = buffer.indexOf("\n\n");
    }
  }
}

function describe(error) {
  if (error instanceof ApiError) {
    if (error.status === 409) return "Sesi ini masih memproses pesan sebelumnya. Tunggu sebentar.";
    if (error.status === 404) return "Sesi sudah berakhir. Sesi baru sudah dibuat; kirim ulang pesan Anda.";
    if (error.status === 422) return "Isian ditolak server: hanya 11 atribut dataset dengan nilai yang sesuai yang diterima.";
    return `Server menolak permintaan (${error.status}). ${error.message}`;
  }
  return "Server Supermen tidak dapat dihubungi. Pastikan python run_web.py masih berjalan.";
}

class ReportDialog {
  constructor(dialog, agents) {
    this.dialog = dialog;
    this.agents = agents;
    this.opener = null;
    dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close(); // klik di luar isi dialog
    });
    dialog.addEventListener("close", () => {
      if (this.opener && this.opener.isConnected) this.opener.focus();
    });
  }

  show(report, opener) {
    this.opener = opener;
    const meta = [nt(el("strong", null, report.patient_id || "-"))];
    if (report.name) meta.push(` · ${report.name}`);
    if (report.category) meta.push(" · ", nt(el("span", null, report.category)));
    if (report.final_status) meta.push(` · status ${report.final_status}`);
    $("#report-meta").replaceChildren(...meta);
    $("#report-text").textContent = report.report || "Laporan belum tersedia.";
    const path = (report.path || []).map((name) => (this.agents[name] ? this.agents[name].label : name)).join(" → ");
    $("#report-path").replaceChildren(
      el("dt", null, "Jalur agen"), nt(el("dd", null, path || "-")),
      el("dt", null, "Fungsi yang dipanggil"), nt(el("dd", null, (report.functions || []).join(" → ") || "-")));
    if (!this.dialog.open) this.dialog.showModal();
    $("#report-text").scrollTop = 0;
  }
}

class App {
  constructor() {
    this.player = new Player();
    this.session = null;
    this.mode = null;
    this.busy = true;
    this.replaying = false;
    this.controller = null;
    this.turnEvents = [];
    this.lastTurn = null;
    this.clinicView = "3d";
    const params = new URLSearchParams(window.location.search);
    this.forceNoLlm = params.get("mode") === "tanpa_llm";
    this.force2d = params.get("klinik") === "2d";
  }

  async start() {
    try {
      // Three.js dan OrbitControls (lokal, vendor/three) dimuat bersamaan; gagal dimuat = Klinik 2D.
      const three = this.force2d ? Promise.resolve(null) : Promise.all([
        import("./vendor/three/three.module.js"), import("./vendor/three/OrbitControls.js"),
      ]).then(([module, controls]) => ({ module, controls: controls.OrbitControls })).catch((error) => {
        console.error("Three.js gagal dimuat, Klinik memakai tampilan 2D", error);
        return null;
      });
      const [meta, flow, examples, threeParts] = await Promise.all([getJson("/api/meta"), getJson("/api/flow"), getJson("/api/examples"), three]);
      Object.assign(this, { meta, flow, examples, three: threeParts });
    } catch (error) {
      $("#chat-log").append(el("p", { class: "bubble error-bubble", role: "alert" }, describe(error)));
      return;
    }
    this.agents = Object.fromEntries(this.flow.agents.map((agent) => [agent.name, agent]));
    this.chat = new Chat($("#chat-log"), {
      meta: this.meta, flow: this.flow, examples: this.examples,
      actions: {
        answer: (values, dontKnow) => this.sendAnswer(values, dontKnow),
        example: (example) => this.runExample(example),
        report: (turn, opener) => this.openReport(turn, opener),
        useSample: (text) => this.useSample(text),
        openForm: () => this.openForm(),
      },
    });
    this.monitor = new PatientMonitor($("#monitor"), {
      features: this.meta.features, thresholds: this.meta.thresholds, categories: this.meta.categories,
      header: $("#monitor-patient"),
    });
    this.pulse = new PulseStrip($("#pulse"), this.flow);
    this.reportDialog = new ReportDialog($("#report-dialog"), this.agents);
    this.diagram = new Diagram($("#view-diagram"), this.flow, "alur");
    this.clinicDiagram = new Diagram($("#view-clinic-diagram"), this.flow, "klinik");
    this.population = new PopulationView($("#view-population"), this, { getJson, describe });
    this.hud = new ClinicHud($("#hud"), $("#agent-log"), $("#log-drawer"), { categories: this.meta.categories });
    this.player.add(this.chat);
    this.player.add(this.monitor);
    this.player.add(this.pulse);
    this.player.add(this.diagram);
    this.player.add(this.clinicDiagram);
    try {
      this.clinic = new Clinic($("#view-clinic"), this.flow, {
        three: this.three && this.three.module, controls: this.three && this.three.controls,
        speed: () => this.player.speed, exitKeep: this.meta.auto.exit_keep,
      });
      this.player.add(this.clinic);
    } catch (error) {
      console.error("Klinik gagal dibuat", error);
      $("#view-clinic").replaceChildren(el("p", { class: "view-note" }, "Klinik tidak dapat ditampilkan di browser ini. Pilih tampilan Diagram."));
    }
    this.player.add(this.hud);
    this.player.add({ handle: (event, ctx) => this.onPlayed(event, ctx) });
    this.demo = new AutoDemo(this, this.meta.auto, { getJson, postJson, describe });
    this.bindControls();
    try {
      await this.openSession(null);
      this.chat.greet(this.mode);
      this.setBusy(false);
    } catch (error) {
      this.chat.addBot(el("p", null, describe(error)), { error: true });
    }
  }

  // ---------- sesi ----------

  async openSession(previous) {
    const data = await postJson("/api/session", { previous, no_llm: this.forceNoLlm });
    this.session = data.session_id;
    this.mode = data.mode;
    const chip = $("#mode");
    chip.classList.toggle("groq", this.mode === "groq");
    chip.textContent = this.mode === "groq" ? "Mode: Groq membaca kalimat" : "Mode: tanpa LLM (formulir)";
    chip.title = this.mode === "groq"
      ? "Groq hanya mengubah kalimat menjadi 11 atribut; angka dan kategori dari Random Forest dan aturan triase."
      : "Tanpa Groq: kirim data lewat formulir atau pasien contoh.";
  }

  async newConsultation() {
    if (this.demo && this.demo.running) await this.demo.stop("", { quiet: true });
    if (this.controller) this.controller.abort();
    this.player.clear();
    this.chat.clear();
    this.lastTurn = null;
    this.replaying = false;
    this.setBusy(true);
    if (this.reportDialog.dialog.open) this.reportDialog.dialog.close();
    try {
      await this.openSession(this.session);
      this.chat.greet(this.mode);
    } catch (error) {
      this.chat.addBot(el("p", null, describe(error)), { error: true });
    }
    this.setBusy(false);
    if (this.page === "konsultasi") $("#composer-input").focus();
  }

  // ---------- giliran ----------

  demoRunning() {
    return Boolean(this.demo && this.demo.running);
  }

  canSend() {
    return Boolean(this.session) && !this.busy && !this.demoRunning();
  }

  // Selama demo, kotak chat dan tombol dipakai demo; hanya Stop Demo, menu halaman, dan tempo yang aktif.
  setBusy(flag) {
    this.busy = flag;
    const demo = this.demoRunning();
    const locked = flag || demo;
    $("#composer-send").disabled = locked;
    $("#composer-input").readOnly = demo;
    for (const node of document.querySelectorAll("[data-quick], [data-lock]")) node.disabled = locked;
    $("#btn-replay").disabled = locked || !this.lastTurn;
    $("#btn-demo").disabled = !this.session || (flag && !demo);
    document.body.classList.toggle("busy", flag);
    document.body.classList.toggle("demo", demo);
  }

  sendChat(text) {
    const message = text.trim();
    if (!message || !this.canSend()) return false;
    this.chat.addUser(message);
    this.runTurn("/api/chat", { message });
    return true;
  }

  sendAnswer(values, dontKnow) {
    if (!this.canSend()) return false;
    this.chat.addUser(this.chat.formSummary(values, dontKnow));
    this.runTurn("/api/answer", { fields: values, dont_know: dontKnow });
    return true;
  }

  runExample(example) {
    if (!this.canSend()) return false;
    this.chat.addUser(example.prompt || `Jalankan pasien contoh: ${example.label}`);
    this.runTurn("/api/answer", { example_id: example.id });
    return true;
  }

  // source untuk Klinik: "chat" (lanjutan percakapan), "example", atau "demo" (pasien demo baru).
  // Hasil: event giliran ini, atau undefined jika giliran dibatalkan.
  async runTurn(url, body, source = body.example_id ? "example" : "chat") {
    this.setBusy(true);
    this.chat.beginTurn();
    const controller = new AbortController();
    this.controller = controller;
    const events = [];
    this.turnEvents = events;
    let finished = false;
    const push = (event) => {
      events.push(event);
      if (event.type === "done") finished = true;
      this.player.push(event);
    };
    // Event lokal untuk Klinik: chat melanjutkan pasien yang menunggu; pasien contoh selalu pasien baru.
    push({ type: "turn_start", source });
    try {
      await streamEvents(url, { session_id: this.session, ...body }, push, controller.signal);
      if (!finished && !controller.signal.aborted) {
        push({ type: "error", code: "failed", message: "Koneksi ke server terputus sebelum giliran selesai." });
        push({ type: "done", ok: false, path: [], functions: [], exit: false });
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && error.status === 404) {
        try {
          await this.openSession(null);
        } catch {
          // pesan kesalahan di bawah tetap ditampilkan
        }
      }
      push({ type: "error", code: "http", message: describe(error) });
      push({ type: "done", ok: false, path: [], functions: [], exit: false });
    } finally {
      if (this.controller === controller) this.controller = null;
    }
    return controller.signal.aborted ? undefined : events;
  }

  // Dipanggil pemutar setelah event benar-benar tampil (urutan sama dengan chat dan Monitor Pasien).
  onPlayed(event, ctx) {
    if (event.type !== "done") return null;
    if (ctx.replay) {
      this.replaying = false;
      this.setBusy(false);
      return null;
    }
    const turn = this.chat.turn;
    if (event.exit && turn && turn.result) this.prefetchReport(turn);
    if (event.path && event.path.length) this.lastTurn = this.turnEvents.slice();
    this.setBusy(false);
    return null;
  }

  replay() {
    if (this.busy || !this.lastTurn) return;
    this.replaying = true;
    this.setBusy(true);
    for (const view of this.player.views) if (view.prepareReplay) view.prepareReplay();
    for (const event of this.lastTurn) this.player.push(event, true);
  }

  // ---------- laporan ----------

  async prefetchReport(turn) {
    try {
      turn.report = await getJson(`/api/report/${encodeURIComponent(this.session)}`);
    } catch {
      turn.report = null;
    }
  }

  async openReport(turn, opener) {
    if (!turn.report) {
      try {
        turn.report = await getJson(`/api/report/${encodeURIComponent(this.session)}`);
      } catch (error) {
        this.chat.addBot(el("p", null, describe(error)), { error: true });
        return;
      }
    }
    this.reportDialog.show(turn.report, opener);
  }

  // ---------- kontrol halaman ----------

  useSample(text) {
    const input = $("#composer-input");
    input.value = text;
    input.focus();
  }

  openForm() {
    if (this.busy) return;
    this.chat.openFullForm();
  }

  bindControls() {
    const input = $("#composer-input");
    $("#composer").addEventListener("submit", (event) => {
      event.preventDefault();
      if (this.sendChat(input.value)) input.value = "";
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        $("#composer").requestSubmit();
      }
    });
    const quick = {
      cek: () => this.chat.showCheckRisk(this.mode),
      form: () => this.openForm(),
      kategori: () => this.chat.showCategories(),
      istilah: () => this.chat.showGlossary(),
    };
    for (const node of document.querySelectorAll("[data-quick]")) {
      node.addEventListener("click", () => {
        if (!this.busy) quick[node.dataset.quick]();
      });
    }
    $("#btn-new").addEventListener("click", () => this.newConsultation());
    $("#btn-demo").addEventListener("click", () => (this.demoRunning() ? this.demo.stop() : this.demo.start()));
    $("#btn-replay").addEventListener("click", () => this.replay());
    for (const node of document.querySelectorAll(".speed-btn")) {
      node.addEventListener("click", () => {
        this.player.speed = Number(node.dataset.speed);
        for (const other of document.querySelectorAll(".speed-btn")) {
          other.setAttribute("aria-pressed", String(other.dataset.speed === node.dataset.speed));
        }
      });
    }
    for (const node of document.querySelectorAll(".toggle-btn")) {
      node.addEventListener("click", () => this.setClinicView(node.dataset.view));
    }
    window.addEventListener("hashchange", () => this.route());
    this.route();
  }

  // ---------- halaman (hash) ----------

  showPage(name) {
    if (window.location.hash === `#${name}`) this.route();
    else window.location.hash = name;
  }

  route() {
    const wanted = window.location.hash.slice(1);
    const name = PAGES.includes(wanted) ? wanted : "konsultasi";
    this.page = name;
    document.body.dataset.page = name;
    for (const page of document.querySelectorAll(".page")) page.hidden = page.dataset.page !== name;
    for (const link of document.querySelectorAll(".nav-link")) {
      if (link.dataset.page === name) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    this.updateVisibility();
  }

  setClinicView(view) {
    this.clinicView = view === "diagram" ? "diagram" : "3d";
    $("#view-clinic").hidden = this.clinicView !== "3d";
    $("#view-clinic-diagram").hidden = this.clinicView !== "diagram";
    for (const node of document.querySelectorAll(".toggle-btn")) {
      node.setAttribute("aria-pressed", String(node.dataset.view === this.clinicView));
    }
    this.updateVisibility();
  }

  // Klinik 3D hanya merender saat halamannya tampil; Populasi dimuat saat halamannya dibuka.
  updateVisibility() {
    if (this.clinic) this.clinic.setVisible(this.page === "klinik" && this.clinicView === "3d");
    if (this.population) this.population.setVisible(this.page === "populasi");
  }
}

const app = new App();
window.supermen = app; // untuk pemeriksaan di konsol / uji browser
app.start();
