// HUD halaman Klinik 3D (melayang, semi-transparan): pasien aktif (nama samaran, fiktif), agen
// yang sedang bekerja, dan kategori hasil. Laci "Log agen" (bisa dilipat) berisi pesan antaragen
// terakhir. Isi hanya dari event SSE giliran (State graph), sama dengan chat.
import { categoryBadge, el, nt } from "./ui.js";

const LOG_KEEP = 40;

export class ClinicHud {
  constructor(root, log, drawer, { categories }) {
    this.root = root;
    this.log = log;
    this.summary = drawer.querySelector("summary");
    this.categoryLabels = Object.fromEntries(categories.map((c) => [c.name, c.label]));
    const field = (label) => {
      const value = el("span", { class: "hud-value" }, "-");
      return { value, node: el("div", { class: "hud-row" }, nt(el("span", { class: "hud-label" }, label)), value) };
    };
    this.patient = field("Pasien aktif");
    this.agent = field("Agen aktif");
    this.category = field("Kategori");
    this.root.replaceChildren(this.patient.node, this.agent.node, this.category.node);
    this.reset();
  }

  handle(event, ctx) {
    switch (event.type) {
      case "agent_start":
        this.agent.value.replaceChildren(nt(el("strong", null, event.label)), event.back_edge && event.loop ? ` · ↺ ${event.loop}` : "");
        this.root.classList.add("live");
        break;
      case "card_update":
        if (event.patient_id) {
          this.patient.value.replaceChildren(nt(el("strong", null, event.patient_id)), event.name ? ` · ${event.name}` : "");
          if (event.fields && event.fields.kategori && event.fields.kategori.value === "-") this.category.value.replaceChildren("-");
        }
        break;
      case "agent_message":
        if (!ctx.replay) this.addLog(event);
        break;
      case "result":
        this.category.value.replaceChildren(categoryBadge(event.category, this.categoryLabels[event.category], true),
          event.probability_text ? ` ${event.probability_text}` : "");
        break;
      case "done":
        this.agent.value.replaceChildren(event.stopped ? "dihentikan" : event.ok === false ? "gagal" : "-");
        this.root.classList.remove("live");
        break;
      default:
        break;
    }
    return null;
  }

  addLog(event) {
    this.log.append(el("li", { class: "log-item" },
      nt(el("strong", null, `${event.step}. ${event.sender_label} → ${event.receiver_label}`)),
      event.round > 0 && event.loop ? nt(el("span", { class: "log-loop" }, ` ↺ ${event.loop}`)) : null,
      el("span", { class: "log-text" }, event.text)));
    while (this.log.children.length > LOG_KEEP) this.log.firstElementChild.remove();
    this.summary.textContent = `Log agen (${this.log.children.length})`;
    this.log.scrollTop = this.log.scrollHeight;
  }

  reset() {
    this.patient.value.replaceChildren("-");
    this.agent.value.replaceChildren("-");
    this.category.value.replaceChildren("-");
    this.root.classList.remove("live");
    this.log.replaceChildren();
    this.summary.textContent = "Log agen";
  }
}
