// Pemutar event: event SSE satu giliran diputar berurutan ke semua tampilan (chat, Monitor
// pasien, Diagram, Klinik 3D) dengan tempo 1×, 2×, atau 4×. Server sudah selesai lebih
// dulu; tempo ini hanya agar pengguna bisa mengikuti kerja agen langkah demi langkah.
// "Ulangi perjalanan" memutar lagi event giliran terakhir ke tampilan visual saja (ctx.replay),
// tanpa memanggil server.
import { sleep } from "./ui.js";

// Waktu dasar per event pada 1× (ms). Satu langkah agen ±2,5 detik, sama dengan denah Streamlit.
export const PACE_MS = { agent_start: 700, agent_message: 1200, card_update: 350, agent_end: 250 };

export class Player {
  constructor() {
    this.views = [];
    this.queue = [];
    this.speed = 1;
    this.generation = 0;
    this.active = false;
    this.waiters = [];
  }

  add(view) {
    this.views.push(view);
    return view;
  }

  push(event, replay = false) {
    this.queue.push({ event, replay });
    if (!this.active) this.run(this.generation);
  }

  async run(generation) {
    this.active = true;
    while (this.queue.length && generation === this.generation) {
      const { event, replay } = this.queue.shift();
      const ctx = { replay, speed: this.speed };
      const waits = [];
      for (const view of this.views) {
        try {
          const result = view.handle ? view.handle(event, ctx) : null;
          if (result && typeof result.then === "function") waits.push(result);
        } catch (error) {
          console.error("Tampilan gagal memutar event", event.type, error);
        }
      }
      const pace = PACE_MS[event.type];
      if (pace) waits.push(sleep(pace / this.speed));
      if (waits.length) await Promise.all(waits);
    }
    if (generation === this.generation) {
      this.active = false;
      this.release();
    }
  }

  // Selesai saat antrean kosong dan event terakhir sudah diputar.
  idle() {
    if (!this.active && !this.queue.length) return Promise.resolve();
    return new Promise((resolve) => this.waiters.push(resolve));
  }

  release() {
    const waiters = this.waiters;
    this.waiters = [];
    for (const resolve of waiters) resolve();
  }

  // Stop demo: buang event yang belum diputar, tampilan tetap seperti sekarang.
  // Hasil true jika ada giliran yang belum selesai diputar (event "done"-nya ikut terbuang).
  flush() {
    const pending = this.active || this.queue.length > 0;
    this.generation += 1;
    this.queue.length = 0;
    this.active = false;
    this.release();
    return pending;
  }

  // Pasien Baru: buang antrean dan kosongkan semua tampilan.
  clear() {
    this.generation += 1;
    this.queue.length = 0;
    this.active = false;
    for (const view of this.views) if (view.reset) view.reset();
    this.release();
  }
}
