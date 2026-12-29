// Pengetik demo otomatis: ketik pesan skrip per karakter, lalu kirim trigger "sent".
// Waktu diatur di browser; Python hanya menerima aba-aba dan menjalankan graph asli.
// hold_ms: jangan kirim sebelum waktu ini lewat (jeda antarpanggilan Groq / tunggu batas 429).
// direct: data dikirim langsung ke graph supermen (tanpa chatbot), tidak diketik per huruf.
const instances = new WeakMap();

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector(".at");
  if (!root || !data) return;
  let s = instances.get(parentElement);
  if (!s || s.stepId !== data.step_id) {
    if (s) clearTimeout(s.timer);
    s = {
      stepId: data.step_id, idx: 0, started: false, sent: false, timer: 0,
      holdUntil: Date.now() + (data.hold_ms || 0),
    };
    instances.set(parentElement, s);
  }
  s.data = data;
  s.trigger = setTriggerValue;

  const textEl = root.querySelector(".at-text");
  const labelEl = root.querySelector(".at-label");

  function holdLeft() {
    return Math.max(0, s.holdUntil - Date.now());
  }

  function render() {
    const d = s.data;
    const typing = d.phase === "typing" && !s.sent;
    const typed = d.direct ? s.started : s.idx >= d.text.length;
    const holding = typing && typed && holdLeft() > 0;
    root.classList.toggle("paused", Boolean(d.paused));
    root.classList.toggle("idle", !typing);
    root.classList.toggle("ready", typing && typed);
    root.classList.toggle("holding", holding);
    root.dataset.phase = d.phase;
    labelEl.textContent = d.paused ? "Dijeda · " + d.label : d.label;
    if (typing && !d.direct) {
      textEl.classList.remove("hint");
      textEl.textContent = d.text.slice(0, s.idx);
    } else if (typing) {
      textEl.classList.add("hint");
      textEl.textContent = "Data pasien dikirim langsung ke sistem (tanpa chatbot): " + d.text;
    } else {
      textEl.classList.add("hint");
      textEl.textContent = d.phase === "animating"
        ? "Balasan diterima. Menunggu pasien selesai di denah..."
        : d.phase === "selesai"
          ? "Demo otomatis selesai."
          : "Pesan terkirim, menunggu balasan Supermen...";
    }
    if (holding) labelEl.textContent = `${d.hold_label} ${Math.ceil(holdLeft() / 1000)} dtk · ${d.label}`;
  }

  function send() {
    if (s.data.paused || s.sent) { render(); return; }
    if (holdLeft() > 0) {
      render();
      s.timer = setTimeout(send, Math.min(1000, holdLeft()));
      return;
    }
    s.sent = true;
    render();
    s.trigger("sent", s.stepId);
  }

  function tick() {
    const d = s.data;
    clearTimeout(s.timer);
    if (d.paused || d.phase !== "typing" || s.sent) { render(); return; }
    if (!s.started) {
      // jeda baca dulu (ringkasan pasien sebelumnya), baru mulai mengetik / mengirim
      render();
      s.timer = setTimeout(() => {
        s.started = true;
        tick();
      }, d.delay_ms);
      return;
    }
    if (!d.direct && s.idx < d.text.length) {
      s.idx += 1;
      render();
      // jeda sedikit lebih lama setelah tanda baca, agar terasa seperti orang mengetik
      const ch = d.text[s.idx - 1];
      s.timer = setTimeout(tick, /[,.?]/.test(ch) ? d.char_ms * 4 : d.char_ms);
      return;
    }
    render();
    s.timer = setTimeout(send, d.send_ms);
  }

  tick();
  return () => clearTimeout(s.timer);
}
