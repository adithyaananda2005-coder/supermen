// Pesan antaragen di chat Konsultasi, sebagai gelembung chat. Sinkron dengan denah lewat
// event window (tanpa jaringan):
//   denah -> "supermen-hw"      {key, t}: waktu denah saat ini untuk giliran `key`
//   log   -> "supermen-hw-seek" {key, t}: lompat ke langkah ini
// window.__supermenHw menyimpan posisi terakhir, untuk log yang dipasang setelah denah.
// data.hold (id balasan): kartu hasil balasan ini ditahan di Python sampai pasien keluar;
// log mengirim trigger "done" saat denah mencapai akhir (data.end), atau setelah batas
// waktu aman (durasi animasi + 3 detik) jika denah tidak pernah mengirim posisinya.
const instances = new WeakMap();
const FALLBACK_MS = 1500;   // tanpa denah yang cocok (mis. mode Validasi populasi): tampilkan semua
const HOLD_EXTRA_MS = 3000;

function el(tag, cls, parent, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

function avatar(color) {
  const NS = "http://www.w3.org/2000/svg"; // namespace XML SVG, bukan permintaan jaringan
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  const head = document.createElementNS(NS, "circle");
  head.setAttribute("cx", "8"); head.setAttribute("cy", "5.6"); head.setAttribute("r", "3"); head.setAttribute("fill", "#F1C9A5");
  const body = document.createElementNS(NS, "path");
  body.setAttribute("d", "M2.6 15c0-3.3 2.4-5.6 5.4-5.6s5.4 2.3 5.4 5.6z"); body.setAttribute("fill", "#FFFFFF");
  svg.append(body, head);
  const wrap = document.createElement("div");
  wrap.className = "al-av";
  wrap.style.background = color || "#5D7D9A";
  wrap.appendChild(svg);
  return wrap;
}

function scrollChat(node0) {
  // Gulir kolom chat (wadah ber-overflow terdekat) agar gelembung terbaru terlihat.
  let node = node0.getRootNode().host || null;
  while (node && node !== document.body) {
    const style = getComputedStyle(node);
    if (/(auto|scroll)/.test(style.overflowY) && node.scrollHeight > node.clientHeight + 2) {
      const box = node.getBoundingClientRect();
      const r = node0.getBoundingClientRect();
      if (r.bottom > box.bottom - 8 || r.top < box.top + 8) {
        node.scrollTop += r.bottom - box.bottom + 16;
      }
      return;
    }
    node = node.parentElement;
  }
}

function scrollChatEnd(node0) {
  // Kartu hasil baru tampil (Python melepas `hold`): gulir chat ke paling bawah.
  let node = node0.getRootNode().host || null;
  while (node && node !== document.body) {
    const style = getComputedStyle(node);
    if (/(auto|scroll)/.test(style.overflowY) && node.scrollHeight > node.clientHeight + 2) {
      // Bagian atas kartu hasil terbaru di atas area chat (kategori dan probabilitas terlihat).
      const cards = node.querySelectorAll('[class*="st-key-card_"]');
      const card = cards[cards.length - 1];
      if (card) node.scrollTop += card.getBoundingClientRect().top - node.getBoundingClientRect().top - 12;
      else node.scrollTop = node.scrollHeight;
      return;
    }
    node = node.parentElement;
  }
}

function revealScroll(root) {
  // Kartu hasil dirender Streamlit sesudah komponen ini: tunggu sebentar lalu gulir.
  for (const ms of [250, 900]) setTimeout(() => scrollChatEnd(root), ms);
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".al");
  if (!root || !data) return;
  const rows = data.rows || [];
  const signature = JSON.stringify([data.map_key, data.live, rows.length, rows.map((r) => r.at)]);
  const existing = instances.get(parentElement);
  if (existing && existing.signature === signature) {
    if (data.open && !existing.opened) { root.open = true; existing.opened = true; }
    if (data.reveal && root.open) revealScroll(root);
    existing.hold = data.hold || null;
    return existing.cleanup;   // Streamlit memakai cleanup dari run terakhir saat unmount
  }
  if (existing) existing.cleanup();

  root.querySelector(".al-title").textContent = data.title || "Percakapan agen";
  root.querySelector(".al-count").textContent = `(${rows.length} pesan)`;
  root.open = Boolean(data.open);
  const list = root.querySelector(".al-list");
  list.replaceChildren();
  const items = rows.map((r) => {
    const li = el("li", "al-msg", list);
    li.style.setProperty("--k", r.color);
    li.dataset.step = String(r.step);
    li.appendChild(avatar(r.uniform));
    const bubble = el("div", "al-bubble", li);
    el("div", "al-name", bubble, r.sender);
    el("div", "al-to", bubble, "→ " + r.receiver);
    el("div", "al-text", bubble, r.text);
    const tags = el("div", "al-tags", bubble);
    el("span", "al-chip", tags, r.kind_label);
    if (r.round > 0) el("span", "al-loop", tags, `↺ putaran ${r.round}`);
    if (data.map_key && r.at !== null && r.at !== undefined) {
      li.classList.add("seekable");
      li.tabIndex = 0;
      li.title = "Lompat ke langkah ini di denah";
      const seek = () => window.dispatchEvent(new CustomEvent("supermen-hw-seek", { detail: { key: data.map_key, t: r.at + 0.01 } }));
      li.addEventListener("click", seek);
      li.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); seek(); } });
    }
    return li;
  });
  // Indikator "sedang mengetik" untuk gelembung berikutnya (pengirimnya sudah diketahui).
  const typing = el("li", "al-typing", list);
  const typingAv = avatar("#5D7D9A");
  typing.appendChild(typingAv);
  const typingBubble = el("div", "al-bubble", typing);
  const typingName = el("span", "", typingBubble, "");
  const dots = el("span", "al-dots", typingBubble);
  el("i", "", dots); el("i", "", dots); el("i", "", dots);
  typing.hidden = true;

  const state = { signature, cleanup: null, opened: root.open, hold: data.hold || null, fired: false };
  const end = Number(data.end) || 0;
  function fire() {
    if (!state.hold || state.fired) return;
    state.fired = true;
    if (component.setTriggerValue) component.setTriggerValue("done", state.hold);
  }

  let shown = -1;
  let synced = false;
  function apply(t) {
    let count = 0;
    for (const r of rows) if (r.at === null || r.at === undefined || t >= r.at) count++;
    if (count === shown) return;
    const growing = count > shown && shown >= 0;
    items.forEach((li, i) => {
      const visible = i < count;
      if (visible && li.hidden && growing) li.classList.add("enter");
      li.hidden = !visible;
      li.classList.toggle("now", data.live && i === count - 1 && count < rows.length);
    });
    const next = rows[count];
    typing.hidden = !(data.live && next);
    if (next) {
      typingAv.style.background = next.uniform || "#5D7D9A";
      typingName.textContent = `${next.sender} sedang mengetik`;
    }
    shown = count;
    if (growing && root.open) scrollChat(typing.hidden ? items[count - 1] : typing);
  }
  const showAll = () => apply(Infinity);
  const onProgress = (ev) => {
    if (!ev.detail || ev.detail.key !== data.map_key) return;
    synced = true;
    apply(ev.detail.t);
    if (end && ev.detail.t >= end) fire();
  };

  let timer = 0;
  let holdTimer = 0;
  if (data.live && data.map_key) {
    const last = window.__supermenHw;
    if (last && last.key === data.map_key) {
      synced = true;
      apply(last.t);
      if (end && last.t >= end) fire();
    } else apply(-1);
    window.addEventListener("supermen-hw", onProgress);
    timer = setTimeout(() => { if (!synced) showAll(); }, FALLBACK_MS);
  } else {
    showAll();
  }
  if (state.hold && !state.fired) {
    // Batas waktu aman: denah tidak pernah mengirim posisinya (gagal dimuat / mode lain).
    const first = rows.length && rows[0].at !== null && rows[0].at !== undefined ? rows[0].at : 0;
    const duration = Math.max(0, end - first) * 1000;
    holdTimer = setTimeout(() => { if (!synced) { showAll(); fire(); } }, duration + HOLD_EXTRA_MS);
  }
  const cleanup = () => {
    clearTimeout(timer);
    clearTimeout(holdTimer);
    window.removeEventListener("supermen-hw", onProgress);
    if (instances.get(parentElement) === state) instances.delete(parentElement);
  };
  state.cleanup = cleanup;
  instances.set(parentElement, state);
  if (data.reveal && root.open) revealScroll(root);
  return cleanup;
}
