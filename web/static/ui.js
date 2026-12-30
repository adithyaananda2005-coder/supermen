// Pembantu DOM kecil tanpa pustaka luar. Teks selalu lewat node teks (tanpa HTML mentah),
// dan gaya dinamis hanya lewat variabel CSS (CSSOM), sesuai CSP style-src 'self'.
export const SVG_NS = "http://www.w3.org/2000/svg"; // namespace XML, bukan alamat yang diunduh

function apply(node, attrs) {
  if (!attrs) return node;
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.setAttribute("class", value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "vars") for (const [name, v] of Object.entries(value)) node.style.setProperty(name, v);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  return node;
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

export function el(tag, attrs, ...children) {
  return append(apply(document.createElement(tag), attrs), children);
}

export function svg(tag, attrs, ...children) {
  return append(apply(document.createElementNS(SVG_NS, tag), attrs), children);
}

// Judul dan label penting tidak boleh diterjemahkan otomatis oleh browser.
export function nt(node) {
  node.classList.add("notranslate");
  node.setAttribute("translate", "no");
  return node;
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

export function dots() {
  return el("span", { class: "dots", "aria-hidden": "true" }, el("i"), el("i"), el("i"));
}

export function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "-";
  return String(value).replace(".", ",");
}

// Angka di formulir: koma atau titik desimal ("1,9" atau "1.9"). Pola titik ribuan
// ("265.000") ditolak sebagai format ragu, supaya nilai tidak terbaca 1000 kali lebih kecil.
// Rentang tidak diperiksa di sini: nilai mustahil tetap dikirim ke Agen Penerima (REVIEW).
export function parseNumber(text) {
  const raw = String(text ?? "").trim().replace(/\s+/g, "");
  if (!raw) return { empty: true };
  if (/^[1-9]\d{0,2}(\.\d{3})+$/.test(raw)) return { error: "Format ragu: tulis tanpa titik ribuan (265000) atau pakai koma desimal (1,9)." };
  if (!/^-?\d+([.,]\d+)?$/.test(raw)) return { error: "Tulis angka saja, misalnya 1,9." };
  return { value: Number(raw.replace(",", ".")) };
}

export const CATEGORY_ICON = { HIGH: "▲", UNCERTAIN: "◆", LOW: "▼", REVIEW: "■" };
export const CATEGORY_CLASS = { HIGH: "cat-high", UNCERTAIN: "cat-unc", LOW: "cat-low", REVIEW: "cat-rev" };

// Badge kategori: ikon + label + nama kategori, misalnya "▲ RISIKO TINGGI · HIGH".
export function categoryBadge(name, label, small = false) {
  const cls = `badge ${CATEGORY_CLASS[name] || ""}${small ? " badge-sm" : ""}`;
  return nt(el("span", { class: cls },
    el("span", { "aria-hidden": "true" }, CATEGORY_ICON[name] || "•"),
    ` ${String(label || name).toUpperCase()} · ${name}`));
}

// Ikon orang sederhana untuk avatar agen (dekoratif).
export function personIcon() {
  return svg("svg", { viewBox: "0 0 16 16", "aria-hidden": "true", focusable: "false" },
    svg("path", { d: "M2.6 15c0-3.3 2.4-5.6 5.4-5.6s5.4 2.3 5.4 5.6z", fill: "#FFFFFF" }),
    svg("circle", { cx: "8", cy: "5.6", r: "3", fill: "#F1C9A5" }));
}

export function heartIcon() {
  return svg("svg", { viewBox: "0 0 32 32", "aria-hidden": "true", focusable: "false" },
    svg("path", { d: "M16 28.5 4.6 17.4A7.2 7.2 0 0 1 14.8 7.2L16 8.4l1.2-1.2a7.2 7.2 0 0 1 10.2 10.2Z" }));
}

export function agentVars(agent) {
  const colors = (agent && agent.colors) || {};
  return { "--a-fill": colors.fill || "#FBF3EF", "--a-border": colors.border || "#6B5753", "--a-text": colors.text || "#2A1A1A" };
}

export function agentChip(agent) {
  return nt(el("span", { class: "agent-chip", vars: agentVars(agent), title: agent ? agent.task : "" },
    agent ? agent.label : ""));
}

export function agentAvatar(agent) {
  return el("span", { class: "agent-avatar", vars: agentVars(agent), "aria-hidden": "true" }, personIcon());
}
