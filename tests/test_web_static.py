"""Uji file statis web Supermen: aset lokal saja, CSP, teks wajib, notranslate, kontras warna.

Browser tidak boleh membuat request internet: tidak ada URL luar, tidak ada skrip/gaya
inline (CSP default-src 'self'), dan semua file yang dirujuk ada di web/static.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.web_fakes import TableLLM
from web import content
from web.server import CSP, STATIC_DIR, create_app

SVG_NS = "http://www.w3.org/2000/svg"   # namespace XML, bukan alamat yang diunduh
OWN_FILES = sorted(p for p in STATIC_DIR.rglob("*")
                   if p.is_file() and "vendor" not in p.relative_to(STATIC_DIR).parts)
TEXT_FILES = [p for p in OWN_FILES if p.suffix in {".html", ".css", ".js", ".svg"}]
JS_FILES = [p for p in OWN_FILES if p.suffix == ".js"]
BANNED = ("dokter", "pusing", "mual", "obat", "resep obat", "medication", "health info", "gejala")
QUICK = ["Cek risiko pasien", "Isi formulir", "Arti kategori", "Istilah jantung"]
PAGES = [("konsultasi", "Konsultasi"), ("klinik", "Klinik 3D"), ("populasi", "Populasi"), ("alur", "Alur 6 Agen")]
# Label web referensi dan baris merah peringatan darurat tidak boleh muncul lagi (C7).
OLD_LABELS = ("Cara kerja agen", "Kartu pasien", "Putar simulasi", "Stop simulasi", "Konsultasi baru",
              "Lihat seluruh klinik", "Putar ulang", "Pintu Masuk", "Lobi Poli", "Lobi")


class Node:
    def __init__(self, tag, attrs, parent):
        self.tag, self.attrs, self.parent = tag, dict(attrs), parent
        self.children, self.text = [], []

    def classes(self):
        return set((self.attrs.get("class") or "").split())

    def all_text(self):
        parts = list(self.text)
        for child in self.children:
            parts.append(child.all_text())
        return " ".join(" ".join(parts).split())

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class Tree(HTMLParser):
    VOID = {"meta", "link", "input", "br", "img", "hr", "source", "path", "circle", "rect", "line",
            "polyline", "polygon", "ellipse"}

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.current = self.root
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.current)
        self.current.children.append(node)
        if tag not in self.VOID:
            self.current = node

    def handle_startendtag(self, tag, attrs):
        self.current.children.append(Node(tag, attrs, self.current))

    def handle_endtag(self, tag):
        node = self.current
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.current = node.parent

    def handle_data(self, data):
        self.current.text.append(data)

    def find(self, predicate):
        return [node for node in self.root.walk() if node.tag != "#root" and predicate(node)]


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(llm=TableLLM())) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def html():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tree(html):
    return Tree(html)


def no_translate(node):
    return "notranslate" in node.classes() and node.attrs.get("translate") == "no"


# ---------- penyajian ----------

def test_halaman_utama_dilayani_dengan_csp_dan_mime_benar(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["content-security-policy"] == CSP
    assert "default-src 'self'" in CSP and "unsafe-inline" not in CSP and "unsafe-eval" not in CSP
    assert page.headers["x-content-type-options"] == "nosniff"
    for path in JS_FILES:
        response = client.get("/" + path.relative_to(STATIC_DIR).as_posix())
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/javascript"), path
    css = client.get("/app.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")


def test_file_yang_dirujuk_ada_dan_terlayani(client, tree):
    refs = [n.attrs.get("src") or n.attrs.get("href") for n in tree.find(lambda n: n.tag in ("script", "link"))]
    assert refs, "index.html tidak merujuk file apa pun"
    for ref in refs:
        assert not ref.startswith(("http:", "https:", "//")), ref
        assert (STATIC_DIR / ref.lstrip("./")).is_file(), ref
        assert client.get("/" + ref.lstrip("./")).status_code == 200, ref
    for path in JS_FILES:
        text = path.read_text(encoding="utf-8")
        for spec in re.findall(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["']([^"']+)["']""", text):
            assert spec.startswith("./"), f"{path.name}: import {spec} harus file lokal relatif"
            assert (path.parent / spec).resolve().is_file(), f"{path.name}: {spec} tidak ada"


# ---------- 0 request internet ----------

def test_tidak_ada_url_luar_di_file_sendiri():
    assert TEXT_FILES, "web/static kosong"
    for path in TEXT_FILES:
        text = path.read_text(encoding="utf-8")
        urls = re.findall(r"""(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s"'`)<>]*""", text)
        outside = [u for u in urls if u not in (SVG_NS, "//" + SVG_NS.split("//", 1)[1])]
        assert not outside, f"{path.name}: {outside}"
        assert not re.search(r"@import|url\(\s*['\"]?(?:https?:)?//", text), path.name
        assert "WebSocket(" not in text and "EventSource(" not in text, path.name


def test_tanpa_skrip_gaya_atau_handler_inline(tree):
    scripts = tree.find(lambda n: n.tag == "script")
    assert scripts and all(n.attrs.get("src") and n.attrs.get("type") == "module" for n in scripts)
    assert not tree.find(lambda n: n.tag == "style")
    assert not tree.find(lambda n: "style" in n.attrs)
    assert not tree.find(lambda n: any(a.startswith("on") for a in n.attrs))
    for path in JS_FILES:
        text = path.read_text(encoding="utf-8")
        assert "innerHTML" not in text and "outerHTML" not in text, f"{path.name}: pakai textContent"
        assert 'setAttribute("style"' not in text and "insertAdjacentHTML" not in text, path.name
        assert "eval(" not in text and "new Function(" not in text, path.name


# ---------- teks wajib ----------

def test_penafian_satu_baris_footer_tanpa_igd(html, tree):
    footer = tree.find(lambda n: n.tag == "footer")
    assert len(footer) == 1 and footer[0].all_text() == content.FOOTER
    assert content.FOOTER == "Simulasi akademik · Dataset UCI Heart Failure (299 pasien) · Bukan alat diagnosis"
    assert not tree.find(lambda n: "warning" in n.classes() or "disclaimer" in n.classes())
    assert "Penafian" not in html and not hasattr(content, "WARNING")
    assert tree.find(lambda n: n.tag == "html")[0].attrs.get("lang") == "id"


def web_sources():
    web_dir = STATIC_DIR.parent
    tests = sorted(Path(__file__).parent.glob("test_web_*.py")) + [Path(__file__).parent / "web_fakes.py"]
    return [*TEXT_FILES, *sorted(web_dir.glob("*.py")), *tests]


def test_tidak_ada_teks_igd_119_dan_label_lama():
    this_file = Path(__file__).resolve()
    for path in web_sources():
        text = path.read_text(encoding="utf-8")
        if path.resolve() == this_file:
            text = text.split("OLD_LABELS = (", 1)[0]   # daftar larangan di file ini sendiri
        assert not re.search(r"\bIGD\b|\b119\b", text), path.name
        for label in OLD_LABELS:
            assert not re.search(rf"\b{re.escape(label)}\b", text), (path.name, label)


def test_judul_tombol_dan_panel_wajib(tree):
    assert tree.find(lambda n: n.tag == "h1")[0].all_text() == "Supermen"
    assert tree.find(lambda n: "subtitle" in n.classes())[0].all_text() == "Prioritas risiko pasien gagal jantung"
    headings = [n.all_text() for n in tree.find(lambda n: n.tag == "h2")]
    for title in ("Jalur Detak 6 Agen", "Asisten Jantung Supermen", "Monitor Pasien", "Populasi", "Alur 6 Agen"):
        assert title in headings, title
    by_id = {n.attrs["id"]: n for n in tree.find(lambda n: "id" in n.attrs)}
    assert by_id["btn-demo"].all_text().endswith("Demo Otomatis") and by_id["btn-demo"].tag == "button"
    assert by_id["btn-new"].all_text() == "Pasien Baru"
    assert "Ulangi perjalanan" in by_id["btn-replay"].all_text() and by_id["btn-replay"].tag == "button"
    quick = [n.all_text().rstrip("♥✎◑≡ ") for n in tree.find(lambda n: "data-quick" in n.attrs)]
    assert quick == QUICK
    # Menu halaman (hash): Konsultasi, Klinik 3D, Populasi, Alur 6 Agen; setiap halaman ada.
    links = tree.find(lambda n: "nav-link" in n.classes())
    assert [(n.attrs["data-page"], n.all_text()) for n in links] == PAGES
    assert [n.attrs["href"] for n in links] == [f"#{page}" for page, _ in PAGES]
    pages = {n.attrs["data-page"]: n for n in tree.find(lambda n: "page" in n.classes())}
    assert list(pages) == [page for page, _ in PAGES]
    assert "hidden" not in pages["konsultasi"].attrs and all("hidden" in pages[p].attrs for p in ("klinik", "populasi", "alur"))
    # Konsultasi tanpa Klinik 3D: hanya tautan kecil ke halamannya.
    konsultasi = {n.attrs.get("id") for n in pages["konsultasi"].walk()}
    assert {"pulse", "chat-log", "monitor", "monitor-patient"} <= konsultasi and "view-clinic" not in konsultasi
    link = [n for n in pages["konsultasi"].walk() if n.attrs.get("href") == "#klinik"]
    assert link and link[0].all_text() == "Lihat di Klinik 3D"
    klinik = {n.attrs.get("id") for n in pages["klinik"].walk()}
    assert {"view-clinic", "view-clinic-diagram", "hud", "log-drawer", "agent-log", "btn-replay"} <= klinik
    toggle = [n.all_text() for n in pages["klinik"].walk() if "toggle-btn" in n.classes()]
    assert toggle == ["3D", "Diagram"]
    assert by_id["log-drawer"].tag == "details"
    assert by_id["chat-log"].attrs.get("role") == "log"
    assert by_id["composer-input"].attrs.get("maxlength") == "2000"


def test_notranslate_di_judul_dan_label_penting(tree):
    important = (tree.find(lambda n: n.tag in ("h1", "h2"))
                 + tree.find(lambda n: "subtitle" in n.classes())
                 + tree.find(lambda n: "nav-link" in n.classes() or "toggle-btn" in n.classes())
                 + tree.find(lambda n: n.tag == "summary"))
    assert len(important) >= 1 + 6 + 1 + 4 + 2 + 1
    missing = [n.all_text() for n in important if not no_translate(n)]
    assert not missing, missing


def test_tidak_ada_kata_terlarang_dan_bot_bukan_dokter():
    for path in TEXT_FILES:
        text = path.read_text(encoding="utf-8").lower()
        for word in BANNED:
            assert not re.search(rf"\b{re.escape(word)}", text), f"{path.name}: {word}"


# ---------- tampilan ----------

def css_vars(text):
    root = re.search(r":root\s*\{(.*?)\}", text, re.S).group(1)
    return {name: value.strip().upper() for name, value in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", root)}


def contrast(a, b):
    def lum(hex_color):
        channels = [int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    high, low = sorted((lum(a), lum(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_warna_tema_dan_kategori_sesuai_rancangan():
    colors = css_vars((STATIC_DIR / "app.css").read_text(encoding="utf-8"))
    # Identitas Supermen: kepala merah tua bergradasi, Monitor Pasien gelap.
    assert (colors["--head-from"], colors["--head-to"]) == ("#5A0A0E", "#8E1116")
    assert colors["--mon-bg"] == "#14080A"
    assert colors["--primary"] == "#8E1116"
    css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")
    assert "linear-gradient(100deg, var(--head-from), var(--head-to))" in css
    assert (colors["--cat-high-bg"], colors["--cat-high-fg"]) == ("#7A0E0E", "#FFFFFF")
    assert (colors["--cat-unc-bg"], colors["--cat-unc-fg"]) == ("#F2A900", "#2B1D00")
    assert (colors["--cat-low-bg"], colors["--cat-low-fg"]) == ("#2E7D32", "#FFFFFF")
    assert (colors["--cat-rev-bg"], colors["--cat-rev-fg"]) == ("#546E7A", "#FFFFFF")


@pytest.mark.parametrize("fg,bg", [
    ("--cat-high-fg", "--cat-high-bg"), ("--cat-unc-fg", "--cat-unc-bg"), ("--cat-low-fg", "--cat-low-bg"),
    ("--cat-rev-fg", "--cat-rev-bg"), ("--on-primary", "--primary"), ("--on-primary", "--primary-2"),
    ("--primary", "--surface"), ("--primary", "--bg"), ("--accent-fg", "--accent"), ("--text", "--bg"),
    ("--text", "--surface"), ("--muted", "--bg"), ("--muted", "--surface"), ("--muted", "--surface-2"),
    ("--muted", "--accent"), ("--loop-fg", "--loop-bg"), ("--loop", "--surface"), ("--error-fg", "--error-bg"),
    ("--user-fg", "--user-bg"), ("--focus", "--surface"), ("--mon-text", "--mon-bg"), ("--mon-muted", "--mon-bg"),
    ("--mon-green", "--mon-bg"), ("--mon-amber", "--mon-bg"), ("--mon-muted", "--mon-panel"),
])
def test_kontras_teks_minimal_aa(fg, bg):
    colors = css_vars((STATIC_DIR / "app.css").read_text(encoding="utf-8"))
    assert contrast(colors[fg], colors[bg]) >= 4.5, (fg, bg)


def test_kontras_chip_agen_dari_api_flow(client):
    for agent in client.get("/api/flow").json()["agents"]:
        assert contrast(agent["colors"]["text"], agent["colors"]["fill"]) >= 4.5, agent["name"]


def test_tata_letak_satu_layar_tanpa_scroll_halaman():
    css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")
    # Konsultasi: strip Jalur Detak di atas, chat lebar kiri-tengah, Monitor Pasien kanan; baris bawah
    # dibatasi tinggi layar (chat dan monitor menggulir sendiri, halaman tidak memanjang).
    layout = re.search(r"\.page-konsultasi\s*\{([^}]*)\}", css).group(1)
    assert re.search(r"grid-template-columns:\s*minmax\(0,\s*1fr\)\s+clamp\(", layout)
    assert re.search(r"grid-template-rows:\s*auto\s+minmax\(0,\s*1fr\)", layout)
    assert '"strip strip" "chat monitor"' in layout
    body = re.search(r"\bbody\s*\{([^}]*)\}", css).group(1)
    assert re.search(r"grid-template-rows:\s*auto\s+minmax\(0,\s*1fr\)\s+auto", body)
    assert "overflow: hidden" in body and "100vh" in body
    assert "prefers-reduced-motion" in css


# ---------- Diagram (C3) ----------

def test_diagram_memuat_semua_agen_dan_edge_graph(client):
    source = (STATIC_DIR / "diagram.js").read_text(encoding="utf-8")
    slots = re.search(r"const SLOTS = \{(.*?)\};", source, re.S).group(1)
    names = set(re.findall(r"(\w+): \[\d, \d\]", slots))
    flow = client.get("/api/flow").json()
    assert names == {a["name"] for a in flow["agents"]} | {"__start__", "__end__"}
    for edge in flow["edges"]:
        assert edge["from"] in names and edge["to"] in names, edge
    assert len([e for e in flow["edges"] if e["loop"]]) == 3
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'from "./diagram.js"' in app and "this.player.add(this.diagram)" in app


# ---------- Klinik 3D: Three.js lokal, cadangan 2D, sinkron dengan server ----------

VENDOR_THREE = STATIC_DIR / "vendor" / "three"
IMPORT_SPEC = r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["']([^"']+)["']"""


def test_three_js_lokal_dengan_lisensi_dan_versi(client):
    license_text = (VENDOR_THREE / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("The MIT License") and "three.js authors" in license_text
    core = (VENDOR_THREE / "three.core.js").read_text(encoding="utf-8")
    revision = re.search(r"const REVISION = '(\d+)';", core).group(1)
    version = (VENDOR_THREE / "VERSION").read_text(encoding="utf-8")
    assert version.startswith(f"three.js 0.{revision}.0 (r{revision})")
    assert "Integrity: sha512-" in version and "tanpa CDN" in version
    module = (VENDOR_THREE / "three.module.js").read_text(encoding="utf-8")
    imports = re.findall(r"""^(?:import|export)\b.*?\bfrom\s*["']([^"']+)["']""", module, flags=re.M)
    assert imports and set(imports) == {"./three.core.js"}
    for name in ("three.module.js", "three.core.js"):
        response = client.get(f"/vendor/three/{name}")
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/javascript")



def test_orbitcontrols_lokal_hanya_mengimpor_three_lokal(client):
    controls = (VENDOR_THREE / "OrbitControls.js").read_text(encoding="utf-8")
    imports = re.findall(r"""^import\b.*?\bfrom\s*["']([^"']+)["']""", controls, flags=re.M | re.S)
    assert imports == ["./three.module.js"]
    assert "class OrbitControls" in controls
    assert "OrbitControls.js" in (VENDOR_THREE / "VERSION").read_text(encoding="utf-8")
    response = client.get("/vendor/three/OrbitControls.js")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/javascript")


def test_jalur_detak_dan_monitor_sinkron_dengan_graph(client):
    flow = client.get("/api/flow").json()
    pulse = (STATIC_DIR / "pulse.js").read_text(encoding="utf-8")
    order = re.findall(r'"(\w+)"', re.search(r"export const ORDER = \[([^\]]*)\]", pulse).group(1))
    assert set(order) == {agent["name"] for agent in flow["agents"]} and len(order) == 6
    loop_keys = set(re.findall(r'"(\w+>\w+)"', pulse))
    assert loop_keys == {f"{loop['from']}>{loop['to']}" for loop in flow["loops"]}
    monitor = (STATIC_DIR / "monitor.js").read_text(encoding="utf-8")
    names = set(re.findall(r'"(\w+)"', re.search(r"const VITALS = \[([^\]]*)\]", monitor).group(1)))
    names |= set(re.findall(r'"(\w+)"', re.search(r"const FLAGS = \[([^\]]*)\]", monitor).group(1)))
    assert names == set(content.FEATURES) and "time" not in names
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for view in ("this.monitor", "this.pulse", "this.diagram", "this.clinicDiagram", "this.hud"):
        assert f"this.player.add({view})" in app, view

def test_klinik_memakai_three_lokal_dan_cadangan_2d():
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'import("./vendor/three/three.module.js")' in app and 'import("./vendor/three/OrbitControls.js")' in app
    assert 'from "./clinic3d.js"' in app and "this.player.add(this.clinic)" in app
    assert 'push({ type: "turn_start"' in app
    clinic = (STATIC_DIR / "clinic3d.js").read_text(encoding="utf-8")
    assert 'from "./clinic2d.js"' in clinic and 'getContext("webgl2"' in clinic
    assert "webglcontextlost" in clinic and "dispose()" in clinic
    for path in JS_FILES:
        for spec in re.findall(IMPORT_SPEC, path.read_text(encoding="utf-8")):
            if "three" in spec:
                assert spec in {"./vendor/three/three.module.js", "./vendor/three/OrbitControls.js"}, (path.name, spec)
    # Kamera bisa diputar dan diperbesar, tetapi tidak sampai ke bawah lantai.
    assert "PerspectiveCamera" in clinic and "maxPolarAngle" in clinic and "castShadow" in clinic
    assert "forceContextLoss()" in clinic


def test_klinik_sinkron_dengan_rute_dan_fungsi_server(client):
    import world_trace
    from web.events import STAY_FUNCTIONS

    clinic_js = (STATIC_DIR / "clinic3d.js").read_text(encoding="utf-8")
    stay = re.search(r"const STAY = new Set\(\[([^\]]*)\]\)", clinic_js).group(1)
    assert set(re.findall(r'"(\w+)"', stay)) == STAY_FUNCTIONS
    assert float(re.search(r"const WALK_SPEED = ([\d.]+);", clinic_js).group(1)) == world_trace.WALK_SPEED
    flow = client.get("/api/flow").json()
    clinic = flow["clinic"]
    loop_keys = set(re.findall(r'"(\w+>\w+)": flow\.clinic\.', clinic_js))
    assert loop_keys == {f"{loop['from']}>{loop['to']}" for loop in flow["loops"]}
    agents = {agent["name"] for agent in flow["agents"]}
    # Setiap langkah graph punya rute: antaragen lewat koridor, loop ke ruangan sendiri lewat loop_routes.
    for edge in flow["edges"]:
        if edge["from"] in agents and edge["to"] in agents:
            if edge["from"] == edge["to"]:
                assert clinic["loop_routes"][edge["from"]], edge
            else:
                assert clinic["routes"][f"{edge['from']}>{edge['to']}"], edge
    assert clinic["routes"]["entry>penerima"] and clinic["routes"]["laporan>exit"]
    assert {room["node"] for room in clinic["rooms"]} == agents | {"entry"}


# ---------- demo otomatis (digerakkan browser) ----------

def test_demo_otomatis_memakai_api_auto_dan_jeda_dari_server(client):
    demo = (STATIC_DIR / "demo.js").read_text(encoding="utf-8")
    for path in ("/api/auto/start", "/api/auto/next", "/api/auto/stop"):
        assert path in demo, path
    # Jeda Groq, tunggu 429, jeda baca, dan batas chat dibaca dari /api/meta (auto_demo), bukan ditulis ulang.
    auto = client.get("/api/meta").json()["auto"]
    for key in ("min_gap_s", "rate_wait_s", "max_rate_waits", "read_ms", "chat_keep", "exit_keep"):
        assert key in auto and f"config.{key}" in demo, key
    assert not re.search(r"\b(9000|60000|2500)\b", demo)
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'from "./demo.js"' in app and '$("#btn-demo")' in app
    assert "player.flush()" in demo and "controller.abort()" in demo


# ---------- tab Populasi (C6) ----------

def test_tab_populasi_membaca_api_tanpa_menghitung_ulang():
    population = (STATIC_DIR / "population.js").read_text(encoding="utf-8")
    assert '"/api/population"' in population
    # Semua angka tampil apa adanya dari server (teks yang sama dengan Streamlit): tidak ada hitungan
    # atau pembulatan ulang di browser.
    for text_key in ("metric_texts", "probability_text", "mean_probability_text", "death_rate_text"):
        assert text_key in population, text_key
    for banned in ("toFixed(", "reduce(", "Math.", "toPrecision(", "Intl.NumberFormat", "toLocaleString("):
        assert banned not in population, banned
    # Baris tabel memutar pasien di Klinik 3D (pasien populasi lewat example_id "populasi:<indeks>").
    assert "example_id" in population and "runExample" in population and 'showPage("klinik")' in population
    assert "notranslate" in population or "nt(" in population
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'from "./population.js"' in app and 'this.population.setVisible(this.page === "populasi")' in app
