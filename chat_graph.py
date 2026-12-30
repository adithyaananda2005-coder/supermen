"""Fungsi percakapan Supermen, dipanggil oleh graph 6 agen (agents/graph.py).

Fase 8: graph "supermen_chat" lama digabung ke graph 6 agen:
    Agen Penerima: chat_intake, lalu general_answer / out_of_scope / ask_missing (selesai),
                   atau patient_input + intake (data cukup) -> agen berikutnya
    Agen Laporan : ... report/reviewer, lalu chat_response (balasan hasil ke pengguna)

Aturan:
- Chatbot hanya melayani prioritas risiko pasien gagal jantung. Pesan yang bukan
  data pasien dibagi "tentang_sistem" (dijawab dari fakta Supermen saja) dan
  "di_luar_cakupan" (ditolak dengan teks tetap). Jika ragu: di_luar_cakupan.
- Lebih dari MAX_MISSING atribut kosong selalu ditanyakan. Sisa 1..MAX_MISSING
  ditanyakan sekali; pesan berikutnya diproses dan sisanya diimputasi (Niken).
- Formulir web (FORM_KEY di pesan pengguna): nilai terstruktur langsung digabung tanpa
  LLM; "Saya tidak tahu, lanjutkan saja" berarti atribut kosong sudah ditanyakan.
- Hasil LOW/UNCERTAIN/HIGH mengosongkan collected_input (pasien berikutnya).
- Hasil REVIEW menyimpan collected_input; pengguna cukup mengirim nilai yang
  diperbaiki, lalu data diproses ulang dengan ID pasien yang sama.
- include_notices=True (default, dipakai CLI dan Studio): setiap balasan memuat
  penafian, dan jawaban umum memuat paragraf kemampuan. Halaman web memakai
  include_notices=False karena penafian sudah tampil tetap di bawah kotak ketik;
  penafian tetap ada di dalam laporan lengkap.

LLM (ChatGroq lewat LangChain) hanya dipakai untuk memahami bahasa awam dan
menulis kalimat ramah. Probabilitas dan kategori risiko selalu berasal dari
model Random Forest (Agen Prediksi) dan disisipkan oleh kode, bukan oleh LLM.
"""
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field

from schema import BINARY_FEATURES, FEATURES, MAX_MISSING

BASE_DIR = Path(__file__).resolve().parent
# Di luar Studio (CLI, skrip, tes) .env dimuat dari sini. Nilai yang sudah
# ada di environment tidak ditimpa.
load_dotenv(BASE_DIR / ".env")

# Model produksi Groq yang mendukung structured output strict
# (console.groq.com/docs/models dan /docs/structured-outputs, Desember 2026).
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

DISCLAIMER = (
    "Penafian: Supermen adalah prototype simulasi akademik. Hasilnya bukan "
    "diagnosis dan bukan pengganti penilaian tenaga kesehatan."
)
CAPABILITIES = (
    "Saya bisa menerima 11 data klinis pasien (umur, jenis kelamin, anemia, "
    "diabetes, hipertensi, kebiasaan merokok, fraksi ejeksi, CPK, trombosit, "
    "kreatinin, dan natrium), lalu menjalankan model Random Forest Supermen "
    "untuk menghasilkan kategori risiko simulasi."
)

# Nama atribut dalam bahasa awam, untuk pertanyaan dan penjelasan ke pengguna.
FRIENDLY_NAMES: dict[str, str] = {
    "age": "umur (tahun)",
    "anaemia": "ada atau tidaknya anemia",
    "creatinine_phosphokinase": "kadar CPK / creatine phosphokinase (mcg/L)",
    "diabetes": "ada atau tidaknya diabetes",
    "ejection_fraction": "fraksi ejeksi / ejection fraction jantung (%)",
    "high_blood_pressure": "ada atau tidaknya hipertensi (tekanan darah tinggi)",
    "platelets": "jumlah trombosit (per mL darah, misalnya 265 ribu)",
    "serum_creatinine": "kadar kreatinin serum (mg/dL)",
    "serum_sodium": "kadar natrium serum (mEq/L)",
    "sex": "jenis kelamin",
    "smoking": "kebiasaan merokok (ya atau tidak)",
}

MessageKind = Literal["data_pasien", "pertanyaan_umum"]
QuestionTopic = Literal["tentang_sistem", "di_luar_cakupan"]

# Balasan tetap untuk pertanyaan di luar cakupan (node out_of_scope, tanpa LLM).
OUT_OF_SCOPE_MESSAGE = (
    "Maaf, Supermen hanya membantu memperkirakan prioritas risiko pasien gagal "
    "jantung dari 11 data klinis. Untuk pertanyaan lain, termasuk saran kesehatan "
    "atau makanan, silakan tanyakan ke sumber lain atau tenaga kesehatan. Klik "
    "'Cek risiko pasien' untuk mulai."
)


class PatientExtraction(BaseModel):
    """Atribut pasien yang disebut di pesan terakhir; null jika tidak disebut."""

    # Docstring di atas ikut terkirim ke LLM sebagai deskripsi skema.
    # Semua atribut opsional dalam arti boleh null, tetapi tanpa default:
    # structured output strict Groq mensyaratkan semua field "required".
    # extra="forbid" -> additionalProperties: false, syarat structured output strict.
    model_config = ConfigDict(extra="forbid")

    jenis_pesan: MessageKind = Field(
        description="data_pasien jika pesan berisi nilai/data pasien atau menjawab "
        "pertanyaan tentang data pasien; pertanyaan_umum jika berupa pertanyaan, "
        "sapaan, atau obrolan tanpa data pasien."
    )
    topik_pertanyaan: QuestionTopic | None = Field(
        description="Hanya untuk pertanyaan_umum (null jika data_pasien). tentang_sistem: "
        "cara memakai Supermen, arti 11 atribut klinis, arti kategori LOW/UNCERTAIN/"
        "HIGH/REVIEW, cara kerja agen, dataset, batasan sistem, atau pengertian dasar "
        "gagal jantung (misalnya apa itu gagal jantung). di_luar_cakupan: "
        "semua hal lain, termasuk pengetahuan umum, berita, politik, resep, saran "
        "diet, diagnosis, obat, dan dosis. Jika ragu, pilih di_luar_cakupan."
    )
    age: float | None = Field(description="Umur pasien dalam tahun.")
    anaemia: Literal[0, 1] | None = Field(
        description="Anemia: 1 jika ada anemia, 0 jika disebut tidak anemia."
    )
    creatinine_phosphokinase: float | None = Field(
        description="Kadar CPK (creatine phosphokinase) dalam mcg/L."
    )
    diabetes: Literal[0, 1] | None = Field(
        description="Diabetes: 1 jika ada, 0 jika disebut tidak diabetes."
    )
    ejection_fraction: float | None = Field(
        description="Fraksi ejeksi jantung dalam persen, tanpa tanda %."
    )
    high_blood_pressure: Literal[0, 1] | None = Field(
        description="Hipertensi/darah tinggi: 1 jika ada, 0 jika disebut tidak hipertensi.",
    )
    platelets: float | None = Field(
        description="Jumlah trombosit per mL darah (265 ribu = 265000)."
    )
    serum_creatinine: float | None = Field(
        description="Kadar kreatinin serum dalam mg/dL (1,9 = 1.9)."
    )
    serum_sodium: float | None = Field(
        description="Kadar natrium/sodium serum dalam mEq/L."
    )
    sex: Literal[0, 1] | None = Field(
        description="Jenis kelamin: laki-laki/pria = 1, perempuan/wanita = 0."
    )
    smoking: Literal[0, 1] | None = Field(
        description="Merokok: 1 jika merokok, 0 jika disebut tidak merokok."
    )


EXTRACTION_PROMPT = """Kamu mengekstrak data pasien gagal jantung dari pesan pengguna
berbahasa Indonesia untuk sebuah simulasi akademik.

Aturan:
- Isi hanya atribut yang disebut jelas di PESAN PENGGUNA. Atribut lain bernilai null.
  Jangan menebak dan jangan memakai nilai contoh.
- Laki-laki/pria = sex 1; perempuan/wanita = sex 0.
- anaemia, diabetes, high_blood_pressure, smoking: disebut ada/ya = 1;
  disebut "tidak ..."/"tanpa ..."/"bukan perokok" = 0.
- Hipertensi atau darah tinggi = high_blood_pressure.
- CPK = creatinine_phosphokinase. Kreatinin = serum_creatinine.
  Natrium atau sodium = serum_sodium. EF atau fraksi ejeksi = ejection_fraction.
- Koma adalah pemisah desimal: "1,9" = 1.9. Titik di antara kelompok tiga angka
  adalah pemisah ribuan: "265.000" = 265000.
- "ribu" berarti dikali 1000 dan "juta" dikali 1000000: trombosit "265 ribu" = 265000.
- ejection_fraction ditulis sebagai angka persen tanpa tanda %: "20%" = 20.
- Jika pesan asisten sebelumnya menanyakan sesuatu dan pengguna menjawab singkat
  (misalnya "tidak"), pakai konteks itu untuk menentukan atributnya.
- jenis_pesan = data_pasien jika pesan berisi data pasien; pertanyaan_umum jika
  pesan berupa pertanyaan atau sapaan tanpa data pasien.
- topik_pertanyaan (hanya untuk pertanyaan_umum; null untuk data_pasien):
  tentang_sistem jika pesan menanyakan Supermen itu sendiri: cara memakainya, arti
  salah satu dari 11 atribut klinis (misalnya ejection fraction, CPK, kreatinin),
  arti kategori LOW/UNCERTAIN/HIGH/REVIEW, cara kerja agen, dataset, batasan
  sistem, atau pengertian dasar gagal jantung ("Apa itu gagal jantung?").
  di_luar_cakupan untuk semua hal lain: pengetahuan umum, berita, politik,
  tokoh, resep, makanan, saran diet atau gaya hidup, diagnosis, obat, dosis, dan
  obrolan bebas. Jika ragu, pilih di_luar_cakupan."""

# Satu-satunya sumber fakta untuk general_answer.
SYSTEM_FACTS = """FAKTA SUPERMEN (satu-satunya sumber jawaban):
- Nama sistem: Supermen (ditulis Supermen, bukan Superman). Prototype simulasi
  akademik prioritisasi risiko pasien gagal jantung; bukan alat diagnosis.
- Cara pakai: kirim 11 data klinis pasien dengan bahasa sehari-hari. Data yang
  kurang ditanyakan; jika tinggal 1-2 atribut, sisanya boleh diimputasi dengan
  nilai tengah data latih.
- 11 atribut:
  umur (tahun); jenis kelamin; anemia (ya/tidak, kadar hemoglobin rendah);
  diabetes (ya/tidak); hipertensi atau tekanan darah tinggi (ya/tidak);
  merokok (ya/tidak); fraksi ejeksi atau ejection fraction (persen darah yang
  dipompa keluar bilik kiri jantung setiap denyut); CPK atau creatine
  phosphokinase (kadar enzim CPK dalam darah, mcg/L); trombosit (jumlah keping
  darah per mL); kreatinin serum (kadar kreatinin dalam darah, mg/dL);
  natrium serum (kadar natrium dalam darah, mEq/L).
- Rentang yang diterima: umur 18-110, fraksi ejeksi 10-80, kreatinin 0,3-10,
  natrium 100-160. Nilai di luar rentang membuat data tidak valid.
- Kategori: model Random Forest menghitung probabilitas. Di bawah 30% = LOW
  (risiko rendah); di atas 60% = HIGH (risiko tinggi, prioritaskan peninjauan);
  30% sampai 60% = UNCERTAIN (belum pasti, perlu peninjauan tenaga kesehatan);
  REVIEW = data tidak valid sehingga prediksi tidak dijalankan sampai diperbaiki.
- Alur agen (LangGraph, 6 agen): Agen Penerima membaca pesan, menjawab
  pertanyaan tentang sistem, menolak pertanyaan di luar cakupan, menanyakan data
  kurang, dan memvalidasi data; Agen Data menyiapkan data (imputasi); Agen
  Prediksi menjalankan Random Forest; Agen Triase menentukan kategori (ambang 30%
  dan 60%); Agen Evaluasi menilai keyakinan; Agen Laporan menyusun rekomendasi,
  laporan, dan balasan.
- Loop tanpa LLM: Agen Penerima memperbaiki satuan yang jelas salah (fraksi ejeksi
  0,2 menjadi 20%; kreatinin umol/L menjadi mg/dL); Agen Evaluasi menilai keyakinan
  (TINGGI/SEDANG/RENDAH) dan meminta uji ulang simulasi untuk pasien dekat ambang,
  paling banyak 2 putaran; Agen Laporan memeriksa laporannya, paling banyak 2
  revisi, lalu laporan aman. Loop tidak pernah menurunkan kategori HIGH.
- Gagal jantung (pengertian umum): keadaan ketika jantung tidak mampu memompa
  darah sebanyak yang dibutuhkan tubuh. Fraksi ejeksi yang rendah berarti bilik
  kiri memompa lebih sedikit darah setiap denyut. Supermen tidak mendiagnosis
  gagal jantung; untuk gejala, pemeriksaan, dan pengobatan, rujuk ke tenaga kesehatan.
- Dataset: Heart Failure Clinical Records dari UCI Machine Learning Repository,
  299 pasien.
- Batasan: hasil adalah simulasi, bukan diagnosis, tidak memberi saran
  pengobatan, obat, dosis, atau diet."""

GENERAL_PROMPT = f"""Kamu adalah chatbot Supermen. Jawab pertanyaan tentang sistem
Supermen dalam bahasa Indonesia, singkat (paling banyak 4 kalimat), dan sopan.
Jawab HANYA berdasarkan FAKTA SUPERMEN di bawah. Jangan menambah fakta lain,
jangan memberi diagnosis, saran medis, obat, dosis, atau diet. Jika jawabannya
tidak ada di fakta, katakan bahwa Supermen hanya bisa menjelaskan cara kerja dan
istilah sistem ini. Tulis nama sistem sebagai "Supermen". Jangan menulis
penafian; sistem akan menambahkannya sendiri.

{SYSTEM_FACTS}"""

RESPONSE_PROMPT = """Kamu adalah chatbot Supermen (tulis "Supermen", bukan "Superman"),
prototype simulasi akademik.
Tulis 2-3 kalimat ramah dalam bahasa Indonesia yang menjelaskan arti kategori
hasil simulasi dan tindak lanjut umum sesuai rekomendasi yang diberikan.
DILARANG menulis angka, persentase, atau probabilitas apa pun; sistem akan
menampilkannya sendiri. Jangan memberi diagnosis atau saran medis spesifik.
Jangan menulis penafian; sistem akan menambahkannya sendiri."""


class ChatState(TypedDict, total=False):
    # add_messages: pesan baru ditambahkan, dipakai tab Chat LangSmith Studio.
    messages: Annotated[list[AnyMessage], add_messages]
    collected_input: dict[str, Any]
    message_kind: MessageKind
    question_topic: QuestionTopic | None
    missing_asked: bool
    patient_count: int
    # Hasil sub-graph "supermen".
    patient_id: str
    is_valid: bool
    validation_notes: list[str]
    imputed_fields: list[str]
    probability_rf: float | None
    risk_category: str
    recommendation: str
    report: str
    # Urutan node graph "supermen" yang dilewati pada pemrosesan terakhir,
    # misalnya intake > cleaning > ... > report, atau intake > recommendation > report.
    supermen_path: list[str]


def run_subgraph(subgraph, inputs: dict) -> tuple[dict, list[str]]:
    """Jalankan graph supermen dan catat urutan node yang dilewati.

    stream_mode "updates" memberi nama node per langkah; "values" memberi state
    lengkap setelah tiap langkah, sehingga state terakhir sama dengan hasil invoke().
    """
    path: list[str] = []
    final: dict = dict(inputs)
    for mode, chunk in subgraph.stream(inputs, stream_mode=["updates", "values"]):
        if mode == "updates":
            path.extend(chunk)
        else:
            final = chunk
    return final, path


# ---------- fungsi bantu (tanpa LLM, mudah diuji) ----------

def missing_fields(collected: dict[str, Any] | None) -> list[str]:
    collected = collected or {}
    return [name for name in FEATURES if collected.get(name) is None]


def merge_extraction(collected: dict[str, Any] | None, extraction: PatientExtraction) -> dict[str, Any]:
    """Gabungkan atribut baru ke data lama; nilai baru menimpa nilai lama."""
    merged = dict(collected or {})
    for name in FEATURES:
        value = getattr(extraction, name)
        if value is None:
            continue
        if name in BINARY_FEATURES:
            value = int(value)
        merged[name] = value
    return merged


# Pesan dari formulir web (web/): additional_kwargs[FORM_KEY] = {"fields": {...}, "dont_know": bool}.
FORM_KEY = "supermen_form"


def form_answer(messages: list[AnyMessage] | None) -> dict[str, Any] | None:
    """Nilai formulir pada pesan pengguna terakhir, atau None untuk pesan ketik biasa."""
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            form = (message.additional_kwargs or {}).get(FORM_KEY)
            return dict(form) if isinstance(form, dict) else None
    return None


def awaiting_imputation(state: ChatState) -> bool:
    """Sisa 1..MAX_MISSING atribut sudah ditanyakan: pesan tanpa nilai berarti imputasi."""
    missing = missing_fields(state.get("collected_input"))
    return bool(state.get("missing_asked")) and 0 < len(missing) <= MAX_MISSING


def classify_message(state: ChatState, extraction: "PatientExtraction") -> tuple[str, str | None]:
    """Tentukan jenis pesan dan topiknya. Jika ragu: di luar cakupan.

    Pesan berlabel data_pasien tanpa satu pun nilai atribut diperlakukan sebagai
    pertanyaan, kecuali chatbot sedang menunggu jawaban untuk imputasi.
    """
    kind = extraction.jenis_pesan
    topic = extraction.topik_pertanyaan
    has_values = any(getattr(extraction, name) is not None for name in FEATURES)
    if kind == "data_pasien" and not has_values and not awaiting_imputation(state):
        kind = "pertanyaan_umum"
    if kind == "data_pasien":
        return kind, None
    return kind, ("tentang_sistem" if topic == "tentang_sistem" else "di_luar_cakupan")


def route_after_chat_intake(
    state: ChatState,
) -> Literal["general_answer", "out_of_scope", "ask_missing", "run_supermen"]:
    """Pertanyaan tentang sistem dijawab; di luar cakupan ditolak; data kurang
    ditanyakan; data cukup diproses.

    Lebih dari MAX_MISSING atribut kosong selalu ditanyakan. Jika masih ada 1..MAX_MISSING
    atribut kosong, chatbot bertanya sekali; pada pesan berikutnya sisa atribut
    diimputasi oleh node cleaning milik Niken.
    """
    if state.get("message_kind") == "pertanyaan_umum":
        if state.get("question_topic") == "tentang_sistem":
            return "general_answer"
        return "out_of_scope"
    missing = missing_fields(state.get("collected_input"))
    if len(missing) > MAX_MISSING:
        return "ask_missing"
    if missing and not state.get("missing_asked"):
        return "ask_missing"
    return "run_supermen"


_CAPABILITY_QUESTION = re.compile(
    r"bisa apa|apa (saja )?yang (bisa|dapat)|bantu apa|kemampuan|fitur|"
    r"data apa|butuh data|dibutuhkan|diperlukan|cara (pakai|memakai|menggunakan)"
)


def asks_capabilities(text: str) -> bool:
    """Apakah pengguna bertanya apa yang bisa dilakukan atau data apa yang dibutuhkan."""
    return bool(_CAPABILITY_QUESTION.search((text or "").lower()))


def friendly(text: str) -> str:
    """Ganti nama kolom di catatan validasi dengan bahasa awam."""
    for name in sorted(FEATURES, key=len, reverse=True):
        text = text.replace(name, FRIENDLY_NAMES[name])
    return text


def format_probability(probability: float) -> str:
    """Format yang sama dengan laporan node report (Devina)."""
    return f"{probability:.2%}"


def _last_message_text(messages: list[AnyMessage], cls: type) -> str:
    for message in reversed(messages or []):
        if isinstance(message, cls):
            return message.text
    return ""


_DIGIT = re.compile(r"\d")


_WRONG_NAME = re.compile(r"\bsuperman\b", re.IGNORECASE)


def fix_name(text: str) -> str:
    """Nama sistem selalu "Supermen", juga jika LLM menulis "Superman"."""
    return _WRONG_NAME.sub("Supermen", text or "")


def _safe_paragraph(text: str, fallback: str) -> str:
    """Kalimat LLM yang memuat angka dibuang, agar angka hanya berasal dari kode."""
    text = fix_name(text).strip()
    if not text or _DIGIT.search(text):
        return fallback
    return text


# ---------- LLM ----------

def make_llm():
    """Buat ChatGroq dari environment. Pesan error jelas jika kunci belum ada."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY belum diatur. Salin .env.example menjadi .env lalu isi "
            "GROQ_API_KEY=gsk_... (buat di https://console.groq.com/keys)."
        )
    from langchain_groq import ChatGroq

    model = os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
    return ChatGroq(model=model, api_key=api_key, temperature=0, max_retries=2)


def _call_llm(fn: Callable[[], Any]) -> Any:
    """Terjemahkan error autentikasi dan model Groq menjadi pesan yang jelas."""
    try:
        import groq
    except ImportError:  # LLM palsu di tes tidak membutuhkan paket groq.
        return fn()
    try:
        return fn()
    except groq.AuthenticationError as exc:
        raise RuntimeError(
            "GROQ_API_KEY ditolak Groq (401). Periksa kunci di .env; kunci Groq "
            "diawali gsk_ dan dibuat di https://console.groq.com/keys."
        ) from exc
    except groq.NotFoundError as exc:
        model = os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
        raise RuntimeError(
            f"Model Groq '{model}' tidak tersedia. Ubah GROQ_MODEL di .env "
            "sesuai https://console.groq.com/docs/models."
        ) from exc


# ---------- fungsi agen percakapan ----------

def patient_input(state: ChatState) -> dict[str, Any]:
    """patient_id dan raw_input untuk pasien dari chat (dulu bagian run_supermen).

    Nomor pasien baru dipakai sampai ada hasil akhir; perbaikan setelah REVIEW tetap
    memakai ID yang sama. Atribut kosong dikirim sebagai None: intake (Devina) dan
    cleaning (Niken) yang memutuskan validasi dan imputasinya.
    """
    collected = state.get("collected_input") or {}
    return {
        "patient_id": f"CHAT-{state.get('patient_count', 0) + 1:03d}",
        "raw_input": {name: collected.get(name) for name in FEATURES},
    }


def make_chat_functions(llm=None, include_notices=True) -> dict[str, Callable[[ChatState], ChatState]]:
    """Fungsi percakapan yang dipanggil Agen Penerima dan Agen Laporan (agents/).

    llm: model chat LangChain; default ChatGroq dibuat saat pertama dipakai.
    include_notices: False untuk halaman web. Balasan tanpa penafian, paragraf
        kemampuan hanya jika ditanya, dan jawaban hasil tanpa baris angka
        (kartu hasil di halaman web membaca angka langsung dari state).
    """
    cache: dict[str, Any] = {}

    def get_llm():
        if llm is not None:
            return llm
        if "llm" not in cache:
            cache["llm"] = make_llm()
        return cache["llm"]

    def chat_intake(state: ChatState) -> ChatState:
        messages = state.get("messages", [])
        form = form_answer(messages)
        if form is not None:
            # Formulir web: nilai sudah terstruktur, jadi LLM tidak dipanggil. Routing tetap
            # route_after_chat_intake: >MAX_MISSING kosong selalu ditanya.
            values = form.get("fields") or {}
            extraction = PatientExtraction(jenis_pesan="data_pasien", topik_pertanyaan=None,
                                           **{name: values.get(name) for name in FEATURES})
            update: ChatState = {
                "message_kind": "data_pasien",
                "question_topic": None,
                "collected_input": merge_extraction(state.get("collected_input"), extraction),
            }
            if form.get("dont_know"):
                # "Saya tidak tahu, lanjutkan saja": pengguna sudah menjawab tidak tersedia.
                update["missing_asked"] = True
            return update
        user_text = _last_message_text(messages, HumanMessage)
        previous = _last_message_text(messages[:-1], AIMessage)
        prompt = f"PESAN PENGGUNA:\n{user_text}"
        if previous:
            prompt = f"PESAN ASISTEN SEBELUMNYA (konteks):\n{previous}\n\n{prompt}"
        extractor = get_llm().with_structured_output(
            PatientExtraction, method="json_schema", strict=True
        )
        extraction: PatientExtraction = _call_llm(
            lambda: extractor.invoke([SystemMessage(EXTRACTION_PROMPT), HumanMessage(prompt)])
        )
        kind, topic = classify_message(state, extraction)
        return {
            "message_kind": kind,
            "question_topic": topic,
            "collected_input": merge_extraction(state.get("collected_input"), extraction),
        }

    def general_answer(state: ChatState) -> ChatState:
        user_text = _last_message_text(state.get("messages", []), HumanMessage)
        reply = _call_llm(
            lambda: get_llm().invoke([SystemMessage(GENERAL_PROMPT), HumanMessage(user_text)])
        )
        parts = [fix_name(reply.text).strip()]
        if include_notices or asks_capabilities(user_text):
            parts.append(CAPABILITIES)
        collected = state.get("collected_input") or {}
        if collected and include_notices:
            parts.append(
                f"Data pasien yang sudah tercatat: {len(collected)} dari {len(FEATURES)} "
                "atribut. Silakan lanjutkan kapan saja."
            )
        if include_notices:
            parts.append(DISCLAIMER)
        return {"messages": [AIMessage("\n\n".join(p for p in parts if p))]}

    def out_of_scope(state: ChatState) -> ChatState:
        # Tanpa LLM: balasan tetap dari kode, sehingga tidak bisa mengarang jawaban.
        parts = [OUT_OF_SCOPE_MESSAGE]
        if include_notices:
            parts.append(DISCLAIMER)
        return {"messages": [AIMessage("\n\n".join(parts))]}

    def ask_missing(state: ChatState) -> ChatState:
        collected = state.get("collected_input") or {}
        missing = missing_fields(collected)
        lines = []
        if collected:
            lines.append(f"Terima kasih, {len(collected)} dari {len(FEATURES)} data sudah tercatat.")
        lines.append("Supaya bisa diproses, mohon lengkapi data berikut:")
        lines += [f"- {FRIENDLY_NAMES[name]}" for name in missing]
        if len(missing) <= MAX_MISSING:
            lines.append(
                "Jika data ini tidak tersedia, kirim pesan apa saja tanpa nilai tersebut; "
                "sistem akan mengisinya dengan imputasi (nilai tengah data latih)."
            )
        if include_notices:
            lines.append(DISCLAIMER)
        return {"messages": [AIMessage("\n".join(lines))], "missing_asked": True}

    def chat_response(state: ChatState) -> ChatState:
        category = state["risk_category"]
        recommendation = state.get("recommendation", "")
        patient_id = state.get("patient_id")
        notes = [friendly(note) for note in state.get("validation_notes", [])]

        context = f"Kategori hasil simulasi: {category}\nRekomendasi sistem: {recommendation}"
        if category == "REVIEW":
            context += (
                "\nData tidak valid. Catatan validasi:\n" + "\n".join(notes)
                + "\nData lain sudah tersimpan; pengguna cukup mengirim nilai yang salah saja."
            )
        reply = _call_llm(
            lambda: get_llm().invoke([SystemMessage(RESPONSE_PROMPT), HumanMessage(context)])
        )
        paragraph = _safe_paragraph(reply.text, recommendation)

        if category == "REVIEW":
            lines = [
                f"Data pasien {patient_id} belum bisa diproses (kategori REVIEW).",
                "Prediksi tidak dijalankan karena ada data yang perlu diperbaiki:",
                *[f"- {note}" for note in notes],
                "",
                paragraph,
                "",
                "Data lain sudah tersimpan. Cukup kirim nilai yang diperbaiki saja "
                "(misalnya \"EF-nya 25%\"), lalu saya proses ulang.",
            ]
            lines += ["", "Laporan lengkap:", state.get("report", "")]
            if include_notices:
                lines += ["", DISCLAIMER]
            # REVIEW: data lama tetap disimpan agar pengguna cukup mengirim perbaikan.
            return {"messages": [AIMessage("\n".join(lines))]}

        imputed = state.get("imputed_fields") or []
        imputed_text = ", ".join(FRIENDLY_NAMES[n] for n in imputed) if imputed else "tidak ada"
        if include_notices:
            lines = [
                f"Hasil simulasi untuk pasien {patient_id}:",
                f"- Kategori risiko: {category}",
                f"- Probabilitas model Random Forest: {format_probability(state['probability_rf'])}",
                f"- Data yang diimputasi: {imputed_text}",
                "",
                paragraph,
                "",
                "Laporan lengkap:",
                state.get("report", ""),
                "",
                DISCLAIMER,
            ]
        else:
            # Kategori, probabilitas, dan imputasi tampil di kartu hasil (dari state).
            lines = [paragraph, "", "Laporan lengkap:", state.get("report", "")]
        # LOW, UNCERTAIN, HIGH: hasil akhir. Pasien berikutnya mulai dari awal.
        return {
            "messages": [AIMessage("\n".join(lines))],
            "collected_input": {},
            "missing_asked": False,
            "patient_count": state.get("patient_count", 0) + 1,
        }

    return {
        "chat_intake": chat_intake, "general_answer": general_answer,
        "out_of_scope": out_of_scope, "ask_missing": ask_missing,
        "chat_response": chat_response,
    }


def build_chat_graph(llm=None, checkpointer=None, include_notices=True, nodes=None):
    """Nama lama untuk graph 6 agen (agents/graph.py). Percakapan sudah digabung:
    Agen Penerima membaca pesan, Agen Laporan menyusun balasan hasil."""
    from agents.graph import build_agent_graph

    return build_agent_graph(llm=llm, checkpointer=checkpointer,
                             include_notices=include_notices, nodes=nodes)
