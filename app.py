# app.py — Prediksi Harga Mobil + Chat (Gemini wajib, model otomatis kalau tidak disebut)
import os, json, pickle, re, itertools, textwrap
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
import streamlit as st

# ===== Konfigurasi Halaman =====
st.set_page_config(page_title="Prediksi Harga Mobil + Chat (Gemini)", page_icon="🚗", layout="wide")
st.title("🚗 Prediksi Harga Mobil Bekas — Chat Alami (Gemini) & Rekomendasi")

WORKDIR = Path.cwd()
MAX_RECS = 200  # batas baris agar tidak meledak

# ---------- Helpers ----------
def rupiah(x: float) -> str:
    try:
        return "Rp {:,.0f}".format(float(x)).replace(",", ".")
    except:
        return f"Rp {x}"

def scale_price(y: float, mode: str, custom_mul: float) -> float:
    if mode == "Auto (deteksi)":
        if 1 <= y < 500:        return y * 1_000_000  # juta → rupiah
        if 500 <= y < 10_000:   return y * 1_000      # ribu → rupiah
        return y
    if mode == "×1.000.000 (juta → rupiah)": return y * 1_000_000
    if mode == "×1.000 (ribu → rupiah)":     return y * 1_000
    if mode == "Custom":
        try: return y * float(custom_mul)
        except: return y
    return y

def guess_schema(cols) -> Dict[str, List[str]]:
    if isinstance(cols, dict):
        return {"numerical": list(cols.get("numerical", [])),
                "categorical": list(cols.get("categorical", []))}
    num, cat = [], []
    for c in cols:
        if any(k in c.lower() for k in ["year","mileage","km","cc","engine","tax","price","mpg","engine_size","enginesize"]):
            num.append(c)
        else:
            cat.append(c)
    return {"numerical": num, "categorical": cat}

def prepare_df(model, schema, feat: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame([feat])
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        for c in cols:
            if c not in df.columns: df[c] = np.nan
        df = df[cols]
    for c in schema["categorical"]:
        if c in df: df[c] = df[c].astype("string").fillna("unknown")
    for c in schema["numerical"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df

@st.cache_resource(show_spinner=False)
def load_model_and_schema(model_pkl, cols_json):
    with open(model_pkl, "rb") as f:
        model = pickle.load(f)
    with open(cols_json, "r", encoding="utf-8") as f:
        schema = guess_schema(json.load(f))
    return model, schema

def not_null(v) -> bool:
    return v not in (None, "", "unknown", "null") and not (isinstance(v, float) and np.isnan(v))

def safe_trim(s: str, n: int = 400) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…"

def find_year_key(cols: List[str]) -> str:
    for c in cols:
        if c.lower() == "year": return c
    for c in cols:
        if "year" in c.lower(): return c
    return "year"

# ===== Gemini WAJIB =====
try:
    import google.generativeai as genai
except Exception:
    st.error("❌ Paket `google-generativeai` belum terpasang. Install:\n\n`python -m pip install --upgrade google-generativeai`")
    st.stop()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
if not API_KEY:
    st.error("❌ GEMINI_API_KEY belum diset.\nSet di terminal lalu jalankan ulang:\n\n"
             "PowerShell →  $env:GEMINI_API_KEY=\"PASTE_KEY\"\nCMD        →  set GEMINI_API_KEY=PASTE_KEY")
    st.stop()

genai.configure(api_key=API_KEY)
GMODEL = genai.GenerativeModel("models/gemini-2.0-flash")

# ===== Sidebar: Status Gemini =====
with st.sidebar.expander("🛰️ Status Gemini", expanded=True):
    try:
        ver = getattr(genai, "__version__", "unknown")
        st.write(f"Library: `google-generativeai` **{ver}**")
        ping = GMODEL.generate_content("ping").text.strip()
        st.success("✅ Terkoneksi & bisa generate")
        st.caption(f"Resp: {safe_trim(ping, 60)}")
    except Exception as e:
        st.error(f"❌ Gemini belum siap: {e}")
        st.stop()

# ===== Sidebar: Model Lokal =====
st.sidebar.header("⚙️ Model Lokal (Wajib)")
model_p_default = str(WORKDIR / "model.pkl")
cols_p_default  = str(WORKDIR / "columns.json")
model_p = st.sidebar.text_input("Path model.pkl", model_p_default)
cols_p  = st.sidebar.text_input("Path columns.json", cols_p_default)
if not (os.path.exists(model_p) and os.path.exists(cols_p)):
    st.warning("Pastikan path model.pkl & columns.json benar.")
    st.stop()
model, schema = load_model_and_schema(model_p, cols_p)
st.sidebar.success("✅ Model & columns termuat")

with st.sidebar.expander("🪙 Skala Harga", expanded=True):
    price_mode = st.selectbox(
        "Mode skala harga",
        ["Auto (deteksi)","×1.000.000 (juta → rupiah)","×1.000 (ribu → rupiah)","Custom"],
        index=0
    )
    price_custom_mul = 1_000_000.0
    if price_mode == "Custom":
        price_custom_mul = st.number_input("Pengali custom", min_value=0.0, value=1_000_000.0, step=1000.0)

# ===== Sidebar: Dataset CSV (opsional untuk ambil kandidat nilai dari data) =====
with st.sidebar.expander("📄 Dataset CSV (opsional)", expanded=False):
    data_csv_path = st.text_input("Path data.csv (opsional, untuk variasi nilai realistis)", "")
    use_csv = os.path.exists(data_csv_path) if data_csv_path else False

@st.cache_resource(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)

df_data = load_csv(data_csv_path) if use_csv else None

# ===== Sidebar: Rentang Tahun (dipakai hanya jika tahun tidak disebut user) =====
with st.sidebar.expander("📆 Rentang Tahun (auto-variasi)", expanded=True):
    yr_min = st.number_input("Tahun minimum", value=2015, step=1, min_value=1990, max_value=2035)
    yr_max = st.number_input("Tahun maksimum", value=2024, step=1, min_value=1990, max_value=2035)
    if yr_min > yr_max:
        yr_min, yr_max = yr_max, yr_min
    year_range_default = list(range(int(yr_min), int(yr_max) + 1))

# ===== Util: kandidat axis dari CSV atau fallback =====
def top_categories(series: pd.Series, k: int = 12) -> List[Any]:
    vc = series.dropna().astype(str).value_counts()
    vals = vc.index.tolist()[:k]
    return vals if vals else []

def numeric_quantiles(series: pd.Series, q: List[float]) -> List[float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty: return []
    qs = s.quantile(q).round(0).astype(int).tolist()
    vals = sorted(set([int(s.min())] + qs + [int(s.max())]))
    return vals

def axis_candidates_from_data(col: str, kind: str, fallback: List[Any]) -> List[Any]:
    if df_data is None or col not in df_data.columns:
        return fallback
    if kind == "categorical":
        vals = top_categories(df_data[col], k=min(20, len(df_data[col].unique())))
        return vals or fallback
    else:
        # gunakan kuantil untuk nilai numerik
        vals = numeric_quantiles(df_data[col], [0.1,0.25,0.5,0.75,0.9])
        return vals or fallback

# ===== Katalog Model fallback =====
def get_model_catalog() -> List[str]:
    vocab_file = WORKDIR / "models_vocab.json"
    if vocab_file.exists():
        try:
            return [str(x) for x in json.loads(vocab_file.read_text(encoding="utf-8")) if str(x).strip()]
        except:
            pass
    return [
        "Yaris","Avanza","Agya","Ayla","Calya","Sigra","Rush","Terios","Innova","Fortuner","Raize","Veloz",
        "Brio","Jazz","City","Civic","HRV","CRV","Mobilio","BRV","Freed",
        "Xpander","Pajero","Outlander","Lancer",
        "Almaz","Cortez",
        "Ertiga","Ignis","Baleno","XL7",
        "Grand Livina","Livina","Serena","Xtrail","March",
        "Mazda2","Mazda3","CX-3","CX-5",
        "Creta","i20","i10","Stargazer","Seltos",
        "Altis","Corolla","Camry"
    ]

# ===== Normalisasi kecil (transmission/fuel) =====
def norm_trans(v):
    t=str(v).lower()
    if "man" in t: return "Manual"
    if "auto" in t or "matic" in t or "otomatis" in t: return "Automatic"
    return None

def norm_fuel(v):
    t=str(v).lower()
    if "diesel" in t: return "Diesel"
    if "bensin" in t or "petrol" in t or "gasoline" in t: return "Petrol"
    return None

# ===== Ekstrak fitur via Gemini =====
def extract_features_with_gemini(text: str, columns: List[str]) -> Dict[str, Any]:
    system_hint = ("Ekstrak fitur mobil bekas menjadi JSON satu baris. "
                   "Gunakan HANYA kunci di daftar kolom; isi null jika tidak disebut. "
                   "Jangan ada teks selain JSON.")
    prompt = f"{system_hint}\nKolom: {columns}\nTeks: {text}\nJSON satu baris:"
    resp = GMODEL.generate_content(prompt)
    raw = (resp.text or "").strip()
    if "```" in raw:
        parts = [p for p in raw.split("```") if "{" in p and "}" in p]
        if parts: raw = parts[0]
    s, e = raw.find("{"), raw.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("Respons Gemini tidak berisi JSON.")
    js = raw[s:e+1].replace("'", '"')
    js = re.sub(r",\s*}", "}", js)
    return json.loads(js)

# ===== Chat respons via Gemini =====
def chat_with_gemini(user_text: str, df_preview: pd.DataFrame, cols_show: List[str]) -> str:
    context_rows = []
    topn = min(5, len(df_preview))
    for i in range(topn):
        row = df_preview.iloc[i].to_dict()
        line = ", ".join([f"{k}={row[k]}" for k in cols_show if k in row and pd.notna(row[k])])
        context_rows.append(line)

    sys = textwrap.dedent("""
        Anda adalah asisten showroom mobil bekas. Tugas Anda adalah:
        - Jawab singkat, jelas, tidak bertele-tele.
        - Gunakan konteks tabel rekomendasi untuk memberi kisaran harga & opsi teratas.
        - Jika pengguna tidak menyebut model, beritahu mereka contoh model yang relevan.
        - Gunakan bahasa Indonesia yang natural.
    """).strip()

    ctx = "\n".join(f"- {r}" for r in context_rows) if context_rows else "(tidak ada baris)"
    prompt = f"{sys}\n\nKONTEKS_TABEL:\n{ctx}\n\nPESAN_PENGGUNA:\n{user_text}\n\nBalasan ringkas:"

    try:
        r = GMODEL.generate_content(prompt)
        return safe_trim(r.text, 800)
    except Exception as e:
        return f"(Catatan: gagal membuat balasan Gemini: {e})"

# ===== State & UI Chat =====
if "messages" not in st.session_state:
    st.session_state.messages=[{"role":"assistant",
        "content":"Tulis deskripsi, misal: **prediksi harga 2017** atau **prediksi harga Yaris 2021 manual 42rb km bensin**."}]
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

user_text = st.chat_input("Tulis pesan…")
if not user_text:
    st.stop()
with st.chat_message("user"):
    st.write(user_text)
st.session_state.messages.append({"role":"user","content":user_text})

# ===== Ambil kolom referensi =====
if hasattr(model, "feature_names_in_"):
    cols_ref = list(model.feature_names_in_)
else:
    cols_ref = schema["numerical"] + schema["categorical"]

YEAR_KEY = find_year_key(cols_ref)

# ===== Ekstrak fitur via Gemini =====
try:
    raw_feat = extract_features_with_gemini(user_text, cols_ref)
except Exception as e:
    with st.chat_message("assistant"):
        st.error(f"Gagal mengekstrak fitur via Gemini: {e}")
    st.stop()

# ===== Bersihkan & normalisasi =====
clean_feat = {k:v for k,v in raw_feat.items() if not_null(v)}

if "transmission" in clean_feat:
    vt = norm_trans(clean_feat["transmission"])
    if vt: clean_feat["transmission"]=vt
    else: clean_feat.pop("transmission", None)
if "fuelType" in clean_feat:
    vf = norm_fuel(clean_feat["fuelType"])
    if vf: clean_feat["fuelType"]=vf
    else: clean_feat.pop("fuelType", None)

for k in list(clean_feat.keys()):
    if k != YEAR_KEY and "year" in k.lower():
        clean_feat[YEAR_KEY] = clean_feat.pop(k)

# ===== Base defaults =====
base = {c: 0 for c in cols_ref}
base.update({
    YEAR_KEY:      clean_feat.get(YEAR_KEY, 2020),
    "model":        clean_feat.get("model", "unknown"),
    "transmission": clean_feat.get("transmission", "Automatic"),
    "fuelType":     clean_feat.get("fuelType", "Petrol"),
    "mileage":      clean_feat.get("mileage", 60000),
    "engineSize":   clean_feat.get("engineSize", 1.5),
    # HAPUS nilai tetap 200 & 45; akan diisi via sumbu kandidat (data/fallback)
})
for k,v in clean_feat.items():
    base[k]=v

# ===== Terkunci? =====
model_value = str(clean_feat.get("model","")).strip().lower()
include_model_axis = not model_value
locked = {k:v for k,v in clean_feat.items() if not_null(v)}
if include_model_axis:
    locked.pop("model", None)

# ===== Kandidat sumbu (dari CSV kalau ada) =====
# Fallback kandidat
fallback = {
    "engineSize":  [1.0, 1.2, 1.3, 1.5, 1.8, 2.0],
    "mileage":     [15000, 30000, 45000, 60000, 90000, 120000, 150000],
    "fuelType":    ["Petrol","Diesel"],
    "transmission":["Manual","Automatic"],
    "tax":         [0, 50, 100, 150, 200, 250, 300, 400],
    "mpg":         [15, 25, 35, 45, 55, 65],
}

def candidate_for(col: str, kind: str) -> List[Any]:
    # Prioritas: dari data.csv jika ada dan kolom ada → kuantil/top-k
    # Jika tidak, pakai fallback
    return axis_candidates_from_data(col, kind, fallback.get(col, []))

# ===== Buat varian (termasuk YEAR, TAX, MPG saat tidak dikunci) =====
def make_variants(base: Dict[str, Any],
                  locked: Dict[str, Any],
                  include_model_axis: bool,
                  year_key: str,
                  year_range: List[int]) -> List[Dict[str, Any]]:

    # Jika model divariasikan, persempit sumbu lain
    axes: List[Tuple[str, List[Any]]] = []

    # YEAR
    if year_key not in locked:
        years = year_range
        if include_model_axis and len(years) > 8:
            ys = np.linspace(years[0], years[-1], 8).round().astype(int).tolist()
            years = sorted(set(ys))
        axes.append((year_key, years))

    # ENGINE SIZE
    if "engineSize" not in locked:
        vals = candidate_for("engineSize", "numeric")
        if include_model_axis and len(vals) > 4:
            vals = vals[:4]
        axes.append(("engineSize", vals))

    # MILEAGE
    if "mileage" not in locked:
        vals = candidate_for("mileage", "numeric")
        if include_model_axis and len(vals) > 5:
            vals = vals[::2]
        axes.append(("mileage", vals))

    # FUEL
    if "fuelType" not in locked:
        axes.append(("fuelType", candidate_for("fuelType", "categorical")))

    # TRANSMISSION
    if "transmission" not in locked:
        axes.append(("transmission", candidate_for("transmission", "categorical")))

    # ===== Tambahan: TAX & MPG ikut divariasikan jika tidak dikunci
    if "tax" in cols_ref and "tax" not in locked:
        vals = candidate_for("tax", "numeric")
        if include_model_axis and len(vals) > 6:
            vals = vals[::2]
        axes.append(("tax", vals))

    if "mpg" in cols_ref and "mpg" not in locked:
        vals = candidate_for("mpg", "numeric")
        if include_model_axis and len(vals) > 6:
            vals = vals[::2]
        axes.append(("mpg", vals))

    # MODEL axis
    if include_model_axis:
        models_cat = get_model_catalog()
        axes = [("model", models_cat)] + axes

    # Batasi estimasi kombinasi
    est = 1
    for _, v in axes: est *= max(1, len(v))
    if est > 3000:
        # kurangi dengan memangkas mileage/mpg terlebih dulu
        axes = [(k, (v[::2] if k in {"mileage","mpg"} and len(v) > 4 else v)) for k, v in axes]
    if est > 6000:
        # jika masih besar, pangkas tax/engineSize
        axes = [(k, (v[:4] if k in {"tax","engineSize"} and len(v) > 4 else v)) for k, v in axes]

    # Build combos
    combos = []
    if axes:
        for combo in itertools.product(*[v for _, v in axes]):
            vv = dict(base)
            for (k,_), val in zip(axes, combo):
                vv[k] = val
            combos.append(vv)
    else:
        combos = [base]
    return combos

variants = make_variants(base, locked, include_model_axis, YEAR_KEY, year_range_default)

# ===== Prediksi + skala harga =====
rows=[]
for v in variants:
    dfp = prepare_df(model, schema, v)
    try:
        raw_pred = float(model.predict(dfp)[0])
    except Exception:
        continue
    price = scale_price(raw_pred, price_mode, price_custom_mul)
    out = dict(v)
    out["pred"] = price
    out["harga_rp"] = rupiah(price)
    rows.append(out)

if not rows:
    with st.chat_message("assistant"):
        st.warning("Tidak ada varian yang bisa diprediksi. Coba spesifikkan model/tahun/transmisi/engineSize/tax/mpg.")
    st.stop()

df = pd.DataFrame(rows).sort_values(["pred", YEAR_KEY]).reset_index(drop=True)
if len(df) > MAX_RECS:
    df = df.head(MAX_RECS)

# ===== Tampilkan hasil + Chat =====
with st.chat_message("assistant"):
    st.success("Berikut rekomendasi harga mobil:")
    cols_show_base = ["harga_rp","model",YEAR_KEY,"transmission","mileage","fuelType","engineSize","tax","mpg"]
    cols_show = [c for c in cols_show_base if c in df.columns]
    st.dataframe(df[cols_show], use_container_width=True)
    st.caption(
        f"{len(df)} opsi. "
        "Jika tidak menyebut model/tahun, aplikasi akan memvariasikan **model**, **rentang tahun**, serta fitur lain "
        "(termasuk `tax` & `mpg` bila ada di model). Beri nilai spesifik untuk mengunci hasil."
    )
    reply = chat_with_gemini(user_text, df[cols_show], cols_show)
    if reply:
        st.markdown("**💬 Ringkasan & Saran (Gemini):**")
        st.write(reply)

st.session_state.messages.append({"role":"assistant","content":"(tabel rekomendasi + ringkasan sudah ditampilkan di atas)"})
