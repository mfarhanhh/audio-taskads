"""
Dashboard interaktif: Klasifikasi Suara Lingkungan (UrbanSound8K)
KNN, SVM, dan Random Forest dengan fitur MFCC + spektral.

Jalankan:
    streamlit run app.py

Data: unggah `paket_hasil_penelitian.zip` (dibuat oleh Bagian 12 notebook) lewat sidebar,
atau letakkan isinya di folder `hasil/` di samping app.py.
"""

import io
import re
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="UrbanSound8K",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# KONSTANTA (disalin dari konfigurasi notebook)
# =============================================================================
SEED = 42
SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MFCC = 22050, 2048, 512, 40

KELAS = {0: "Air Conditioner", 1: "Car Horn", 2: "Children Playing", 3: "Dog Bark",
         4: "Drilling", 5: "Engine Idling", 6: "Gun Shot", 7: "Jackhammer",
         8: "Siren", 9: "Street Music"}
ID_KELAS = list(KELAS)
NAMA_KELAS = [KELAS[i] for i in ID_KELAS]
WARNA_KELAS = ["#7C8DA6", "#E8467C", "#F2B134", "#A9714B", "#3F5BD9",
               "#22A6B3", "#D1343B", "#8A4FBF", "#F2873A", "#3FAE7A"]

SKENARIO_LABEL = {"E1": "MFCC", "E2": "MFCC + ZCR", "E3": "MFCC + ZCR + RMS",
                  "E4": "MFCC + ZCR + RMS + Spektral"}
JUMLAH_FITUR = {"E1": 80, "E2": 82, "E3": 84, "E4": 90}
SKENARIO_KELOMPOK = {"E1": ["MFCC"], "E2": ["MFCC", "ZCR"], "E3": ["MFCC", "ZCR", "RMS"],
                     "E4": ["MFCC", "ZCR", "RMS", "CENTROID", "BANDWIDTH", "ROLLOFF"]}
MODEL_LABEL = {"KNN": "K-Nearest Neighbor", "SVM": "Support Vector Machine", "RF": "Random Forest"}
MODEL_CONFIG = {
    "KNN": dict(n_neighbors=5, weights="distance", metric="minkowski", p=2),
    "SVM": dict(kernel="rbf", C=10, gamma="scale", class_weight="balanced"),
    "RF": dict(n_estimators=300, max_features="sqrt", random_state=SEED,
               n_jobs=-1, class_weight="balanced_subsample"),
}
METRIK = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
METRIK_LABEL = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)",
                "recall_macro": "Recall (macro)", "f1_macro": "Macro F1",
                "f1_weighted": "Weighted F1"}

# warna
INK, MUTED, GARIS = "#17233B", "#5B6B82", "#D9DFE8"
INDIGO, CORAL, TEAL = "#4B3FD1", "#E8467C", "#12A594"
WARNA_MODEL = {"KNN": "#F2873A", "SVM": INDIGO, "RF": TEAL}
WARNA_SKENARIO = {"E1": "#1B9AAA", "E2": "#F2B134", "E3": INDIGO, "E4": CORAL}
SKALA_CM = [[0, "#F7F8FC"], [0.5, "#A79DEB"], [1, "#2B2287"]]
SKALA_MEL = [[0, "#0E0B26"], [0.3, "#4B1D74"], [0.55, "#B5367A"], [0.8, "#F2873A"], [1, "#FBE9A8"]]

# kolom fitur
FITUR_MFCC = ([f"mfcc_mean_{i:02d}" for i in range(1, N_MFCC + 1)]
              + [f"mfcc_std_{i:02d}" for i in range(1, N_MFCC + 1)])
KELOMPOK_FITUR = {
    "MFCC": FITUR_MFCC,
    "ZCR": ["zcr_mean", "zcr_std"], "RMS": ["rms_mean", "rms_std"],
    "CENTROID": ["centroid_mean", "centroid_std"],
    "BANDWIDTH": ["bandwidth_mean", "bandwidth_std"],
    "ROLLOFF": ["rolloff_mean", "rolloff_std"],
}
NAMA_KELOMPOK = {"MFCC": "MFCC", "ZCR": "ZCR", "RMS": "RMS", "CENTROID": "Centroid",
                 "BANDWIDTH": "Bandwidth", "ROLLOFF": "Rolloff"}
NAMA_FITUR = [k for g in KELOMPOK_FITUR.values() for k in g]


def kolom_skenario(kode):
    return [k for g in SKENARIO_KELOMPOK[kode] for k in KELOMPOK_FITUR[g]]


# =============================================================================
# TAMPILAN (CSS)
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root{--ink:#17233B;--muted:#5B6B82;--mist:#EEF1F5;--paper:#FBFCFD;--line:#D9DFE8;--indigo:#4B3FD1;--coral:#E8467C;--teal:#12A594}
.stApp{background:linear-gradient(160deg,#EDEBFF 0%,#F4F1FA 38%,#EAF6F4 100%) fixed;color:var(--ink);font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp label,.stApp [data-testid="stWidgetLabel"] p,.stApp .stMarkdown p,.stApp .stMarkdown li{color:var(--ink)}
.stApp [data-testid="stCaptionContainer"]{color:var(--muted)}
[data-testid="stHeader"]{background:transparent}
#MainMenu,footer,[data-testid="stDecoration"]{visibility:hidden}
.block-container{max-width:1180px;padding-top:2.4rem;padding-bottom:4rem}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#D9D4FA 0%,#E2E6F6 45%,#CFEDE7 100%);border-right:1px solid var(--line)}
[data-testid="stSidebarNavLink"]{border-radius:10px;font-weight:600}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:#fff;color:var(--indigo);box-shadow:0 0 0 1px var(--line)}
button[data-baseweb="tab"]{font-weight:600}
[data-baseweb="tab-highlight"]{background-color:var(--indigo)!important}
.ph{position:relative;overflow:hidden;margin-bottom:1.8rem;padding:2.1rem 2.3rem;border-radius:22px;background:linear-gradient(120deg,#4B3FD1 0%,#7B45C9 52%,#E8467C 100%);box-shadow:0 14px 34px -14px rgba(75,63,209,.55)}
.ph::before{content:"";position:absolute;right:-60px;top:-70px;width:260px;height:260px;border-radius:50%;background:rgba(255,255,255,.12)}
.ph::after{content:"";position:absolute;right:120px;bottom:-90px;width:200px;height:200px;border-radius:50%;background:rgba(242,177,52,.28)}
.ph h1{position:relative;z-index:1;font-family:'Bricolage Grotesque',system-ui,sans-serif;font-weight:700;font-size:2.6rem;line-height:1.08;letter-spacing:-.025em;margin:0 0 .6rem;padding:0;color:#fff}
.ph p{position:relative;z-index:1;color:rgba(255,255,255,.92);font-size:1.03rem;line-height:1.55;max-width:64ch;margin:0}
.bag{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-weight:600;font-size:1.4rem;letter-spacing:-.01em;margin:2.4rem 0 .15rem;color:var(--ink)}
.bag::before{content:"";display:inline-block;width:.4rem;height:1.15em;border-radius:4px;margin-right:.6rem;vertical-align:-.18em;background:linear-gradient(180deg,#4B3FD1,#E8467C)}
.ket{color:var(--muted);font-size:.92rem;line-height:1.5;margin:0 0 .8rem;max-width:80ch}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.9rem}
.strip .s{--a:#4B3FD1;--t:#EEEDFB;padding:1.05rem 1.3rem;border-radius:16px;border-top:5px solid var(--a);background:linear-gradient(180deg,var(--t),#fff 70%);box-shadow:0 8px 20px -14px rgba(23,35,59,.45)}
.strip .s:nth-child(4n+2){--a:#E8467C;--t:#FCE8EF}
.strip .s:nth-child(4n+3){--a:#12A594;--t:#DFF4F0}
.strip .s:nth-child(4n+4){--a:#F2A21B;--t:#FDF0D5}
.strip .l{color:var(--muted);font-size:.84rem;font-weight:600}
.strip .v{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-size:2.1rem;font-weight:700;line-height:1.15;letter-spacing:-.02em;color:var(--a)}
.strip .k{font-size:.8rem;color:var(--ink);opacity:.72;font-weight:600}
.catatan{border-left:3px solid var(--indigo);background:#E6E4FA;padding:.75rem 1rem;border-radius:0 10px 10px 0;font-size:.93rem;line-height:1.55;margin:.7rem 0;color:var(--ink)}
.catatan.peringatan{border-color:#E0A21B;background:#FBF0D6}
.catatan.baik{border-color:var(--teal);background:#D9F1EC}
.temuan{list-style:none;margin:.3rem 0 0;padding:0}
.temuan li{position:relative;padding:.8rem 0 .8rem 1.5rem;border-bottom:1px solid var(--line);line-height:1.55;font-size:.97rem;color:var(--ink)}
.temuan li:last-child{border-bottom:none}
.temuan li::before{content:"";position:absolute;left:0;top:1.3rem;width:.65rem;height:.65rem;border-radius:50%;background:var(--c,#4B3FD1)}
.chips{display:flex;flex-wrap:wrap;gap:.35rem;margin:.2rem 0 .6rem}
.chip{font-size:.76rem;font-weight:600;padding:.15rem .6rem;border-radius:99px;border:1px solid var(--line);background:#fff;color:var(--ink)}
.chip.ok{color:#0B7A6C;border-color:#9FD8CF;background:#E3F5F1}
.chip.no{color:#8A95A8;background:transparent;text-decoration:line-through}
.kelaschip{display:inline-flex;align-items:center;gap:.4rem;margin:0 .5rem .5rem 0;font-size:.88rem;font-weight:600;color:var(--ink)}
.kelaschip i{display:inline-block;width:.75rem;height:.75rem;border-radius:50%}
.hasil{border:1px solid var(--line);background:var(--paper);border-radius:14px;padding:1.2rem 1.4rem}
.hasil .n{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-size:2.5rem;font-weight:700;letter-spacing:-.02em;line-height:1.1;color:var(--c)}
.hasil .p{color:var(--muted);font-size:.95rem;margin-top:.3rem}
.temuan li{background:linear-gradient(90deg,color-mix(in srgb,var(--c) 11%,transparent),transparent 65%);border-radius:10px;border-bottom:none;margin-bottom:.35rem;padding-left:1.9rem}
.temuan li::before{left:.65rem}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--line);border-radius:18px;padding:.7rem .6rem .3rem;box-shadow:0 10px 24px -18px rgba(23,35,59,.5)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--indigo)}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--line)!important;border-radius:14px}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--line)}
.hasil{background:linear-gradient(135deg,color-mix(in srgb,var(--c) 14%,#fff),#fff 70%);border-left:6px solid var(--c);box-shadow:0 10px 24px -16px rgba(23,35,59,.5)}
</style>
"""


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def judul_halaman(judul, deskripsi):
    html(f"<div class='ph'><h1>{judul}</h1><p>{deskripsi}</p></div>")


def bagian(judul, ket=""):
    html(f"<div class='bag'>{judul}</div>" + (f"<div class='ket'>{ket}</div>" if ket else ""))


def catatan(teks, jenis=""):
    html(f"<div class='catatan {jenis}'>{teks}</div>")


def strip(items):
    isi = "".join(f"<div class='s'><div class='l'>{l}</div><div class='v'>{v}</div>"
                  f"<div class='k'>{k}</div></div>" for l, v, k in items)
    html(f"<div class='strip'>{isi}</div>")


def idn(x, d=3):
    """Angka berformat Indonesia: koma desimal, titik ribuan."""
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def idn_int(n):
    return f"{int(n):,}".replace(",", ".")


def sgn(x, d=3):
    """Angka bertanda (+/-) dengan koma desimal."""
    return f"{x:+.{d}f}".replace(".", ",")


def tata(fig, tinggi=380, legenda=True):
    fig.update_layout(
        height=tinggi, margin=dict(l=8, r=8, t=28, b=8), showlegend=legenda,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
        font=dict(family="Plus Jakarta Sans, system-ui, sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=GARIS),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(showgrid=False, linecolor=GARIS, tickcolor=GARIS, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#DEE3EB", zeroline=False, automargin=True)
    return fig


def tampil(fig, key=None):
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=cfg, key=key)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=cfg, key=key)


def tabel(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


html(CSS)

# =============================================================================
# METRIK (dari confusion matrix; setara sklearn dengan labels=0..9, zero_division=0)
# =============================================================================
def cm_dari(y, p):
    return np.bincount(np.asarray(y) * 10 + np.asarray(p), minlength=100).reshape(10, 10)


def _bagi(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def prf_per_kelas(cm):
    tp = np.diag(cm).astype(float)
    pre, rec = _bagi(tp, cm.sum(0).astype(float)), _bagi(tp, cm.sum(1).astype(float))
    f1 = _bagi(2 * pre * rec, pre + rec)
    return pre, rec, f1


def metrik_dari_cm(cm):
    pre, rec, f1 = prf_per_kelas(cm)
    n = cm.sum(1)
    return {"accuracy": float(np.trace(cm) / cm.sum()), "precision_macro": float(pre.mean()),
            "recall_macro": float(rec.mean()), "f1_macro": float(f1.mean()),
            "f1_weighted": float((f1 * n / n.sum()).sum())}


def Y(oof):
    return oof["classID"].to_numpy(int)


def pred(oof, s, m):
    return oof[f"pred_{s}_{m}"].to_numpy(int)


def cm_oof(oof, s, m):
    return cm_dari(Y(oof), pred(oof, s, m))


def f1_fold(pf, s, m, metrik="f1_macro"):
    return pf[(pf["skenario"] == s) & (pf["model"] == m)].sort_values("fold")[metrik].to_numpy()


def pasangan_tertukar(cm):
    n = cm.sum(1)
    baris = []
    for i in ID_KELAS:
        for j in ID_KELAS:
            if i < j:
                tot = int(cm[i, j] + cm[j, i])
                baris.append({"i": i, "j": j, "pasangan": f"{KELAS[i]} ↔ {KELAS[j]}",
                              "i_ke_j": int(cm[i, j]), "j_ke_i": int(cm[j, i]), "total": tot,
                              "laju": tot / (n[i] + n[j])})
    return pd.DataFrame(baris).sort_values("total", ascending=False).reset_index(drop=True)


# =============================================================================
# MEMUAT DATA HASIL NOTEBOOK
# =============================================================================
NAMA_BERKAS = {
    "oof": "bagian8_prediksi_oof.csv",
    "fitur": "fitur_urbansound8k.csv",
    "metrik_fold": "bagian9_metrik_per_fold.csv",
    "waktu": "bagian8_waktu_per_fold.csv",
    "noise_fold": "bagian11B_metrik_per_fold.csv",
    "noise_recall": "bagian11B_recall_per_kelas.csv",
    "noise_dist": "bagian11B_distribusi_prediksi.csv",
}
BERKAS_DIKENAL = set(NAMA_BERKAS.values())
URUT_MODEL = {"KNN": 0, "SVM": 1, "RF": 2}


def hitung_per_fold(oof, kondisi):
    y, fold = Y(oof), oof["fold"].to_numpy(int)
    baris = []
    for s, m in kondisi:
        p = pred(oof, s, m)
        for f in sorted(np.unique(fold)):
            mk = fold == f
            baris.append({"skenario": s, "model": m, "fold": int(f), "n_uji": int(mk.sum()),
                          **metrik_dari_cm(cm_dari(y[mk], p[mk]))})
    return pd.DataFrame(baris)


def hitung_ringkas(pf, oof, kondisi):
    kolom = METRIK + [k for k in ("t_latih", "t_prediksi", "t_total") if k in pf.columns]
    agg = {}
    for k in kolom:
        agg[f"{k}_mean"] = (k, "mean")
        agg[f"{k}_std"] = (k, "std")
    r = pf.groupby(["skenario", "model"], sort=False).agg(**agg).reset_index()
    r.insert(0, "kondisi", r["skenario"] + "-" + r["model"])
    y = Y(oof)
    gab = [metrik_dari_cm(cm_dari(y, pred(oof, s, m))) for s, m in zip(r["skenario"], r["model"])]
    r["accuracy_oof"] = [g["accuracy"] for g in gab]
    r["f1_macro_oof"] = [g["f1_macro"] for g in gab]
    return r


def _csv(b, **kw):
    return pd.read_csv(io.BytesIO(b), **kw)


def _bangun(berkas):
    if NAMA_BERKAS["oof"] not in berkas:
        return None
    oof = _csv(berkas[NAMA_BERKAS["oof"]])
    if not {"fsID", "fold", "classID", "salience"}.issubset(oof.columns):
        return None
    kondisi = []
    for kol in oof.columns:
        mm = re.fullmatch(r"pred_(E\d)_(KNN|SVM|RF)", kol)
        if mm:
            kondisi.append((mm.group(1), mm.group(2)))
    if not kondisi:
        return None
    kondisi.sort(key=lambda x: (x[0], URUT_MODEL[x[1]]))

    pf = hitung_per_fold(oof, kondisi)
    for k in ("metrik_fold", "waktu"):
        if NAMA_BERKAS[k] in berkas:
            t = _csv(berkas[NAMA_BERKAS[k]])
            if {"skenario", "model", "fold", "t_latih", "t_prediksi"}.issubset(t.columns):
                pf = pf.merge(t[["skenario", "model", "fold", "t_latih", "t_prediksi"]],
                              on=["skenario", "model", "fold"], how="left")
                pf["t_total"] = pf["t_latih"] + pf["t_prediksi"]
                break
    d = {"oof": oof, "kondisi": kondisi, "per_fold": pf,
         "ringkas": hitung_ringkas(pf, oof, kondisi)}
    if NAMA_BERKAS["fitur"] in berkas:
        d["fitur"] = _csv(berkas[NAMA_BERKAS["fitur"]])
    if NAMA_BERKAS["noise_fold"] in berkas:
        d["noise_fold"] = _csv(berkas[NAMA_BERKAS["noise_fold"]])
    for k in ("noise_recall", "noise_dist"):
        if NAMA_BERKAS[k] in berkas:
            d[k] = _csv(berkas[NAMA_BERKAS[k]], index_col=0)
    return d


@st.cache_resource(show_spinner="Membaca hasil eksperimen...")
def parse_folder(folder, kunci):
    berkas = {n: (Path(folder) / n).read_bytes() for n in BERKAS_DIKENAL if (Path(folder) / n).exists()}
    return _bangun(berkas)


@st.cache_resource(show_spinner="Membaca hasil eksperimen...")
def parse_unggahan(_isi, kunci):
    berkas = {}
    for nama, data in _isi:
        if nama.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    n = Path(info.filename).name
                    if n in BERKAS_DIKENAL and not info.is_dir():
                        berkas[n] = z.read(info)
        elif nama in BERKAS_DIKENAL:
            berkas[nama] = data
    return _bangun(berkas)


def folder_default():
    for f in ("hasil", ".", "data", "output"):
        if (Path(f) / NAMA_BERKAS["oof"]).exists():
            return f
    return "hasil"


def tema_gelap():
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


with st.sidebar:
    html("<div class='bag' style='font-size:1.1rem;margin-top:1.2rem'>Sumber data</div>")
    unggah = st.file_uploader("Unggah paket .zip atau berkas CSV", type=["zip", "csv"],
                              accept_multiple_files=True,
                              help="Paling mudah: unggah paket_hasil_penelitian.zip dari Bagian 12 notebook.")
    if unggah:
        DATA = parse_unggahan([(u.name, u.getvalue()) for u in unggah],
                              tuple(sorted((u.name, u.size) for u in unggah)))
    else:
        folder = st.text_input("Atau baca dari folder", value=folder_default())
        kunci = tuple(sorted((n, (Path(folder) / n).stat().st_size, (Path(folder) / n).stat().st_mtime)
                             for n in BERKAS_DIKENAL if (Path(folder) / n).exists()))
        DATA = parse_folder(folder, kunci) if kunci else None
    if DATA is not None:
        ada = [("Prediksi", True), ("Fitur", "fitur" in DATA),
               ("Waktu", "t_total_mean" in DATA["ringkas"].columns), ("Noise", "noise_fold" in DATA)]
        html("<div class='chips'>" + "".join(
            f"<span class='chip {'ok' if ok else 'no'}'>{n}</span>" for n, ok in ada) + "</div>")
    else:
        st.caption("Belum ada data yang terbaca.")
    if tema_gelap():
        st.caption("Tampilan dirancang untuk tema terang. Ubah lewat menu ⋮ → Settings → Theme → Light.")


def onboarding():
    catatan("<b>Hasil eksperimen belum dimuat.</b> Dashboard membaca berkas yang dihasilkan notebook, "
            "jadi semua angka di sini sama dengan angka di notebook.", "peringatan")
    bagian("Cara memuat data")
    st.markdown(
        "1. Jalankan notebook sampai **Bagian 12**, lalu unduh `paket_hasil_penelitian.zip` dari tab Output Kaggle.\n"
        "2. Unggah zip itu lewat sidebar. Atau ekstrak ke folder `hasil/` di samping `app.py`.\n"
        "3. Pilih halaman di menu kiri.")
    bagian("Berkas yang dikenali")
    tabel(pd.DataFrame([
        ("bagian8_prediksi_oof.csv", "Semua halaman (wajib)", "Prediksi 12 kondisi untuk 8.732 audio"),
        ("fitur_urbansound8k.csv", "Data dan fitur, Coba audio", "Matriks 90 fitur"),
        ("bagian9_metrik_per_fold.csv", "Perbandingan model", "Waktu komputasi per fold"),
        ("bagian11B_metrik_per_fold.csv", "Analisis lanjutan", "Hasil uji noise"),
        ("bagian11B_recall_per_kelas.csv", "Analisis lanjutan", "Recall per kelas saat noise"),
        ("bagian11B_distribusi_prediksi.csv", "Analisis lanjutan", "Proporsi prediksi saat noise"),
    ], columns=["Berkas", "Dipakai di", "Isi"]))


def butuh_data():
    if DATA is None:
        onboarding()
        st.stop()


# =============================================================================
# HALAMAN 1: RINGKASAN
# =============================================================================
def susun_temuan():
    oof, R, pf = DATA["oof"], DATA["ringkas"], DATA["per_fold"]
    out = []
    top = R.sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    a = top.iloc[0]
    gap = 0.0
    if len(top) > 1:
        b = top.iloc[1]
        gap = float(a["f1_macro_mean"] - b["f1_macro_mean"])
        d = f1_fold(pf, a["skenario"], a["model"]) - f1_fold(pf, b["skenario"], b["model"])
        menang = int((d > 0).sum())
        if menang >= int(0.8 * len(d)):
            teks = (f"<b>{a['kondisi']}</b> terbaik (macro F1 {idn(a['f1_macro_mean'])}) dan unggul atas "
                    f"{b['kondisi']} di {menang} dari {len(d)} fold.")
        else:
            teks = (f"<b>{a['kondisi']}</b> memiliki macro F1 tertinggi ({idn(a['f1_macro_mean'])}), tetapi selisihnya "
                    f"dengan {b['kondisi']} hanya {idn(abs(d.mean()), 4)} dan menang di {menang} dari {len(d)} fold. "
                    "Keduanya sebaiknya dianggap setara.")
        out.append((INDIGO, teks))
    rentang = R.groupby("model")["f1_macro_mean"].agg(["min", "max"])
    rentang = rentang.loc[[m for m in MODEL_LABEL if m in rentang.index]]
    kalimat = ", ".join(f"{m} {idn(r['min'])} sampai {idn(r['max'])}" for m, r in rentang.iterrows())
    terendah = R.groupby("model")["f1_macro_mean"].mean().idxmin()
    out.append((WARNA_MODEL.get(terendah, MUTED),
                f"Rentang macro F1 menurut algoritma: {kalimat}. Rata-rata terendah ada pada <b>{terendah}</b>."))

    s, m = a["skenario"], a["model"]
    cm = cm_oof(oof, s, m)
    _, rec, _ = prf_per_kelas(cm)
    pt = pasangan_tertukar(cm).iloc[0]
    out.append((CORAL, f"Pada {a['kondisi']}, suara paling mudah dikenali adalah <b>{KELAS[int(rec.argmax())]}</b> "
                f"(recall {idn(rec.max(), 2)}) dan paling sulit <b>{KELAS[int(rec.argmin())]}</b> "
                f"(recall {idn(rec.min(), 2)}). Pasangan yang paling sering tertukar: <b>{pt['pasangan']}</b> "
                f"({pt['total']} kesalahan)."))

    kf = pf.groupby("fold")["f1_macro"].mean()
    kalimat = (f"Macro F1 rata-rata per fold berkisar dari {idn(kf.min())} (fold {kf.idxmin()}) sampai "
               f"{idn(kf.max())} (fold {kf.idxmax()}), rentang {idn(kf.max() - kf.min())}.")
    if kf.max() - kf.min() > gap:
        kalimat += " Rentang ini lebih besar daripada selisih dua model teratas, jadi fold yang dipakai sebagai data uji sangat berpengaruh."
    out.append((TEAL, kalimat))

    sal, p, y = oof["salience"].to_numpy(int), pred(oof, s, m), Y(oof)
    if (sal == 1).any() and (sal == 2).any():
        af, ab = (p[sal == 1] == y[sal == 1]).mean(), (p[sal == 2] == y[sal == 2]).mean()
        if af > ab:
            teks = (f"Rekaman <b>foreground</b> lebih mudah daripada <b>background</b>: accuracy "
                    f"{idn(af)} berbanding {idn(ab)} pada {a['kondisi']}.")
        else:
            teks = f"Accuracy foreground {idn(af)} dan background {idn(ab)} pada {a['kondisi']}."
        out.append(("#F2B134", teks))
    nf = DATA.get("noise_fold")
    if nf is not None and {"model", "kondisi", "accuracy"}.issubset(nf.columns):
        mk = nf["model"].iloc[0]
        g = nf[nf["model"] == mk].groupby("kondisi", sort=False)["accuracy"].mean()
        berat = [k for k in g.index if k != "Asli" and k.split()[0].lstrip("-").isdigit()]
        if "Asli" in g.index and berat:
            k = min(berat, key=lambda x: int(x.split()[0]))
            out.append((CORAL, f"Dengan noise {k}, accuracy {mk} turun dari {idn(g['Asli'])} menjadi {idn(g[k])} "
                        "(model dilatih pada audio bersih)."))
    return out


def halaman_ringkasan():
    judul_halaman("Klasifikasi suara lingkungan",
                  "Membandingkan KNN, SVM, dan Random Forest pada UrbanSound8K: 8.732 rekaman, "
                  "10 jenis suara kota, dan empat kombinasi fitur audio.")
    butuh_data()
    oof, R = DATA["oof"], DATA["ringkas"]
    ib, ia = R["f1_macro_mean"].idxmax(), R["accuracy_mean"].idxmax()
    strip([
        ("Rekaman diuji", idn_int(len(oof)), "tiap rekaman diprediksi satu kali"),
        ("Kondisi eksperimen", str(len(R)), f"{R['skenario'].nunique()} skenario fitur × {R['model'].nunique()} algoritma"),
        ("Macro F1 tertinggi", idn(R.loc[ib, "f1_macro_mean"]), f"{R.loc[ib, 'kondisi']}, rata-rata 10 fold"),
        ("Accuracy tertinggi", idn(R.loc[ia, "accuracy_mean"]), f"{R.loc[ia, 'kondisi']}, rata-rata 10 fold"),
    ])

    k_best = R.loc[ib, "kondisi"]
    s, m = k_best.split("-")
    _, rec, _ = prf_per_kelas(cm_oof(oof, s, m))
    urut = np.argsort(-rec)
    bagian("Seberapa mudah tiap suara dikenali",
           f"Recall {k_best}: dari 100 rekaman suatu jenis suara, berapa yang ditebak benar.")
    fig = go.Figure(go.Bar(
        x=[NAMA_KELAS[i].replace(" ", "<br>") for i in urut], y=rec[urut],
        marker_color=[WARNA_KELAS[i] for i in urut], text=[f"{v * 100:.0f}%" for v in rec[urut]],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>recall %{y:.3f}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.08], tickformat=".0%")
    fig.update_traces(width=0.62)
    tampil(tata(fig, 360, legenda=False))

    bagian("Temuan utama", "Dihitung otomatis dari data yang dimuat.")
    html("<ul class='temuan'>" + "".join(f"<li style='--c:{c}'>{t}</li>" for c, t in susun_temuan()) + "</ul>")

    with st.expander("Cara membaca angka-angka ini"):
        st.markdown(
            "- **Accuracy**: persen rekaman yang ditebak benar.\n"
            "- **Macro F1**: rata-rata F1 sepuluh kelas dengan bobot sama, sehingga kelas kecil (Gun Shot, Car Horn) sama penting. "
            "Dipakai sebagai ukuran utama karena jumlah rekaman per kelas tidak seimbang.\n"
            "- **Std**: seberapa naik-turun hasil antar 10 fold. Selisih antar model yang lebih kecil dari std belum bisa dianggap perbedaan nyata.\n"
            "- **Prediksi out-of-fold**: setiap rekaman diprediksi oleh model yang tidak pernah melihat rekaman itu saat dilatih.\n"
            "- **E1 sampai E4**: E1 hanya MFCC, E2 menambah ZCR, E3 menambah RMS, E4 menambah tiga fitur spektral (Centroid, Bandwidth, Rolloff).")


# =============================================================================
# HALAMAN 2: DATA DAN FITUR
# =============================================================================
def halaman_data():
    judul_halaman("Data dan fitur", "Lihat sebaran rekaman, lalu periksa fitur audio mana yang paling membedakan jenis suara.")
    butuh_data()
    oof, F = DATA["oof"], DATA.get("fitur")
    t1, t2, t3 = st.tabs(["Sebaran data", "Fitur audio", "Skenario fitur"])

    with t1:
        jml = oof.groupby("classID").size().reindex(ID_KELAS)
        c1, c2 = st.columns([3, 2])
        with c1:
            bagian("Rekaman per jenis suara")
            u = jml.sort_values()
            fig = go.Figure(go.Bar(y=[KELAS[i] for i in u.index], x=u.values, orientation="h",
                                   marker_color=[WARNA_KELAS[i] for i in u.index], text=u.values,
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x} rekaman<extra></extra>"))
            fig.update_xaxes(range=[0, jml.max() * 1.15])
            tampil(tata(fig, 380, legenda=False))
        with c2:
            bagian("Rekaman per fold")
            jf = oof.groupby("fold").size()
            fig = go.Figure(go.Bar(x=jf.index.astype(str), y=jf.values, marker_color="#7F8FD6", text=jf.values,
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="Fold %{x}: %{y} rekaman<extra></extra>"))
            fig.update_yaxes(range=[0, jf.max() * 1.15])
            tampil(tata(fig, 380, legenda=False))
        catatan(f"Kelas terbesar {idn_int(jml.max())} rekaman, terkecil {idn_int(jml.min())} ({KELAS[int(jml.idxmin())]}): "
                f"rasio {idn(jml.max() / jml.min(), 2)} : 1. Data tidak seimbang, karena itu macro F1 dipakai sebagai ukuran utama.")

        bagian("Foreground dan background", "Salience: 1 = suara target dominan, 2 = suara target berada di latar.")
        ct = pd.crosstab(oof["classID"], oof["salience"]).reindex(ID_KELAS).fillna(0)
        fig = go.Figure()
        for sal, nama, warna in [(1, "Foreground", INDIGO), (2, "Background", "#F2B134")]:
            if sal in ct.columns:
                fig.add_trace(go.Bar(x=NAMA_KELAS, y=ct[sal], name=nama, marker_color=warna))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(tickangle=-30)
        tampil(tata(fig, 360))

        fpf = oof.groupby("fsID")["fold"].nunique()
        lintas = fpf[fpf > 1].index
        n_lintas = int(oof["fsID"].isin(lintas).sum())
        if len(lintas):
            catatan(f"Ada <b>{len(lintas)}</b> fsID (rekaman sumber) yang muncul di lebih dari satu fold, memengaruhi "
                    f"{n_lintas} rekaman ({idn(n_lintas / len(oof) * 100, 2)}%). Pembagian resmi tidak diubah. "
                    "Dampaknya diukur di Analisis lanjutan.", "peringatan")

    with t2:
        if F is None:
            catatan("Berkas <b>fitur_urbansound8k.csv</b> belum dimuat, jadi bagian ini belum bisa ditampilkan.", "peringatan")
        else:
            bagian("Sebaran fitur menurut jenis suara", "Kotak yang saling tumpang tindih berarti fitur itu kurang bisa membedakan kedua suara.")
            kel = st.radio("Kelompok fitur", ["MFCC", "ZCR", "RMS", "Centroid", "Bandwidth", "Rolloff"], horizontal=True)
            c1, c2 = st.columns(2)
            ukuran = c1.radio("Ringkasan per audio", ["mean", "std"], horizontal=True,
                              format_func=lambda x: "Rata-rata (mean)" if x == "mean" else "Variasi (std)")
            if kel == "MFCC":
                idx = c2.slider("Koefisien MFCC ke-", 1, N_MFCC, 1)
                kol = f"mfcc_{ukuran}_{idx:02d}"
            else:
                kol = f"{kel.lower()}_{ukuran}"
            fig = go.Figure()
            for cid in ID_KELAS:
                fig.add_trace(go.Box(y=F.loc[F["classID"] == cid, kol], name=KELAS[cid], marker_color=WARNA_KELAS[cid],
                                     marker_size=3, line_width=1.3, boxpoints="outliers"))
            fig.update_xaxes(tickangle=-30)
            tampil(tata(fig, 400, legenda=False))

            bagian("Fitur yang paling membedakan antar jenis suara",
                   "Eta kuadrat: porsi variasi fitur yang dijelaskan oleh perbedaan kelas (0 = tidak membedakan, 1 = sempurna).")
            nama = [k for k in NAMA_FITUR if k in F.columns]
            X, yy = F[nama].to_numpy(float), F["classID"].to_numpy(int)
            mu, sst = X.mean(0), ((X - X.mean(0)) ** 2).sum(0)
            ssb = sum((yy == c).sum() * (X[yy == c].mean(0) - mu) ** 2 for c in ID_KELAS)
            eta = pd.Series(np.divide(ssb, sst, out=np.zeros_like(ssb), where=sst > 0), index=nama).nlargest(12)[::-1]
            fig = go.Figure(go.Bar(y=eta.index, x=eta.values, orientation="h", marker_color=INDIGO,
                                   text=[idn(v, 2) for v in eta.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_xaxes(range=[0, min(1, eta.max() * 1.15)])
            tampil(tata(fig, 400, legenda=False))

            m5 = [k for k in ("zcr_mean", "rms_mean", "centroid_mean", "bandwidth_mean", "rolloff_mean") if k in F.columns]
            if len(m5) > 1:
                bagian("Korelasi antar fitur tambahan", "Centroid, Bandwidth, dan Rolloff sama-sama menggambarkan sebaran energi di spektrum, sehingga cenderung berkorelasi.")
                cor = F[m5].corr()
                lab = [k.replace("_mean", "") for k in m5]
                fig = go.Figure(go.Heatmap(z=cor.values, x=lab, y=lab, zmin=-1, zmax=1, xgap=2, ygap=2,
                                           colorscale=[[0, "#3F5BD9"], [0.5, "#F7F8FC"], [1, CORAL]],
                                           text=np.round(cor.values, 2), texttemplate="%{text}", showscale=False))
                fig.update_yaxes(autorange="reversed")
                tampil(tata(fig, 380, legenda=False))

    with t3:
        bagian("Empat skenario kombinasi fitur", "Bertingkat: E1 termasuk E2, E2 termasuk E3, E3 termasuk E4. Semua memakai 8.732 rekaman yang sama.")
        fig = go.Figure()
        palet = {"MFCC": INDIGO, "ZCR": "#F2B134", "RMS": TEAL, "CENTROID": CORAL, "BANDWIDTH": "#8A4FBF", "ROLLOFF": "#22A6B3"}
        for g, kolom in KELOMPOK_FITUR.items():
            fig.add_trace(go.Bar(y=[f"{k}: {SKENARIO_LABEL[k]}" for k in SKENARIO_LABEL],
                                 x=[len(kolom) if g in SKENARIO_KELOMPOK[k] else 0 for k in SKENARIO_LABEL],
                                 name=NAMA_KELOMPOK[g], orientation="h", marker_color=palet[g]))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(autorange="reversed")
        tampil(tata(fig, 320))
        tabel(pd.DataFrame({"Skenario": list(SKENARIO_LABEL), "Isi": list(SKENARIO_LABEL.values()),
                            "Jumlah fitur": [JUMLAH_FITUR[k] for k in SKENARIO_LABEL]}))
        catatan("Tiga fitur spektral ditambahkan sekaligus di E4, jadi pengaruh masing-masing tidak dapat dipisahkan.")


# =============================================================================
# HALAMAN 3: PERBANDINGAN MODEL
# =============================================================================
def halaman_model():
    judul_halaman("Perbandingan model", "Bandingkan 12 kondisi eksperimen. Selisih kecil belum tentu bermakna, jadi lihat juga variasi antar fold.")
    butuh_data()
    R, pf = DATA["ringkas"], DATA["per_fold"]
    sk_ada = sorted(R["skenario"].unique())
    md_ada = [m for m in MODEL_LABEL if m in set(R["model"])]
    c1, c2, c3 = st.columns([1.1, 1, 1.4])
    met = c1.selectbox("Metrik", METRIK, index=METRIK.index("f1_macro"), format_func=METRIK_LABEL.get)
    pm = c2.multiselect("Algoritma", md_ada, default=md_ada)
    ps = c3.multiselect("Skenario fitur", sk_ada, default=sk_ada, format_func=lambda s: f"{s}: {SKENARIO_LABEL[s]}")
    if not pm or not ps:
        st.warning("Pilih minimal satu algoritma dan satu skenario.")
        st.stop()

    sub = R[R["skenario"].isin(ps) & R["model"].isin(pm)]
    terbaik = R.loc[R[f"{met}_mean"].idxmax(), "kondisi"]
    fig = go.Figure()
    for m in pm:
        d = sub[sub["model"] == m]
        sel = d["kondisi"] == terbaik
        fig.add_trace(go.Bar(
            name=MODEL_LABEL[m], x=[f"{s}: {SKENARIO_LABEL[s]}" for s in d["skenario"]], y=d[f"{met}_mean"],
            error_y=dict(type="data", array=d[f"{met}_std"], color="#3A4660", thickness=1.2, width=3),
            marker=dict(color=WARNA_MODEL[m], line=dict(color=[INK if v else "rgba(0,0,0,0)" for v in sel],
                                                        width=[2.6 if v else 0 for v in sel])),
            text=[idn(v) for v in d[f"{met}_mean"]], textposition="inside", insidetextanchor="start",
            textangle=-90, textfont=dict(color="white", size=12),
            customdata=d[f"{met}_std"],
            hovertemplate=f"{MODEL_LABEL[m]}<br>%{{x}}<br>{METRIK_LABEL[met]}: %{{y:.4f}} ± %{{customdata:.4f}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.22)
    fig.update_yaxes(range=[0, 1], title=METRIK_LABEL[met])
    tampil(tata(fig, 430))
    catatan(f"Garis tebal hitam menandai kondisi terbaik (<b>{terbaik}</b>). Garis vertikal pada batang adalah std antar fold. "
            "Jika garis dua batang saling tumpang tindih, jangan baca selisihnya sebagai perbedaan nyata.")

    bagian("Peringkat")
    tb = sub.sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    out = pd.DataFrame({
        "Peringkat": np.arange(1, len(tb) + 1), "Kondisi": tb["kondisi"],
        "Jumlah fitur": tb["skenario"].map(JUMLAH_FITUR),
        "Accuracy": tb["accuracy_mean"], "Macro F1": tb["f1_macro_mean"], "Std macro F1": tb["f1_macro_std"]})
    kc = {"Macro F1": st.column_config.ProgressColumn("Macro F1", min_value=0, max_value=1, format="%.4f"),
          "Accuracy": st.column_config.NumberColumn(format="%.4f"),
          "Std macro F1": st.column_config.NumberColumn(format="%.4f")}
    if "t_total_mean" in tb.columns:
        out["Waktu (dtk/fold)"] = tb["t_total_mean"]
        kc["Waktu (dtk/fold)"] = st.column_config.NumberColumn(format="%.3f")
    tabel(out, column_config=kc)

    bagian("Performa tiap fold", "Satu garis per skenario. Garis yang naik-turun bersamaan menunjukkan bahwa kesulitan melekat pada isi fold, bukan pada algoritma.")
    mpf = st.radio("Algoritma", md_ada, horizontal=True, key="pf_model")
    fig = go.Figure()
    for s in sk_ada:
        d = pf[(pf["model"] == mpf) & (pf["skenario"] == s)].sort_values("fold")
        fig.add_trace(go.Scatter(x=d["fold"], y=d[met], mode="lines+markers", name=f"{s}: {SKENARIO_LABEL[s]}",
                                 line=dict(color=WARNA_SKENARIO.get(s, MUTED), width=2.4), marker=dict(size=7)))
    fig.update_xaxes(dtick=1, title="Fold uji")
    fig.update_yaxes(title=METRIK_LABEL[met])
    tampil(tata(fig, 380))
    kf = pf.groupby("fold")[met].mean()
    st.caption(f"Rata-rata seluruh kondisi: fold termudah {kf.idxmax()} ({idn(kf.max())}), fold tersulit {kf.idxmin()} ({idn(kf.min())}), "
               f"rentang {idn(kf.max() - kf.min())}.")

    if len(sk_ada) > 1:
        bagian("Efek menambah fitur", "Perubahan macro F1 antar skenario berurutan, dihitung berpasangan per fold. Anotasi: jumlah fold naik (↑) dan turun (↓).")
        trans = list(zip(sk_ada[:-1], sk_ada[1:]))
        fig = go.Figure()
        for m in md_ada:
            nilai, galat, teks = [], [], []
            for a, b in trans:
                dd = f1_fold(pf, b, m) - f1_fold(pf, a, m)
                nilai.append(dd.mean())
                galat.append(dd.std(ddof=1))
                teks.append(f"{int((dd > 0).sum())}↑ {int((dd < 0).sum())}↓")
            fig.add_trace(go.Bar(name=MODEL_LABEL[m], x=[f"{a} → {b}" for a, b in trans], y=nilai, text=teks,
                                 textposition="outside", marker_color=WARNA_MODEL[m],
                                 error_y=dict(type="data", array=galat, color="#3A4660", thickness=1, width=3),
                                 hovertemplate="%{x}<br>perubahan %{y:+.4f}<extra></extra>"))
        fig.update_layout(barmode="group")
        fig.add_hline(y=0, line_color=INK, line_width=1)
        fig.update_yaxes(title="Perubahan macro F1")
        tampil(tata(fig, 380))

    bagian("Bandingkan dua kondisi", "Uji berpasangan per fold: pilih dua kondisi, lihat selisih dan di berapa fold salah satunya menang.")
    kond = list(R["kondisi"])
    c1, c2 = st.columns(2)
    ka = c1.selectbox("Kondisi A", kond, index=kond.index(terbaik))
    kb = c2.selectbox("Kondisi B", kond, index=next((i for i, x in enumerate(kond) if x != terbaik), 0))
    da = f1_fold(pf, *ka.split("-")) - f1_fold(pf, *kb.split("-"))
    menang = int((da > 0).sum())
    ambang = int(0.8 * len(da))
    strip([("Selisih rata-rata macro F1", sgn(da.mean(), 4), f"A dikurangi B, std {idn(da.std(ddof=1), 4)}"),
           (f"{ka} menang di", f"{menang} dari {len(da)}", "fold"),
           (f"{kb} menang di", f"{int((da < 0).sum())} dari {len(da)}", "fold")])
    if ka != kb:
        if menang >= ambang:
            catatan(f"{ka} unggul konsisten atas {kb}.", "baik")
        elif (da < 0).sum() >= ambang:
            catatan(f"{kb} unggul konsisten atas {ka}.", "baik")
        else:
            catatan("Keunggulan tidak konsisten di semua fold. Jangan klaim satu lebih baik dari yang lain.", "peringatan")

    if "t_total_mean" in R.columns:
        bagian("Performa dan waktu komputasi", "Skala logaritmik. Garis putus-putus adalah batas toleransi dari macro F1 terbaik.")
        tol = st.slider("Toleransi dari macro F1 terbaik", 0.0, 0.05, 0.01, 0.005)
        fig = go.Figure()
        for m in md_ada:
            d = R[R["model"] == m]
            fig.add_trace(go.Scatter(x=d["t_total_mean"], y=d["f1_macro_mean"], mode="markers+text", name=MODEL_LABEL[m],
                                     text=d["kondisi"], textposition="top right", textfont=dict(size=11),
                                     marker=dict(size=13, color=WARNA_MODEL[m], line=dict(color="white", width=1.5))))
        batas = R["f1_macro_mean"].max() - tol
        fig.add_hline(y=batas, line_dash="dash", line_color=MUTED, line_width=1)
        fig.update_xaxes(type="log", title="Waktu latih + prediksi per fold (detik)")
        fig.update_yaxes(title="Macro F1")
        tampil(tata(fig, 420))
        kand = R[R["f1_macro_mean"] >= batas]
        ef = kand.loc[kand["t_total_mean"].idxmin()]
        catatan(f"Dalam toleransi {idn(tol, 3)} dari terbaik ada {len(kand)} kondisi. Yang paling efisien: <b>{ef['kondisi']}</b> "
                f"(macro F1 {idn(ef['f1_macro_mean'])}, {idn(ef['t_total_mean'], 3)} detik per fold). "
                "RF memakai banyak core sedangkan KNN dan SVM satu core, jadi waktu belum sepenuhnya setara.")


# =============================================================================
# HALAMAN 4: ANALISIS KELAS
# =============================================================================
def halaman_kelas():
    judul_halaman("Analisis per kelas", "Cari tahu suara mana yang mudah dikenali dan mana yang sering tertukar.")
    butuh_data()
    oof, R = DATA["oof"], DATA["ringkas"]
    kond = list(R["kondisi"])
    terbaik = R.loc[R["f1_macro_mean"].idxmax(), "kondisi"]
    c1, c2 = st.columns([2, 1.2])
    k = c1.selectbox("Kondisi", kond, index=kond.index(terbaik),
                     format_func=lambda x: f"{x}   ({SKENARIO_LABEL[x.split('-')[0]]})")
    mode = c2.radio("Tampilan matriks", ["Proporsi per baris", "Jumlah"], horizontal=True)
    s, m = k.split("-")
    cm = cm_oof(oof, s, m)
    pre, rec, f1 = prf_per_kelas(cm)

    bagian("Confusion matrix", "Baris = suara sebenarnya, kolom = tebakan model. Diagonal adalah tebakan benar.")
    cA, cB = st.columns([3, 2])
    with cA:
        prop = mode.startswith("Proporsi")
        z = cm / cm.sum(1, keepdims=True) if prop else cm
        teks = [[f"{v:.2f}" if prop else f"{int(v)}" for v in r] for r in z]
        fig = go.Figure(go.Heatmap(z=z, x=NAMA_KELAS, y=NAMA_KELAS, colorscale=SKALA_CM, zmin=0, zmax=1 if prop else None,
                                   text=teks, texttemplate="%{text}", showscale=False, xgap=2, ygap=2,
                                   hovertemplate="Sebenarnya: %{y}<br>Ditebak: %{x}<br>%{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Sebenarnya")
        fig.update_xaxes(tickangle=-40, title="Ditebak model")
        tampil(tata(fig, 560, legenda=False))
    with cB:
        urut = np.argsort(rec)
        fig = go.Figure(go.Bar(y=[KELAS[i] for i in urut], x=rec[urut], orientation="h",
                               marker_color=[WARNA_KELAS[i] for i in urut],
                               text=[idn(v, 2) for v in rec[urut]], textposition="outside", cliponaxis=False,
                               customdata=np.stack([pre[urut], f1[urut], cm.sum(1)[urut]], axis=1),
                               hovertemplate="%{y}<br>recall %{x:.3f}<br>precision %{customdata[0]:.3f}<br>F1 %{customdata[1]:.3f}"
                                             "<br>n = %{customdata[2]}<extra></extra>"))
        fig.update_xaxes(range=[0, 1.12], title="Recall (tersulit di bawah)")
        tampil(tata(fig, 560, legenda=False))

    bagian("Laporan per kelas")
    lap = pd.DataFrame({"Kelas": NAMA_KELAS, "Jumlah": cm.sum(1), "Precision": pre, "Recall": rec, "F1": f1})
    tabel(lap, column_config={
        "Precision": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
        "Recall": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
        "F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})

    bagian("Pasangan yang paling sering tertukar", "Kesalahan dua arah dijumlahkan. Warna gelap: kelas pertama salah dikira kelas kedua, warna terang: sebaliknya.")
    pt = pasangan_tertukar(cm).head(8)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pt["pasangan"], x=pt["i_ke_j"], orientation="h", name="Kelas pertama dikira kedua", marker_color=INDIGO))
    fig.add_trace(go.Bar(y=pt["pasangan"], x=pt["j_ke_i"], orientation="h", name="Kelas kedua dikira pertama", marker_color="#B9B2F2"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Jumlah kesalahan")
    tampil(tata(fig, 400))
    top = pt.iloc[0]
    st.caption(f"Terbanyak: {top['pasangan']} dengan {top['total']} kesalahan "
               f"({idn(top['laju'] * 100, 1)}% dari seluruh rekaman kedua kelas).")

    with st.expander("Bandingkan dengan kondisi lain"):
        k2 = st.selectbox("Kondisi pembanding", [x for x in kond if x != k], key="k2")
        s2, m2 = k2.split("-")
        _, rec2, _ = prf_per_kelas(cm_oof(oof, s2, m2))
        fig = go.Figure()
        fig.add_trace(go.Bar(y=NAMA_KELAS, x=rec, orientation="h", name=k, marker_color=INDIGO))
        fig.add_trace(go.Bar(y=NAMA_KELAS, x=rec2, orientation="h", name=k2, marker_color=TEAL))
        fig.update_layout(barmode="group")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 1], title="Recall")
        tampil(tata(fig, 460))
        sel = pd.DataFrame({"Kelas": NAMA_KELAS, f"Recall {k}": rec, f"Recall {k2}": rec2, "Selisih": rec - rec2})
        tabel(sel, column_config={"Selisih": st.column_config.NumberColumn(format="%+.3f")})
        st.caption("Dua model dengan macro F1 setara bisa punya profil kesalahan berbeda pada tiap kelas.")


# =============================================================================
# HALAMAN 5: ANALISIS LANJUTAN
# =============================================================================
@st.cache_data(show_spinner="Menghitung interval bootstrap...")
def bootstrap_fg_bg(_oof, s, m, banyak=2000):
    y, p, sal = Y(_oof), pred(_oof, s, m), _oof["salience"].to_numpy(int)
    benar = (p == y).astype(float)
    fg = (sal == 1).astype(float)
    bg = 1 - fg
    _, inv = np.unique(_oof["fsID"].to_numpy(), return_inverse=True)
    K = inv.max() + 1
    n_fg, c_fg = np.bincount(inv, weights=fg, minlength=K), np.bincount(inv, weights=fg * benar, minlength=K)
    n_bg, c_bg = np.bincount(inv, weights=bg, minlength=K), np.bincount(inv, weights=bg * benar, minlength=K)
    idx = np.random.default_rng(SEED).integers(0, K, size=(banyak, K))
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (n_fg[idx].sum(1) > 0) & (n_bg[idx].sum(1) > 0)
        sel = (c_fg[idx].sum(1) / n_fg[idx].sum(1) - c_bg[idx].sum(1) / n_bg[idx].sum(1))[ok]
    obs = c_fg.sum() / n_fg.sum() - c_bg.sum() / n_bg.sum()
    lo, hi = np.percentile(sel, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def halaman_lanjutan():
    judul_halaman("Analisis lanjutan", "Foreground dan background, ketahanan terhadap noise, dan pengaruh fsID lintas fold.")
    butuh_data()
    oof, R = DATA["oof"], DATA["ringkas"]
    kond = list(R["kondisi"])
    terbaik = R.loc[R["f1_macro_mean"].idxmax(), "kondisi"]
    y, sal = Y(oof), oof["salience"].to_numpy(int)
    t1, t2, t3 = st.tabs(["Foreground dan background", "Noise", "fsID lintas fold"])

    with t1:
        k = st.selectbox("Kondisi", kond, index=kond.index(terbaik), key="fg_k")
        s, m = k.split("-")
        p = pred(oof, s, m)
        baris = {}
        for kode, nama in [(1, "Foreground"), (2, "Background")]:
            mk = sal == kode
            if mk.any():
                cm = cm_dari(y[mk], p[mk])
                _, _, f1 = prf_per_kelas(cm)
                baris[nama] = (int(mk.sum()), float(np.trace(cm) / cm.sum()), float(f1[np.unique(y[mk])].mean()))
        if len(baris) < 2:
            catatan("Data salience tidak lengkap.", "peringatan")
        else:
            strip([(f"{n}: accuracy", idn(v[1]), f"{idn_int(v[0])} rekaman, macro F1 {idn(v[2])}") for n, v in baris.items()])
            obs, lo, hi = bootstrap_fg_bg(oof, s, m)
            jenis = "baik" if (lo > 0 or hi < 0) else "peringatan"
            akhir = ("Interval tidak memuat 0, arah selisihnya konsisten." if jenis == "baik" else
                     "Interval memuat 0, selisihnya tidak dapat dibedakan dari kebetulan.")
            catatan(f"Selisih accuracy foreground dikurangi background: <b>{sgn(obs)}</b>, interval 95% bootstrap per fsID "
                    f"[{sgn(lo)}; {sgn(hi)}]. {akhir}", jenis)

            bagian("Recall tiap kelas", "Batang berarsir: kurang dari 30 rekaman, hasilnya tidak stabil.")
            fig = go.Figure()
            for kode, nama, warna in [(1, "Foreground", INDIGO), (2, "Background", "#F2B134")]:
                rc, nn = [], []
                for c in ID_KELAS:
                    mk = (y == c) & (sal == kode)
                    nn.append(int(mk.sum()))
                    rc.append(float((p[mk] == c).mean()) if mk.any() else 0.0)
                fig.add_trace(go.Bar(x=NAMA_KELAS, y=rc, name=nama, marker_color=warna,
                                     marker_pattern_shape=["/" if n_ < 30 else "" for n_ in nn],
                                     text=[f"n={n_}" for n_ in nn], textposition="outside", textangle=-90, cliponaxis=False,
                                     hovertemplate="%{x}<br>recall %{y:.3f}<br>%{text}<extra>" + nama + "</extra>"))
            fig.update_layout(barmode="group")
            fig.update_xaxes(tickangle=-30)
            fig.update_yaxes(range=[0, 1.25], tickformat=".0%")
            tampil(tata(fig, 440))

            bagian("Semua kondisi")
            tab = []
            for s_, m_ in DATA["kondisi"]:
                pp, r_ = pred(oof, s_, m_), {"Kondisi": f"{s_}-{m_}"}
                for kode, nama in [(1, "Foreground"), (2, "Background")]:
                    mk = sal == kode
                    r_[f"Accuracy {nama}"] = float((pp[mk] == y[mk]).mean())
                r_["Selisih"] = r_["Accuracy Foreground"] - r_["Accuracy Background"]
                tab.append(r_)
            tabel(pd.DataFrame(tab), column_config={"Selisih": st.column_config.NumberColumn(format="%+.3f"),
                                                    "Accuracy Foreground": st.column_config.NumberColumn(format="%.4f"),
                                                    "Accuracy Background": st.column_config.NumberColumn(format="%.4f")})

    with t2:
        nf, nr, nd = DATA.get("noise_fold"), DATA.get("noise_recall"), DATA.get("noise_dist")
        if nf is None:
            catatan("Berkas <b>bagian11B_metrik_per_fold.csv</b> belum dimuat. Jalankan Bagian 11B notebook, lalu unggah hasilnya.", "peringatan")
        else:
            bagian("Performa saat data uji diberi noise", "Model dilatih pada audio bersih, lalu diuji pada audio yang ditambah white Gaussian noise. SNR kecil berarti noise besar.")
            kolom = st.radio("Metrik", ["accuracy", "f1_macro"], horizontal=True, format_func=METRIK_LABEL.get, key="nz_m")
            g = nf.groupby(["model", "kondisi"], sort=False)[kolom].agg(["mean", "std"]).reset_index()
            n0 = float((y == 0).mean())
            dasar = n0 if kolom == "accuracy" else (2 * n0 / (1 + n0)) / 10
            fig = go.Figure()
            for i, mk in enumerate(g["model"].unique()):
                d = g[g["model"] == mk]
                fig.add_trace(go.Scatter(x=d["kondisi"], y=d["mean"], mode="lines+markers+text", name=mk,
                                         text=[idn(v) for v in d["mean"]], textposition="top center",
                                         error_y=dict(type="data", array=d["std"].fillna(0), thickness=1, width=4),
                                         line=dict(width=2.8, color=[INDIGO, TEAL, CORAL][i % 3]), marker=dict(size=9)))
            fig.add_hline(y=dasar, line_dash="dash", line_color=MUTED,
                          annotation_text="menebak satu kelas terus-menerus", annotation_position="bottom right")
            fig.update_xaxes(title="Kondisi data uji")
            fig.update_yaxes(range=[0, 1], title=METRIK_LABEL[kolom])
            tampil(tata(fig, 420))

            if nr is not None:
                bagian("Recall tiap kelas menurut tingkat noise")
                fig = go.Figure(go.Heatmap(z=nr.values, x=list(nr.columns), y=list(nr.index), zmin=0, zmax=1, xgap=2, ygap=2,
                                           colorscale=SKALA_CM, text=np.round(nr.values, 2), texttemplate="%{text}", showscale=False))
                fig.update_yaxes(autorange="reversed")
                tampil(tata(fig, 440, legenda=False))
            pilihan = [c for c in (nd.columns if nd is not None else []) if c not in ("proporsi_sebenarnya", "Asli")]
            if nd is not None and pilihan:
                bagian("Ke mana prediksi mengalir", "Saat noise besar, sebagian kelas \"menyerap\" hampir semua prediksi. Recall kelas penyerap tampak tinggi, tetapi itu bukan ketahanan.")
                pilih = st.radio("Bandingkan dengan", pilihan, horizontal=True, index=len(pilihan) - 1)
                fig = go.Figure()
                for kol, nama, warna in [("proporsi_sebenarnya", "Proporsi sebenarnya", "#B4BCCB"),
                                         ("Asli", "Prediksi (audio asli)", INDIGO), (pilih, f"Prediksi ({pilih})", CORAL)]:
                    if kol in nd.columns:
                        fig.add_trace(go.Bar(x=list(nd.index), y=nd[kol], name=nama, marker_color=warna))
                fig.update_layout(barmode="group")
                fig.update_xaxes(tickangle=-30)
                fig.update_yaxes(tickformat=".0%", title="Porsi dari seluruh prediksi")
                tampil(tata(fig, 400))
                top = nd[pilih].idxmax()
                catatan(f"Pada {pilih}, <b>{top}</b> menyerap {idn(nd.loc[top, pilih] * 100, 1)}% prediksi, padahal porsi sebenarnya "
                        f"{idn(nd.loc[top, 'proporsi_sebenarnya'] * 100, 1)}%.", "peringatan")
            st.caption("Keterbatasan: hanya white Gaussian noise, satu realisasi noise per file, tanpa augmentasi saat pelatihan.")

    with t3:
        fpf = oof.groupby("fsID")["fold"].nunique()
        lintas = fpf[fpf > 1].index
        mask = oof["fsID"].isin(lintas).to_numpy()
        strip([("fsID unik", idn_int(oof["fsID"].nunique()), "rekaman sumber"),
               ("fsID lintas fold", idn_int(len(lintas)), "muncul di lebih dari satu fold"),
               ("Rekaman terdampak", idn_int(mask.sum()), f"{idn(mask.mean() * 100, 2)}% dari seluruh rekaman")])
        if not mask.any():
            catatan("Tidak ada fsID yang muncul di lebih dari satu fold. Tidak ada indikasi kebocoran antar fold.", "baik")
        else:
            bagian("Rekaman terdampak per kelas")
            per = oof[mask].groupby("classID").size().reindex(ID_KELAS).fillna(0)
            fig = go.Figure(go.Bar(x=NAMA_KELAS, y=per.values, marker_color=WARNA_KELAS, text=per.values.astype(int),
                                   textposition="outside", cliponaxis=False))
            fig.update_xaxes(tickangle=-30)
            tampil(tata(fig, 340, legenda=False))

            bagian("Jika rekaman itu dikeluarkan", "Bila kebocoran fsID menggelembungkan hasil, performa seharusnya turun setelah rekaman terdampak dibuang.")
            bersih = ~mask
            baris = []
            for s_, m_ in DATA["kondisi"]:
                pp = pred(oof, s_, m_)
                a, b = metrik_dari_cm(cm_dari(y, pp)), metrik_dari_cm(cm_dari(y[bersih], pp[bersih]))
                baris.append({"Kondisi": f"{s_}-{m_}", "Accuracy penuh": a["accuracy"], "Accuracy tanpa fsID lintas": b["accuracy"],
                              "Δ Accuracy": b["accuracy"] - a["accuracy"], "Macro F1 penuh": a["f1_macro"],
                              "Macro F1 tanpa fsID lintas": b["f1_macro"], "Δ Macro F1": b["f1_macro"] - a["f1_macro"]})
            ds = pd.DataFrame(baris)
            tabel(ds, column_config={c: st.column_config.NumberColumn(format="%+.4f" if c.startswith("Δ") else "%.4f")
                                     for c in ds.columns if c != "Kondisi"})
            if (ds["Δ Macro F1"] > 0).all():
                catatan("Semua kondisi justru <b>naik</b> setelah rekaman terdampak dibuang. Tidak ada bukti bahwa isu fsID menggelembungkan hasil utama.", "baik")
            elif (ds["Δ Macro F1"] < 0).any():
                catatan(f"{int((ds['Δ Macro F1'] < 0).sum())} kondisi turun setelah rekaman terdampak dibuang. Periksa kemungkinan kebocoran antar fold.", "peringatan")
            st.caption("Pembagian fold resmi tidak diubah. Analisis ini hanya uji sensitivitas.")


# =============================================================================
# HALAMAN 6: COBA AUDIO
# =============================================================================
def ekstrak_fitur_sinyal(y, sr=SAMPLE_RATE):
    """Mengubah satu sinyal audio mono menjadi vektor 90 fitur (sama dengan notebook)."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=128)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    cen = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rol = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    ringkas = []
    for f in (zcr, rms, cen, bw, rol):
        ringkas += [float(f.mean()), float(f.std())]
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), ringkas]).astype(np.float64)


@st.cache_resource(show_spinner="Melatih model (sekali saja, mohon tunggu)...")
def latih_model(_F, skenario, kode, jumlah_baris):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if kode == "KNN":
        model = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(**MODEL_CONFIG["KNN"]))])
    elif kode == "SVM":
        model = Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED, **MODEL_CONFIG["SVM"]))])
    else:
        model = Pipeline([("clf", RandomForestClassifier(**MODEL_CONFIG["RF"]))])
    kol = kolom_skenario(skenario)
    model.fit(_F[kol].to_numpy(float), _F["classID"].to_numpy(int))
    return model


def halaman_audio():
    judul_halaman("Coba dengan rekamanmu", "Unggah rekaman pendek, lalu model menebak jenis suaranya dengan fitur yang sama seperti di penelitian.")
    butuh_data()
    F = DATA.get("fitur")
    if F is None or not set(NAMA_FITUR).issubset(F.columns):
        catatan("Halaman ini membutuhkan <b>fitur_urbansound8k.csv</b> untuk melatih model. Unggah berkas itu lewat sidebar.", "peringatan")
        return
    try:
        import librosa  # noqa: F401
    except ImportError:
        catatan("Paket <b>librosa</b> belum terpasang. Jalankan <code>pip install librosa soundfile</code>, lalu muat ulang.", "peringatan")
        return

    c1, c2 = st.columns(2)
    skenario = c1.selectbox("Kombinasi fitur", list(SKENARIO_LABEL), index=2, format_func=lambda s: f"{s}: {SKENARIO_LABEL[s]}")
    kode = c2.selectbox("Algoritma", list(MODEL_LABEL), index=1, format_func=MODEL_LABEL.get)
    berkas = st.file_uploader("Rekaman suara", type=["wav", "flac", "ogg", "mp3"])
    html("".join(f"<span class='kelaschip'><i style='background:{w}'></i>{n}</span>" for n, w in zip(NAMA_KELAS, WARNA_KELAS)))
    if berkas is None:
        st.caption("Model hanya mengenal sepuluh jenis suara di atas. Rekaman di luar itu tetap akan dipaksa masuk ke salah satunya.")
        return

    import librosa
    data = berkas.getvalue()
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        st.error(f"Rekaman tidak bisa dibaca ({type(e).__name__}). Coba format WAV.")
        return
    if y.size == 0 or not np.isfinite(y).all():
        st.error("Rekaman kosong atau berisi nilai tidak valid.")
        return
    if y.size / SAMPLE_RATE > 4.05:
        if st.toggle("Pakai 4 detik pertama saja", value=True,
                     help="Rekaman latih UrbanSound8K berdurasi maksimal 4 detik. Rekaman yang jauh lebih panjang menggeser nilai fitur."):
            y = y[: 4 * SAMPLE_RATE]
    if y.size < N_FFT:
        y = np.pad(y, (0, N_FFT - y.size))
    y = np.ascontiguousarray(y, dtype=np.float32)

    model = latih_model(F, skenario, kode, len(F))
    x = ekstrak_fitur_sinyal(y)[[NAMA_FITUR.index(k) for k in kolom_skenario(skenario)]]
    proba = model.predict_proba(x[None, :])[0]
    kelas = model.classes_
    urut = np.argsort(-proba)
    top = int(kelas[urut[0]])

    st.audio(data)
    a, b = st.columns([2, 3])
    with a:
        bagian("Hasil tebakan")
        html(f"<div class='hasil' style='--c:{WARNA_KELAS[top]}'><div class='n'>{KELAS[top]}</div>"
             f"<div class='p'>Keyakinan model {idn(proba[urut[0]] * 100, 0)}%. Durasi dianalisis {idn(y.size / SAMPLE_RATE, 1)} detik.</div></div>")
        if proba[urut[0]] < 0.5:
            catatan("Model kurang yakin. Tebakan tertinggi di bawah 50%.", "peringatan")
        st.caption("Angka keyakinan berasal dari model, bukan jaminan ketepatan. Model dilatih pada rekaman lapangan berdurasi pendek.")
    with b:
        bagian("Peluang tiap jenis suara")
        o = np.argsort(proba)
        fig = go.Figure(go.Bar(y=[KELAS[int(kelas[i])] for i in o], x=proba[o], orientation="h",
                               marker_color=[WARNA_KELAS[int(kelas[i])] for i in o],
                               text=[f"{v * 100:.0f}%" for v in proba[o]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
        tampil(tata(fig, 360, legenda=False))

    bagian("Bentuk sinyalnya")
    t = np.arange(len(y)) / SAMPLE_RATE
    langkah = max(1, len(y) // 3000)
    fig = go.Figure(go.Scatter(x=t[::langkah], y=y[::langkah], mode="lines", line=dict(color=INDIGO, width=1)))
    fig.update_xaxes(title="Waktu (detik)")
    fig.update_yaxes(title="Amplitudo")
    tampil(tata(fig, 240, legenda=False))
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=128), ref=np.max)
    langkah = max(1, M.shape[1] // 500)
    waktu = librosa.frames_to_time(np.arange(M.shape[1]), sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    fig = go.Figure(go.Heatmap(z=M[:, ::langkah], x=waktu[::langkah], colorscale=SKALA_MEL,
                               colorbar=dict(title="dB", thickness=10),
                               hovertemplate="%{x:.2f} detik, pita mel %{y}<br>%{z:.0f} dB<extra></extra>"))
    fig.update_xaxes(title="Waktu (detik)")
    fig.update_yaxes(title="Pita mel (bawah = frekuensi rendah)")
    tampil(tata(fig, 320, legenda=False))


# =============================================================================
# NAVIGASI
# =============================================================================
st.navigation([
    st.Page(halaman_ringkasan, title="Ringkasan", icon=":material/dashboard:", default=True),
    st.Page(halaman_data, title="Data dan fitur", icon=":material/library_music:", url_path="data"),
    st.Page(halaman_model, title="Perbandingan model", icon=":material/compare_arrows:", url_path="model"),
    st.Page(halaman_kelas, title="Analisis per kelas", icon=":material/grid_view:", url_path="kelas"),
    st.Page(halaman_lanjutan, title="Analisis lanjutan", icon=":material/insights:", url_path="lanjutan"),
    st.Page(halaman_audio, title="Coba audio", icon=":material/mic:", url_path="audio"),
]).run()
