import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Dashboard BSC Hotel - DWBI 2026",
    page_icon="🏨",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def read_csv_clean(filename: str) -> pd.DataFrame | None:
    """Membaca CSV hasil export phpMyAdmin/Colab dengan penanganan NULL & delimiter."""
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, sep=sep, na_values=["NULL", "null", "NA", ""])
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    return df


@st.cache_data
def load_dashboard_data():
    """Memuat keempat file CSV dashboard dari folder Dashboard."""
    df_monthly = read_csv_clean("vw_hotel_monthly_country_kpi.csv")
    df_status = read_csv_clean("vw_bsc_kpi_status_summary.csv")
    df_eval = read_csv_clean("model_evaluation_kpi2.csv")
    df_imp = read_csv_clean("feature_importance_kpi2.csv")

    if df_monthly is not None:
        num_cols = [
            "date_key", "year_num", "month_num", "is_full_overlap_month",
            "total_bookings", "canceled_bookings", "realized_bookings",
            "repeated_guests", "realized_revenue", "canceled_revenue",
            "occupied_room_nights", "matched_room_allocations",
            "total_reviews", "high_sat_reviews",
            "predicted_high_risk_bookings", "model_evaluated_bookings",
            "cancellation_rate_pct", "predicted_high_risk_pct",
            "repeated_guest_rate_pct", "room_allocation_accuracy_pct",
            "avg_length_of_stay_nights", "avg_adr_realized",
            "avg_csat_score", "high_satisfaction_pct",
        ]
        for col in num_cols:
            if col in df_monthly.columns:
                df_monthly[col] = pd.to_numeric(df_monthly[col], errors="coerce")

        # Weighted numerator untuk CSAT agar tetap presisi saat difilter
        df_monthly["sum_reviewer_score_calc"] = (
            df_monthly["avg_csat_score"].fillna(0.0) * df_monthly["total_reviews"].fillna(0)
        )

    if df_status is not None:
        for col in ["kpi_id", "actual_value", "target_value"]:
            if col in df_status.columns:
                df_status[col] = pd.to_numeric(df_status[col], errors="coerce")

    return df_monthly, df_status, df_eval, df_imp


def eval_status(actual: float | None, op: str, target: float) -> str:
    if actual is None or pd.isna(actual):
        return "Belum Ada Data"
    if op == "<=":
        return "Tercapai" if actual <= target else "Tidak Tercapai"
    if op == ">=":
        return "Tercapai" if actual >= target else "Tidak Tercapai"
    return "Tidak Tercapai"


def compute_kpis(df: pd.DataFrame) -> list[dict]:
    """Menghitung 5 KPI BSC secara presisi dari additive measures (anti average-of-averages)."""
    tot_book = df["total_bookings"].sum()
    canc_book = df["canceled_bookings"].sum()
    real_book = df["realized_bookings"].sum()
    rep_guest = df["repeated_guests"].sum()
    occ_nights = df["occupied_room_nights"].sum()
    tot_rev = df["total_reviews"].sum()
    sum_score = df["sum_reviewer_score_calc"].sum()
    pred_risk = df["predicted_high_risk_bookings"].sum()
    model_eval = df["model_evaluated_bookings"].sum()

    k1 = round(100.0 * canc_book / tot_book, 2) if tot_book > 0 else None
    k2 = round(100.0 * pred_risk / model_eval, 2) if model_eval > 0 else None
    k3 = round(100.0 * rep_guest / tot_book, 2) if tot_book > 0 else None
    k4 = round(sum_score / tot_rev, 2) if tot_rev > 0 else None
    k5 = round(occ_nights / real_book, 2) if real_book > 0 else None

    specs = [
        ("KPI_01", "Tingkat Pembatalan Reservasi", "Deskriptif", k1, "<=", 25.0, "%"),
        ("KPI_02", "Prediksi Risiko Pembatalan (ML)", "Prediktif", k2, "<=", 25.0, "%"),
        ("KPI_03", "Tingkat Pelanggan Berulang", "Deskriptif", k3, ">=", 8.0, "%"),
        ("KPI_04", "Rata-rata Skor Kepuasan (CSAT)", "Deskriptif", k4, ">=", 8.80, "/10"),
        ("KPI_05", "Rata-rata Durasi Menginap (ALOS)", "Deskriptif", k5, ">=", 3.50, "malam"),
    ]
    rows = []
    for code, name, atype, val, op, tgt, unit in specs:
        rows.append(
            {
                "Kode": code,
                "Nama KPI": name,
                "Tipe": atype,
                "Nilai Aktual": val,
                "Target": f"{op} {tgt:.2f} {unit}",
                "unit": unit,
                "Status": eval_status(val, op, tgt),
            }
        )
    return rows


# =============================================================================
# LOAD DATA & HEADER
# =============================================================================
df_monthly, df_status, df_eval, df_imp = load_dashboard_data()

st.title("🏨 Dashboard Balanced Scorecard — Pariwisata & Perhotelan")
st.caption(
    "Perspektif Pelanggan (Customer) | Integrasi Data Multi-Format: "
    "`hotel_bookings.csv` (CSV) & `Hotel_Reviews2.json` (JSON)"
)

if df_monthly is None or df_monthly.empty:
    st.error("File `vw_hotel_monthly_country_kpi.csv` tidak ditemukan di folder `Dashboard`.")
    st.stop()

# =============================================================================
# SIDEBAR FILTERS
# =============================================================================
st.sidebar.header("Filter Dashboard")
only_full_24 = st.sidebar.checkbox(
    "Hanya 24 Bulan Irisan Penuh (2015-08 s.d. 2017-07)",
    value=True,
    help="Menyamakan cakupan waktu dengan vw_bsc_kpi_status_summary agar bebas bias bulan parsial.",
)

df_filtered = df_monthly.copy()
if only_full_24 and "is_full_overlap_month" in df_filtered.columns:
    df_filtered = df_filtered[df_filtered["is_full_overlap_month"] == 1]

years = sorted(df_filtered["year_num"].dropna().astype(int).unique().tolist())
sel_years = st.sidebar.multiselect("Tahun", years, default=[])
if sel_years:
    df_filtered = df_filtered[df_filtered["year_num"].isin(sel_years)]

seasons = sorted(df_filtered["season"].dropna().unique().tolist())
sel_seasons = st.sidebar.multiselect("Musim (Season)", seasons, default=[])
if sel_seasons:
    df_filtered = df_filtered[df_filtered["season"].isin(sel_seasons)]

continents = sorted(df_filtered["continent"].dropna().unique().tolist())
sel_continents = st.sidebar.multiselect("Benua", continents, default=[])
if sel_continents:
    df_filtered = df_filtered[df_filtered["continent"].isin(sel_continents)]

countries = sorted(df_filtered["country_name"].dropna().unique().tolist())
sel_countries = st.sidebar.multiselect("Negara Asal Tamu", countries, default=[])
if sel_countries:
    df_filtered = df_filtered[df_filtered["country_name"].isin(sel_countries)]

st.sidebar.divider()
st.sidebar.info(
    f"**Cakupan Data Terfilter:**\n\n"
    f"- **Baris (Bulan × Negara):** {len(df_filtered):,}\n"
    f"- **Total Reservasi:** {int(df_filtered['total_bookings'].sum()):,}\n"
    f"- **Total Ulasan:** {int(df_filtered['total_reviews'].sum()):,}"
)

if df_filtered.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih.")
    st.stop()

# =============================================================================
# TABS UTAMA
# =============================================================================
tab1, tab2 = st.tabs(
    ["📊 Ringkasan BSC & Performa Pelanggan", "🤖 Data Mining (KPI 2) & Rekomendasi Eksekutif"]
)

# -----------------------------------------------------------------------------
# TAB 1: RINGKASAN BSC & PERFORMA PELANGGAN
# -----------------------------------------------------------------------------
with tab1:
    kpi_rows = compute_kpis(df_filtered)

    st.subheader("1. Kartu Skor 5 KPI Perspektif Pelanggan")
    cols = st.columns(5)
    for idx, k in enumerate(kpi_rows):
        with cols[idx]:
            val_str = (
                f"{k['Nilai Aktual']:.2f} {k['unit']}"
                if k["Nilai Aktual"] is not None
                else "Belum Ada Data"
            )
            badge = (
                "🟢 Tercapai"
                if k["Status"] == "Tercapai"
                else ("🔴 Tidak Tercapai" if k["Status"] == "Tidak Tercapai" else "⚪ Belum Ada Data")
            )
            st.metric(
                label=f"{k['Kode']} • {k['Nama KPI']}",
                value=val_str,
                delta=f"{badge} ({k['Target']})",
                delta_color="normal" if k["Status"] == "Tercapai" else "inverse",
            )

    with st.expander("Tabel Evaluasi Status 5 KPI BSC (Tercapai / Tidak Tercapai)", expanded=True):
        no_extra_filter = (
            only_full_24 and not sel_years and not sel_seasons and not sel_continents and not sel_countries
        )
        if df_status is not None and no_extra_filter:
            df_kpi_disp = df_status[
                [
                    "kpi_code", "kpi_name", "analytics_type", "source_dataset",
                    "actual_value", "target_operator", "target_value", "unit", "kpi_status",
                ]
            ].rename(
                columns={
                    "kpi_code": "Kode",
                    "kpi_name": "Nama KPI",
                    "analytics_type": "Tipe",
                    "source_dataset": "Sumber Data",
                    "actual_value": "Nilai Aktual",
                    "target_operator": "Operator",
                    "target_value": "Target",
                    "unit": "Satuan",
                    "kpi_status": "Status",
                }
            )
        else:
            df_kpi_disp = pd.DataFrame(kpi_rows)[
                ["Kode", "Nama KPI", "Tipe", "Nilai Aktual", "Target", "Status"]
            ]

        def highlight_status(val):
            if val == "Tercapai":
                return "background-color: #DCFCE7; color: #166534; font-weight: bold;"
            if val == "Tidak Tercapai":
                return "background-color: #FEE2E2; color: #991B1B; font-weight: bold;"
            return ""

        st.dataframe(
            df_kpi_disp.style.map(highlight_status, subset=["Status"]),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # --- GRAFIK TREN BULANAN ---
    st.subheader("2. Tren Bulanan Pembatalan Aktual vs Prediksi Risiko (ML)")
    monthly_agg = (
        df_filtered.groupby("period_ym", as_index=False)
        .agg(
            total_bookings=("total_bookings", "sum"),
            canceled_bookings=("canceled_bookings", "sum"),
            realized_bookings=("realized_bookings", "sum"),
            occupied_room_nights=("occupied_room_nights", "sum"),
            predicted_high_risk_bookings=("predicted_high_risk_bookings", "sum"),
            model_evaluated_bookings=("model_evaluated_bookings", "sum"),
            total_reviews=("total_reviews", "sum"),
            sum_score=("sum_reviewer_score_calc", "sum"),
        )
        .sort_values("period_ym")
    )
    monthly_agg["Cancellation Rate (%)"] = (
        100.0 * monthly_agg["canceled_bookings"] / monthly_agg["total_bookings"]
    )
    monthly_agg["Prediksi Risiko Batal (%)"] = (
        100.0
        * monthly_agg["predicted_high_risk_bookings"]
        / monthly_agg["model_evaluated_bookings"].replace(0, float("nan"))
    )

    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=monthly_agg["period_ym"],
            y=monthly_agg["Cancellation Rate (%)"].round(2),
            mode="lines+markers",
            name="KPI 1: Pembatalan Aktual (%)",
            line=dict(color="#DC2626", width=2.5),
        )
    )
    if monthly_agg["Prediksi Risiko Batal (%)"].notna().any():
        fig_trend.add_trace(
            go.Scatter(
                x=monthly_agg["period_ym"],
                y=monthly_agg["Prediksi Risiko Batal (%)"].astype(float).round(2),
                mode="lines+markers",
                name="KPI 2: Prediksi Risiko ML (%)",
                line=dict(color="#2563EB", width=2, dash="dot"),
            )
        )
    fig_trend.add_hline(
        y=25.0, line_dash="dash", line_color="#16A34A", annotation_text="Target Maksimal (25%)"
    )
    fig_trend.update_layout(
        xaxis_title="Periode (YYYY-MM)",
        yaxis_title="Persentase (%)",
        hovermode="x unified",
        height=380,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # --- MUSIM & BENUA ---
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("3. Durasi Menginap (ALOS) per Musim")
        season_agg = df_filtered.groupby("season", as_index=False).agg(
            occupied_room_nights=("occupied_room_nights", "sum"),
            realized_bookings=("realized_bookings", "sum"),
        )
        season_agg["ALOS (Malam)"] = (
            season_agg["occupied_room_nights"] / season_agg["realized_bookings"].replace(0, float("nan"))
        ).round(2)
        fig_season = px.bar(
            season_agg,
            x="season",
            y="ALOS (Malam)",
            text="ALOS (Malam)",
            color="ALOS (Malam)",
            color_continuous_scale="Blues",
        )
        fig_season.add_hline(
            y=3.50, line_dash="dash", line_color="#16A34A", annotation_text="Target (3.50)"
        )
        fig_season.update_layout(height=340, coloraxis_showscale=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_season, use_container_width=True)

    with c2:
        st.subheader("4. Rata-rata Skor Kepuasan (CSAT) per Benua")
        cont_agg = df_filtered.groupby("continent", as_index=False).agg(
            total_reviews=("total_reviews", "sum"),
            sum_score=("sum_reviewer_score_calc", "sum"),
        )
        cont_agg = cont_agg[cont_agg["total_reviews"] > 0].copy()
        cont_agg["Avg CSAT"] = (cont_agg["sum_score"] / cont_agg["total_reviews"]).round(2)
        fig_cont = px.bar(
            cont_agg.sort_values("Avg CSAT", ascending=False),
            x="continent",
            y="Avg CSAT",
            text="Avg CSAT",
            color="Avg CSAT",
            color_continuous_scale="Teal",
        )
        fig_cont.add_hline(
            y=8.80, line_dash="dash", line_color="#16A34A", annotation_text="Target (8.80)"
        )
        fig_cont.update_yaxes(range=[0, 10])
        fig_cont.update_layout(height=340, coloraxis_showscale=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_cont, use_container_width=True)

    # --- PETA & TOP 10 NEGARA ---
    st.subheader("5. Analisis Geografis per Negara Asal Tamu")
    geo_agg = df_filtered.groupby(["iso3_code", "country_name", "continent"], as_index=False).agg(
        total_bookings=("total_bookings", "sum"),
        canceled_bookings=("canceled_bookings", "sum"),
        realized_bookings=("realized_bookings", "sum"),
        repeated_guests=("repeated_guests", "sum"),
        occupied_room_nights=("occupied_room_nights", "sum"),
        total_reviews=("total_reviews", "sum"),
        sum_score=("sum_reviewer_score_calc", "sum"),
    )
    geo_agg["Cancellation (%)"] = (
        100.0 * geo_agg["canceled_bookings"] / geo_agg["total_bookings"]
    ).round(2)
    geo_agg["Repeated (%)"] = (
        100.0 * geo_agg["repeated_guests"] / geo_agg["total_bookings"]
    ).round(2)
    geo_agg["ALOS (Malam)"] = (
        geo_agg["occupied_room_nights"] / geo_agg["realized_bookings"].replace(0, float("nan"))
    ).round(2)
    geo_agg["Avg CSAT"] = (
        geo_agg["sum_score"] / geo_agg["total_reviews"].replace(0, float("nan"))
    ).round(2)

    m1, m2 = st.columns([1.2, 1])
    with m1:
        fig_map = px.choropleth(
            geo_agg[geo_agg["iso3_code"] != "UNK"],
            locations="iso3_code",
            locationmode="ISO-3",
            color="Cancellation (%)",
            hover_name="country_name",
            hover_data={"total_bookings": True, "ALOS (Malam)": True, "Avg CSAT": True},
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 60],
            title="Peta Tingkat Pembatalan per Negara Asal Tamu",
        )
        fig_map.update_layout(height=420, margin=dict(t=40, b=10, l=0, r=0))
        st.plotly_chart(fig_map, use_container_width=True)

    with m2:
        st.markdown("**Top 10 Negara dengan Volume Reservasi Terbesar**")
        top10 = geo_agg.sort_values("total_bookings", ascending=False).head(10)[
            [
                "country_name", "iso3_code", "total_bookings",
                "Cancellation (%)", "Repeated (%)", "Avg CSAT", "ALOS (Malam)",
            ]
        ].rename(columns={"country_name": "Negara", "iso3_code": "ISO", "total_bookings": "Bookings"})
        st.dataframe(top10, use_container_width=True, hide_index=True, height=380)


# -----------------------------------------------------------------------------
# TAB 2: DATA MINING (KPI 2) & REKOMENDASI EKSEKUTIF
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("1. Evaluasi Model Klasifikasi Pembatalan Reservasi (`is_canceled`)")
    if df_eval is not None:
        best_row = df_eval.sort_values("Accuracy", ascending=False).iloc[0]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Model Terbaik", str(best_row["Model"]))
        e2.metric("Accuracy", f"{best_row['Accuracy']:.2f}%")
        e3.metric("F1-Score", f"{best_row['F1-Score']:.2f}%")
        e4.metric("ROC-AUC", f"{best_row['ROC-AUC']:.2f}%")
        st.dataframe(df_eval, use_container_width=True, hide_index=True)
    else:
        st.info("File `model_evaluation_kpi2.csv` tidak ditemukan.")

    st.subheader("2. Faktor Utama Penyebab Pembatalan (Top Feature Importance)")
    if df_imp is not None:
        top_imp = df_imp.sort_values("Importance", ascending=False).head(10).sort_values("Importance")
        fig_imp = px.bar(
            top_imp,
            x="Importance",
            y="Feature",
            orientation="h",
            text=top_imp["Importance"].round(3),
            color="Importance",
            color_continuous_scale="Blues",
        )
        fig_imp.update_layout(height=400, coloraxis_showscale=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_imp, use_container_width=True)
    else:
        st.info("File `feature_importance_kpi2.csv` tidak ditemukan.")

    st.divider()
    st.subheader("3. Rekomendasi Strategis bagi Tim Eksekutif")
    r1, r2 = st.columns(2)
    with r1:
        st.warning(
            "**1. Pengendalian Pembatalan (KPI 1: 36,88% & KPI 2: 31,34%)**\n"
            "- Evaluasi skema deposit (`deposit_type`) dan terapkan konfirmasi ulang H-14 bagi pemesanan `lead_time` panjang serta tamu dengan riwayat `previous_cancellations > 0`.\n"
            "- Fokuskan mitigasi pada pasar domestik **Portugal (`PRT`)** yang merupakan fitur negara teratas pemicu batal (**57,01%**), sembari mempertahankan segmen Eropa Barat (`DEU` 16,54%, `FRA` 17,76%, `GBR` 20,01%) yang sudah **Tercapai (≤ 25%)**."
        )
    with r2:
        st.info(
            "**2. Peningkatan Loyalitas, Kepuasan, & ALOS (KPI 3, 4, & 5)**\n"
            "- Luncurkan **paket *Extended Stay*** (diskon malam ke-4+ atau bundling *weekend–weekday*) untuk mengangkat **ALOS** dari **3,35 malam** melampaui target **3,50 malam** (meniru perilaku tamu `GBR` 4,94 malam & `IRL` 5,22 malam).\n"
            "- Tingkatkan akurasi alokasi kamar (`is_room_matched` masuk Top 7 fitur penentu batal) serta program retensi pasca-menginap untuk mendorong **Repeated Guest Rate** dari **3,17%** menuju **≥ 8,00%**."
        )
