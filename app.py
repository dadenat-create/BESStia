"""
BESS MILP Optimizer — Streamlit App
Ottimizzazione gestione batteria (BESS) con FV e rete tramite MILP
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

from optimizer import solve_milp, compute_baseline
from utils import load_timeseries, validate_lengths

st.set_page_config(
    page_title="BESS MILP Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0d1117; }
[data-testid="stSidebar"] * { color: #e6edf3 !important; }
.kpi-box { background:#161b22; border:1px solid #30363d; border-radius:8px;
           padding:14px 18px; text-align:center; }
.kpi-label { font-size:11px; text-transform:uppercase; letter-spacing:.08em;
             color:#8b949e; margin-bottom:4px; }
.kpi-value { font-size:26px; font-weight:600; color:#e6edf3; }
.kpi-unit  { font-size:12px; color:#8b949e; }
.stTabs [data-baseweb="tab"] { font-size:13px; }
</style>
""", unsafe_allow_html=True)

# ── SIDEBAR — parametri ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ BESS MILP Optimizer")
    st.markdown("---")

    st.markdown("### 🔋 Parametri Batteria")
    p_bess       = st.number_input("Potenza BESS (kW)",          value=100.0, min_value=1.0, step=10.0)
    e_bess       = st.number_input("Energia BESS (kWh)",         value=400.0, min_value=1.0, step=10.0)
    soc_min_pct  = st.slider("SoC minimo (%)",  0, 100, 10)
    soc_max_pct  = st.slider("SoC massimo (%)", 0, 100, 90)
    soc_init_pct = st.slider("SoC iniziale (%)",0, 100, 50)
    eta_rt       = st.number_input("Rendimento round-trip η²",   value=0.92, min_value=0.5, max_value=1.0, step=0.01, format="%.2f")

    st.markdown("### 🔌 Parametri Rete")
    p_inj_max  = st.number_input("Limite immissione (kW)",  value=200.0, min_value=0.0, step=10.0)
    p_draw_max = st.number_input("Limite prelievo (kW)",    value=200.0, min_value=0.0, step=10.0)
    oneri      = st.number_input("Oneri (€/MWh)",           value=20.0,  min_value=0.0, step=1.0,
                                  help="Componente oneri di sistema per l'autoconsumo da BESS")

    st.markdown("### 🔧 Metodo di Ottimizzazione")
    method = st.selectbox("Solver", ["Greedy MPC (veloce)", "MILP esatto (PuLP)"])
    use_milp = "MILP" in method

    st.markdown("---")
    st.markdown("### 📂 File di Input")
    st.caption("CSV o Excel · colonna singola · kW o €/MWh · orario o 15 min")

    f_load = st.file_uploader("📊 Curva di Carico (kW)",     type=["csv","xlsx","xls"], key="load")
    f_pv   = st.file_uploader("☀️ Curva Produzione FV (kW)", type=["csv","xlsx","xls"], key="pv")
    f_pun  = st.file_uploader("💶 Prezzi PUN (€/MWh)",       type=["csv","xlsx","xls"], key="pun")

    run = st.button("▶ Esegui Ottimizzazione", type="primary", use_container_width=True)

# ── MAIN PANEL ────────────────────────────────────────────────────────────────
st.title("BESS MILP Optimizer")
st.caption("Ottimizzazione gestione batteria con fotovoltaico e rete · Formulazione MILP completa")

if not (f_load and f_pv and f_pun):
    st.info("👈 Carica i 3 file CSV/Excel nella sidebar e configura i parametri, poi premi **Esegui Ottimizzazione**.")

    with st.expander("📖 Formulazione MILP — dettaglio variabili e vincoli"):
        st.markdown("""
**Variabili di flusso**

| Simbolo | Descrizione |
|---------|-------------|
| `cg_t` | Carica da rete → BESS |
| `cpv_t` | Carica da FV → BESS |
| `dg_t` | Scarica BESS → rete |
| `dlpv_t` | Scarica BESS (origine FV) → load |
| `dlgrid_t` | Scarica BESS (origine rete) → load |
| `pvgrid_t` | FV → rete (bypass BESS) |
| `pvload_t` | FV → carico diretto |
| `gridload_t` | Rete → carico |

**Funzione obiettivo (massimizzazione)**

$$\\max \\sum_t \\bigl[ dg_t \\cdot PUN_t - cg_t \\cdot PUN_t - cpv_t \\cdot PUN_t + (dl^{pv}_t + dl^{grid}_t)(Oneri + PUN_t) \\bigr]$$

**Vincoli principali:** mutua esclusione carica/scarica · limiti potenza · bilancio FV · bilancio carico · limiti rete · dinamica SoC separata per origine (FV / rete) · limiti SoC min/max
        """)
    st.stop()

# ── CARICAMENTO DATI ──────────────────────────────────────────────────────────
try:
    load_ts = load_timeseries(f_load, "Carico")
    pv_ts   = load_timeseries(f_pv,   "FV")
    pun_ts  = load_timeseries(f_pun,  "PUN")
except Exception as e:
    st.error(f"Errore lettura file: {e}")
    st.stop()

ok, msg = validate_lengths(load_ts, pv_ts, pun_ts)
if not ok:
    st.warning(msg)

T = min(len(load_ts), len(pv_ts), len(pun_ts))
load_arr = np.array(load_ts[:T], dtype=float)
pv_arr   = np.array(pv_ts[:T],   dtype=float)
pun_arr  = np.array(pun_ts[:T],  dtype=float)

with st.expander(f"📋 Anteprima dati caricati ({T} intervalli)"):
    preview = pd.DataFrame({
        "Carico (kW)": load_arr,
        "FV (kW)":     pv_arr,
        "PUN (€/MWh)": pun_arr,
    })
    st.dataframe(preview.head(48), use_container_width=True)

# ── OTTIMIZZAZIONE ─────────────────────────────────────────────────────────────
if run:
    params = dict(
        P_BESS     = p_bess,
        E_BESS     = e_bess,
        SOC_MIN    = soc_min_pct / 100,
        SOC_MAX    = soc_max_pct / 100,
        SOC_INIT   = soc_init_pct / 100,
        ETA        = eta_rt,
        P_INJ_MAX  = p_inj_max,
        P_DRAW_MAX = p_draw_max,
        ONERI      = oneri / 1000,   # → €/kWh
        USE_MILP   = use_milp,
    )

    with st.spinner("⚙️ Ottimizzazione in corso..."):
        try:
            res = solve_milp(load_arr, pv_arr, pun_arr, params)
        except Exception as e:
            st.error(f"Errore solver: {e}")
            st.stop()

    baseline_cost = compute_baseline(load_arr, pv_arr, pun_arr)
    savings = baseline_cost - res["total_cost"]

    # ── KPI ──────────────────────────────────────────────────────────────────
    st.markdown("### 📊 Risultati")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, "Costo ottimizzato", f"{res['total_cost']:.1f}", "€"),
        (c2, "Risparmio vs baseline", f"{savings:.1f}", "€"),
        (c3, "Risparmio %", f"{savings/abs(baseline_cost)*100:.1f}" if baseline_cost else "–", "%"),
        (c4, "Baseline senza BESS", f"{baseline_cost:.1f}", "€"),
        (c5, "Cicli equivalenti", f"{res['eq_cycles']:.2f}", "cicli"),
        (c6, "Intervalli", f"{T}", "h"),
    ]
    for col, label, val, unit in kpis:
        col.markdown(f"""<div class="kpi-box">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}<span class="kpi-unit"> {unit}</span></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── GRAFICI ───────────────────────────────────────────────────────────────
    hours = list(range(T))
    soc   = res["soc"][:T]

    tab1, tab2, tab3 = st.tabs(["⚡ Potenze & SoC", "🔋 Flussi Batteria", "💶 Economia"])

    # ── TAB 1 ─────────────────────────────────────────────────────────────────
    with tab1:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Potenze sistema (kW)", "Stato di carica SoC (%)"),
                            vertical_spacing=0.1)

        traces_top = [
            ("Carico",        load_arr,                                  "#8b949e", "solid"),
            ("FV prodotto",   pv_arr,                                    "#f0b027", "solid"),
            ("Prelievo rete", res["grid_load"],                          "#378add", "dash"),
            ("Immissione FV", res["pv_grid"],                            "#3a7d0a", "dot"),
            ("Carica BESS",   res["cg"] + res["cpv"],                   "#7c5cbf", "solid"),
            ("Scarica BESS",  -(res["dg"] + res["dlpv"] + res["dlgrid"]),"#d4537e", "solid"),
        ]
        for name, arr, color, dash in traces_top:
            fig.add_trace(go.Scatter(x=hours, y=arr, name=name, mode="lines",
                line=dict(color=color, width=1.5, dash=dash)), row=1, col=1)

        fig.add_trace(go.Scatter(x=hours, y=soc, name="SoC totale",
            fill="tozeroy", fillcolor="rgba(55,138,221,0.08)",
            line=dict(color="#042C53", width=2)), row=2, col=1)
        fig.add_trace(go.Scatter(x=hours, y=res["E_fv"][:T] / p_bess * 100,
            name="SoC-FV", line=dict(color="#f0b027", width=1, dash="dash")), row=2, col=1)
        fig.add_trace(go.Scatter(x=hours, y=res["E_grid"][:T] / p_bess * 100,
            name="SoC-Grid", line=dict(color="#378add", width=1, dash="dot")), row=2, col=1)

        fig.update_yaxes(range=[0, 100], row=2, col=1)
        fig.update_layout(height=520, template="plotly_dark", legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2 ─────────────────────────────────────────────────────────────────
    with tab2:
        fig2 = make_subplots(rows=1, cols=2,
                             subplot_titles=("Flussi di carica (kW)", "Flussi di scarica (kW)"))

        fig2.add_trace(go.Bar(x=hours, y=res["cpv"], name="FV→BESS",   marker_color="#f0b027"), row=1, col=1)
        fig2.add_trace(go.Bar(x=hours, y=res["cg"],  name="Grid→BESS", marker_color="#378add"), row=1, col=1)

        fig2.add_trace(go.Bar(x=hours, y=res["dlpv"],  name="FV-src→load",   marker_color="#d85a30"), row=1, col=2)
        fig2.add_trace(go.Bar(x=hours, y=res["dlgrid"],name="Grid-src→load", marker_color="#7c5cbf"), row=1, col=2)
        fig2.add_trace(go.Bar(x=hours, y=res["dg"],    name="Scarica→rete",  marker_color="#3a7d0a"), row=1, col=2)

        fig2.update_layout(barmode="stack", height=380, template="plotly_dark",
                           legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 3 ─────────────────────────────────────────────────────────────────
    with tab3:
        cum_opt  = np.cumsum(res["cost_per_t"])
        cum_base = np.cumsum([
            (max(0, load_arr[t] - pv_arr[t]) - max(0, pv_arr[t] - load_arr[t])) * pun_arr[t] / 1000
            for t in range(T)
        ])

        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             subplot_titles=("Costo operativo per intervallo (€)", "Costo cumulativo (€)"),
                             vertical_spacing=0.12)

        colors_cost = ["#a32d2d" if v >= 0 else "#0F6E56" for v in res["cost_per_t"]]
        fig3.add_trace(go.Bar(x=hours, y=res["cost_per_t"], name="Costo €",
            marker_color=colors_cost), row=1, col=1)
        fig3.add_trace(go.Scatter(x=hours, y=pun_arr, name="PUN (€/MWh)",
            line=dict(color="#BA7517", width=1.5), yaxis="y3"), row=1, col=1)

        fig3.add_trace(go.Scatter(x=hours, y=cum_base, name="Baseline",
            line=dict(color="#8b949e", width=1.5, dash="dash")), row=2, col=1)
        fig3.add_trace(go.Scatter(x=hours, y=cum_opt, name="Ottimizzato",
            line=dict(color="#378add", width=2),
            fill="tonexty", fillcolor="rgba(55,138,221,0.1)"), row=2, col=1)

        fig3.update_layout(height=520, template="plotly_dark",
                           legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig3, use_container_width=True)

    # ── DOWNLOAD CSV ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📥 Esporta risultati")
    df_out = pd.DataFrame({
        "t":             hours,
        "load_kW":       load_arr,
        "pv_kW":         pv_arr,
        "pun_EUR_MWh":   pun_arr,
        "cg_kW":         res["cg"],
        "cpv_kW":        res["cpv"],
        "dg_kW":         res["dg"],
        "dlpv_kW":       res["dlpv"],
        "dlgrid_kW":     res["dlgrid"],
        "pvgrid_kW":     res["pv_grid"],
        "pvload_kW":     res["pv_load"],
        "gridload_kW":   res["grid_load"],
        "E_fv_kWh":      res["E_fv"][:T],
        "E_grid_kWh":    res["E_grid"][:T],
        "SoC_pct":       soc,
        "cost_EUR":      res["cost_per_t"],
    })
    buf = io.BytesIO()
    df_out.to_csv(buf, index=False)
    st.download_button("⬇️ Scarica risultati CSV", buf.getvalue(),
                       file_name="bess_results.csv", mime="text/csv")
