# ⚡ BESS MILP Optimizer

Applicazione Streamlit per l'ottimizzazione della gestione di un sistema di accumulo energetico (BESS) in presenza di produzione fotovoltaica e rete elettrica.

Implementa la formulazione MILP completa con tracciamento separato dell'energia per origine (FV / rete).

---

## 🚀 Avvio rapido

```bash
# 1. Clona il repo
git clone https://github.com/tuo-utente/bess-milp-optimizer.git
cd bess-milp-optimizer

# 2. Installa dipendenze
pip install -r requirements.txt

# 3. (Opzionale) Genera dati di esempio
python generate_samples.py

# 4. Avvia l'app
streamlit run app.py
```

---

## 📂 Struttura del progetto

```
bess-milp-optimizer/
├── app.py                  # App principale Streamlit
├── optimizer.py            # Solver MILP (PuLP) + Greedy MPC
├── utils.py                # Caricamento file CSV/Excel
├── generate_samples.py     # Genera dati di test
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Tema dark
└── sample_data/            # (generato da generate_samples.py)
    ├── load_24h.csv
    ├── pv_24h.csv
    └── pun_24h.csv
```

---

## 📊 Input

Carica 3 file **CSV** o **Excel** (colonna singola di valori numerici):

| File | Unità | Descrizione |
|------|-------|-------------|
| Curva di carico | kW | Consumo netto (post-autoconsumo FV) |
| Curva FV | kW | Produzione fotovoltaica in eccesso |
| Prezzi PUN | €/MWh | Prezzo energia orario |

I file possono contenere **24** (giornaliero), **96** (quartorario giornaliero), **720** (mensile), **8760** (annuale) o qualsiasi numero di righe. Le 3 serie vengono allineate al minimo comune.

---

## ⚙️ Formulazione MILP

### Indici
- `t ∈ T` — intervalli temporali

### Variabili
| Simbolo | Descrizione |
|---------|-------------|
| `cg_t` | Carica da rete → BESS |
| `cpv_t` | Carica da FV → BESS |
| `dg_t` | Scarica BESS → rete |
| `dlpv_t` | Scarica (origine FV) → carico |
| `dlgrid_t` | Scarica (origine rete) → carico |
| `pvgrid_t` | FV → rete (bypass) |
| `pvload_t` | FV → carico diretto |
| `gridload_t` | Rete → carico diretto |
| `E_fv_t` | Energia in batteria da FV (kWh) |
| `E_grid_t` | Energia in batteria da rete (kWh) |
| `b_t` | Binaria: 1=carica, 0=scarica |

### Funzione obiettivo (massimizzazione)

```
max Σ_t [ dg_t·PUN_t - cg_t·PUN_t - cpv_t·PUN_t + (dlpv_t + dlgrid_t)·(Oneri + PUN_t) ]
```

### Vincoli
1. **Mutua esclusione** — non si può caricare e scaricare contemporaneamente (big-M)
2. **Limiti potenza BESS** — carica/scarica ≤ P_max
3. **Limiti rete** — prelievo ≤ P_draw_max · immissione ≤ P_inj_max
4. **Bilancio FV** — `PV_t = cpv_t + pvgrid_t + pvload_t`
5. **Bilancio carico** — `Load_t = pvload_t + dlpv_t + dlgrid_t + gridload_t`
6. **Dinamica SoC** separata per origine FV e rete, con efficienza `η = √(η_rt)`
7. **Limiti SoC** — `E_min ≤ E_fv + E_grid ≤ E_max`

---

## 🔧 Parametri configurabili

| Parametro | Default | Descrizione |
|-----------|---------|-------------|
| Potenza BESS | 100 kW | Potenza massima carica/scarica |
| Energia BESS | 400 kWh | Capacità nominale |
| SoC min | 10 % | Limite inferiore stato di carica |
| SoC max | 90 % | Limite superiore stato di carica |
| SoC iniziale | 50 % | Stato di carica a inizio simulazione |
| η round-trip | 0.92 | Efficienza round-trip (η_c × η_d) |
| Limite immissione | 200 kW | Max potenza verso rete |
| Limite prelievo | 200 kW | Max potenza dalla rete |
| Oneri | 20 €/MWh | Oneri di sistema sull'autoconsumo |

---

## 📈 Output

- **KPI**: costo ottimizzato, risparmio vs baseline, cicli equivalenti
- **Tab 1 — Potenze & SoC**: profili di carico, FV, flussi rete + SoC totale e per origine
- **Tab 2 — Flussi batteria**: carica/scarica suddivisa per origine (stacked bar)
- **Tab 3 — Economia**: costo orario, confronto cumulativo ottimizzato vs baseline
- **Export CSV** con tutti i vettori di flusso

---

## 🧩 Solver

- **Greedy MPC** (default, veloce): algoritmo rolling-horizon con finestra 6h
- **MILP esatto** (richiede `pulp`): formulazione lineare intera esatta con CBC solver

---

## 📦 Deploy su Streamlit Cloud

1. Fork il repo su GitHub
2. Vai su [share.streamlit.io](https://share.streamlit.io)
3. Connetti il repo, seleziona `app.py` come entry point
4. Deploy!

---

## 📄 Licenza

MIT
