"""
generate_samples.py — Genera file CSV di esempio per testare l'app.
Esegui: python generate_samples.py
Crea 3 file nella cartella sample_data/:
  - load_24h.csv     curva di carico giornaliera (kW)
  - pv_24h.csv       curva fotovoltaico giornaliera (kW)
  - pun_24h.csv      prezzi PUN orari (€/MWh)
"""

import numpy as np
import os

os.makedirs("sample_data", exist_ok=True)
rng = np.random.default_rng(42)
T = 24
hours = np.arange(T)

# Curva di carico tipica industriale
load = (
    50
    + 30 * np.sin(np.pi * (hours - 6) / 12) * (hours >= 6) * (hours <= 20)
    + rng.normal(0, 3, T)
)
load = np.clip(load, 20, 140)

# Curva FV (gaussiana centrata a mezzogiorno)
pv = 80 * np.exp(-0.5 * ((hours - 12) / 3) ** 2) + rng.normal(0, 2, T)
pv = np.clip(pv, 0, 100)

# Prezzi PUN — picco mattutino e serale
pun = (
    60
    + 20 * np.exp(-0.5 * ((hours - 9) / 2) ** 2)
    + 25 * np.exp(-0.5 * ((hours - 19) / 2) ** 2)
    - 10 * np.exp(-0.5 * ((hours - 13) / 2) ** 2)
    + rng.normal(0, 3, T)
)
pun = np.clip(pun, 20, 150)

np.savetxt("sample_data/load_24h.csv",  load, fmt="%.2f")
np.savetxt("sample_data/pv_24h.csv",    pv,   fmt="%.2f")
np.savetxt("sample_data/pun_24h.csv",   pun,  fmt="%.2f")

print("File generati in sample_data/:")
print(f"  load_24h.csv  — min={load.min():.1f} max={load.max():.1f} kW")
print(f"  pv_24h.csv    — min={pv.min():.1f} max={pv.max():.1f} kW")
print(f"  pun_24h.csv   — min={pun.min():.1f} max={pun.max():.1f} €/MWh")
