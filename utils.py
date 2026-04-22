"""
utils.py — Caricamento e validazione serie temporali
Supporta CSV e Excel, separatori vari, header opzionale.
"""

import io
import pandas as pd
import numpy as np
import streamlit as st


def load_timeseries(uploaded_file, label: str) -> np.ndarray:
    """
    Legge un file CSV o Excel caricato via st.file_uploader.
    Tenta di individuare automaticamente la colonna numerica.
    Restituisce np.ndarray 1-D di float.
    """
    name = uploaded_file.name.lower()
    raw  = uploaded_file.read()

    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(raw), header=None)
    else:
        # prova vari separatori
        for sep in [",", ";", "\t", " "]:
            try:
                df = pd.read_csv(io.BytesIO(raw), sep=sep, header=None, engine="python")
                if df.shape[1] >= 1:
                    break
            except Exception:
                continue

    # Trova prima colonna con valori numerici
    series = None
    for col in df.columns:
        candidate = pd.to_numeric(df[col].astype(str).str.replace(",", "."), errors="coerce")
        valid = candidate.dropna()
        if len(valid) > 0:
            series = candidate
            break

    if series is None:
        raise ValueError(f"Impossibile trovare colonna numerica nel file '{label}'.")

    arr = series.dropna().values.astype(float)

    if len(arr) == 0:
        raise ValueError(f"Il file '{label}' non contiene dati validi.")

    return arr


def validate_lengths(load: np.ndarray, pv: np.ndarray, pun: np.ndarray):
    """
    Verifica che le 3 serie abbiano la stessa lunghezza.
    Restituisce (ok: bool, messaggio: str).
    """
    lengths = {"Carico": len(load), "FV": len(pv), "PUN": len(pun)}
    if len(set(lengths.values())) == 1:
        return True, "Serie allineate."

    msg = (
        "⚠️ Le serie hanno lunghezze diverse: "
        + ", ".join(f"{k}={v}" for k, v in lengths.items())
        + ". Verranno troncate al minimo comune."
    )
    return False, msg
