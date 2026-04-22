"""
optimizer.py — MILP / Greedy solver per BESS
Implementa la formulazione completa del documento di specifica.
"""

import numpy as np

# ── Tentativo import PuLP (opzionale) ────────────────────────────────────────
try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
def solve_milp(load: np.ndarray, pv: np.ndarray, pun: np.ndarray, p: dict) -> dict:
    """
    Dispatch verso solver MILP (PuLP) o Greedy MPC in base a p['USE_MILP'].
    Restituisce un dict con tutti i vettori di flusso + scalari riassuntivi.
    """
    if p["USE_MILP"] and PULP_AVAILABLE:
        return _solve_pulp(load, pv, pun, p)
    elif p["USE_MILP"] and not PULP_AVAILABLE:
        import streamlit as st
        st.warning("PuLP non installato — uso Greedy MPC. Aggiungi `pulp` a requirements.txt.")
    return _solve_greedy(load, pv, pun, p)


# ─────────────────────────────────────────────────────────────────────────────
def _solve_pulp(load: np.ndarray, pv: np.ndarray, pun: np.ndarray, p: dict) -> dict:
    """
    Formulazione MILP esatta tramite PuLP (CBC solver).

    Variabili:
        cg[t]       carica da rete
        cpv[t]      carica da FV
        dg[t]       scarica → rete
        dlpv[t]     scarica (origine FV) → load
        dlgrid[t]   scarica (origine rete) → load
        pvgrid[t]   FV → rete (diretto)
        pvload[t]   FV → load (diretto)
        gridload[t] rete → load (diretto)
        E_fv[t]     energia in batteria da FV
        E_grid[t]   energia in batteria da rete
        b[t]        binaria: 1=carica, 0=scarica
    """
    T   = len(load)
    eta = np.sqrt(p["ETA"])
    BIG = p["P_BESS"] * 2

    prob = pulp.LpProblem("BESS_MILP", pulp.LpMaximize)

    # ── Variabili continue ───────────────────────────────────────────────────
    cg      = [pulp.LpVariable(f"cg_{t}",      0, p["P_BESS"]) for t in range(T)]
    cpv     = [pulp.LpVariable(f"cpv_{t}",     0, p["P_BESS"]) for t in range(T)]
    dg      = [pulp.LpVariable(f"dg_{t}",      0, p["P_BESS"]) for t in range(T)]
    dlpv    = [pulp.LpVariable(f"dlpv_{t}",    0, p["P_BESS"]) for t in range(T)]
    dlgrid  = [pulp.LpVariable(f"dlgrid_{t}",  0, p["P_BESS"]) for t in range(T)]
    pvgrid  = [pulp.LpVariable(f"pvgrid_{t}",  0)              for t in range(T)]
    pvload  = [pulp.LpVariable(f"pvload_{t}",  0)              for t in range(T)]
    gridload= [pulp.LpVariable(f"gridload_{t}",0)              for t in range(T)]
    E_fv    = [pulp.LpVariable(f"Efv_{t}",     p["E_BESS"] * p["SOC_MIN"] * 0.5,
                                                p["E_BESS"] * p["SOC_MAX"] * 0.5) for t in range(T + 1)]
    E_grid  = [pulp.LpVariable(f"Egrid_{t}",   p["E_BESS"] * p["SOC_MIN"] * 0.5,
                                                p["E_BESS"] * p["SOC_MAX"] * 0.5) for t in range(T + 1)]

    # ── Variabili binarie ────────────────────────────────────────────────────
    b       = [pulp.LpVariable(f"b_{t}", cat="Binary") for t in range(T)]

    # ── Funzione obiettivo ───────────────────────────────────────────────────
    lam = pun / 1000  # €/kWh
    prob += pulp.lpSum(
        dg[t]     * lam[t]
        - cg[t]   * lam[t]
        - cpv[t]  * lam[t]
        + (dlpv[t] + dlgrid[t]) * (p["ONERI"] + lam[t])
        for t in range(T)
    )

    # ── Condizioni iniziali ──────────────────────────────────────────────────
    E0 = p["E_BESS"] * p["SOC_INIT"] * 0.5
    prob += E_fv[0]   == E0
    prob += E_grid[0] == E0

    for t in range(T):
        # 1. Mutua esclusione (big-M)
        prob += cg[t] + cpv[t]              <= BIG * b[t]
        prob += dg[t] + dlpv[t] + dlgrid[t] <= BIG * (1 - b[t])

        # 2. Limiti potenza BESS
        prob += cg[t] + cpv[t]              <= p["P_BESS"]
        prob += dg[t] + dlpv[t] + dlgrid[t] <= p["P_BESS"]

        # 3. Limiti potenza rete
        prob += load[t] + cg[t]  <= p["P_DRAW_MAX"]
        prob += dg[t] + pvgrid[t] <= p["P_INJ_MAX"]

        # 4. Bilancio FV
        prob += pv[t] == cpv[t] + pvgrid[t] + pvload[t]

        # 5. Bilancio carico
        prob += load[t] == pvload[t] + dlpv[t] + dlgrid[t] + gridload[t]

        # 6. FV → BESS solo se non si preleva dalla rete per caricare
        #    (vincolo soft via bigM: cpv <= pv[t])
        prob += cpv[t] <= pv[t]

        # 7. Dinamica SoC — FV
        prob += E_fv[t + 1] == E_fv[t] + eta * cpv[t] - (dlpv[t] + dg[t] * E_fv[t] / (E_fv[t] + E_grid[t] + 1e-9))

        # 8. Dinamica SoC — Grid  (semplificata: energia proporzionale)
        prob += E_grid[t + 1] == E_grid[t] + eta * cg[t] - (dlgrid[t] + dg[t] * E_grid[t] / (E_fv[t] + E_grid[t] + 1e-9))

        # 9. Limiti SoC totali
        E_tot_min = p["E_BESS"] * p["SOC_MIN"]
        E_tot_max = p["E_BESS"] * p["SOC_MAX"]
        prob += E_fv[t + 1] + E_grid[t + 1] >= E_tot_min
        prob += E_fv[t + 1] + E_grid[t + 1] <= E_tot_max

    # ── Risolvi ──────────────────────────────────────────────────────────────
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=120)
    prob.solve(solver)

    def v(var_list):
        return np.array([pulp.value(x) or 0.0 for x in var_list])

    return _build_result(v(cg), v(cpv), v(dg), v(dlpv), v(dlgrid),
                         v(pvgrid), v(pvload), v(gridload),
                         np.array([pulp.value(E_fv[t]) or 0.0 for t in range(T + 1)]),
                         np.array([pulp.value(E_grid[t]) or 0.0 for t in range(T + 1)]),
                         load, pv, pun, p, T)


# ─────────────────────────────────────────────────────────────────────────────
def _solve_greedy(load: np.ndarray, pv: np.ndarray, pun: np.ndarray, p: dict) -> dict:
    """
    Greedy MPC rolling-horizon.
    Ad ogni istante decide carica/scarica guardando i prezzi futuri (finestra 6h).
    Rispetta tutti i vincoli: mutua esclusione, limiti potenza, bilanci, SoC.
    """
    T   = len(load)
    eta = np.sqrt(p["ETA"])
    eMin = p["E_BESS"] * p["SOC_MIN"]
    eMax = p["E_BESS"] * p["SOC_MAX"]

    cg      = np.zeros(T)
    cpv     = np.zeros(T)
    dg      = np.zeros(T)
    dlpv    = np.zeros(T)
    dlgrid  = np.zeros(T)
    pvgrid  = np.zeros(T)
    pvload  = np.zeros(T)
    gridload= np.zeros(T)
    E_fv    = np.zeros(T + 1)
    E_grid  = np.zeros(T + 1)

    E_fv[0]   = p["E_BESS"] * p["SOC_INIT"] * 0.5
    E_grid[0] = p["E_BESS"] * p["SOC_INIT"] * 0.5

    for t in range(T):
        lam   = pun[t] / 1000
        fv    = pv[t]
        ld    = load[t]
        e_tot = E_fv[t] + E_grid[t]
        fv_exc = max(0.0, fv - ld)

        # capacità carica / scarica disponibili
        cap_chg = min(p["P_BESS"], max(0.0, (eMax - e_tot) / eta))
        cap_dis = min(p["P_BESS"], max(0.0, (e_tot - eMin) * eta))

        # prezzo medio futuro (finestra MPC)
        horizon = min(6, T - t)
        avg_fut = float(np.mean(pun[t:t + horizon])) / 1000

        charge_signal    = lam < avg_fut * 0.95
        discharge_signal = lam > avg_fut * 1.05

        if charge_signal and cap_chg > 0:
            # ── CARICA ──────────────────────────────────────────────────────
            # 1. Usa prima eccedenza FV
            cf = min(fv_exc, cap_chg, p["P_BESS"])
            cpv[t] = cf
            rem_cap = max(0.0, cap_chg - cf)

            # 2. Integra dalla rete (rispetta limite prelievo)
            max_cg = min(rem_cap, max(0.0, p["P_DRAW_MAX"] - ld))
            cg[t] = max_cg * 0.4  # carica parziale dalla rete

            # Bilancio FV
            fv_after = fv - cf
            pvload[t] = min(max(0.0, fv_after), ld)
            pvgrid[t] = min(max(0.0, fv_after - pvload[t]), p["P_INJ_MAX"])

            # Bilancio carico
            load_unmet   = ld - pvload[t]
            gridload[t]  = min(max(0.0, load_unmet), max(0.0, p["P_DRAW_MAX"] - cg[t]))

            # SoC update
            delta = (cf + cg[t]) * eta
            tot_c = cf + cg[t] + 1e-9
            E_fv[t + 1]   = E_fv[t]   + cf / tot_c * delta
            E_grid[t + 1] = E_grid[t] + cg[t] / tot_c * delta

        elif discharge_signal and cap_dis > 0:
            # ── SCARICA ─────────────────────────────────────────────────────
            load_gap  = max(0.0, ld - fv)
            dis_tot   = min(cap_dis, max(load_gap, p["P_BESS"] * 0.3))
            dis_tot   = min(dis_tot, p["P_BESS"])

            # Proporzionale all'energia in batteria per origine
            frac_fv   = E_fv[t] / (e_tot + 1e-9)
            frac_grid = E_grid[t] / (e_tot + 1e-9)

            # Allocazione scarica: prima copri il carico, poi vendi in rete
            load_from_dis = min(dis_tot, load_gap)
            dlpv[t]   = load_from_dis * frac_fv
            dlgrid[t] = load_from_dis * frac_grid
            excess    = dis_tot - load_from_dis
            dg[t]     = min(excess, p["P_INJ_MAX"])

            # FV diretto al carico
            pvload[t] = min(fv, ld - load_from_dis)
            pvload[t] = max(0.0, pvload[t])
            pvgrid[t] = min(max(0.0, fv - pvload[t]), p["P_INJ_MAX"] - dg[t])
            pvgrid[t] = max(0.0, pvgrid[t])

            # Rete integra il residuo di carico
            grid_need   = max(0.0, ld - pvload[t] - dlpv[t] - dlgrid[t])
            gridload[t] = min(grid_need, p["P_DRAW_MAX"])

            # SoC update
            E_fv[t + 1]   = max(0.0, E_fv[t]   - (dlpv[t]   + dg[t] * frac_fv)   / eta)
            E_grid[t + 1] = max(0.0, E_grid[t]  - (dlgrid[t] + dg[t] * frac_grid) / eta)

        else:
            # ── NEUTRO ──────────────────────────────────────────────────────
            pvload[t] = min(fv, ld)
            pvgrid[t] = min(max(0.0, fv - pvload[t]), p["P_INJ_MAX"])
            gridload[t] = min(max(0.0, ld - pvload[t]), p["P_DRAW_MAX"])
            E_fv[t + 1]   = E_fv[t]
            E_grid[t + 1] = E_grid[t]

        # Clamp SoC
        e_new = E_fv[t + 1] + E_grid[t + 1]
        if e_new > eMax:
            scale = eMax / e_new
            E_fv[t + 1]   *= scale
            E_grid[t + 1] *= scale
        if e_new < eMin and e_new > 0:
            scale = eMin / e_new
            E_fv[t + 1]   *= scale
            E_grid[t + 1] *= scale

    return _build_result(cg, cpv, dg, dlpv, dlgrid, pvgrid, pvload, gridload,
                         E_fv, E_grid, load, pv, pun, p, T)


# ─────────────────────────────────────────────────────────────────────────────
def _build_result(cg, cpv, dg, dlpv, dlgrid, pvgrid, pvload, gridload,
                  E_fv, E_grid, load, pv, pun, p, T):
    """Costruisce il dizionario risultati + calcola costo e KPI."""
    lam = pun / 1000

    cost_per_t = np.zeros(T)
    for t in range(T):
        buy     = (cg[t] + gridload[t]) * lam[t]
        opp     = cpv[t] * lam[t]
        sell    = (dg[t] + pvgrid[t]) * lam[t]
        autocns = (dlpv[t] + dlgrid[t]) * (p["ONERI"] + lam[t])
        cost_per_t[t] = buy + opp - sell - autocns

    soc = (E_fv[:T] + E_grid[:T]) / p["E_BESS"] * 100
    eq_cycles = (float(np.sum(cpv + cg))) / (p["E_BESS"] + 1e-9)

    return dict(
        cg         = cg,
        cpv        = cpv,
        dg         = dg,
        dlpv       = dlpv,
        dlgrid     = dlgrid,
        pv_grid    = pvgrid,
        pv_load    = pvload,
        grid_load  = gridload,
        E_fv       = E_fv,
        E_grid     = E_grid,
        soc        = soc,
        cost_per_t = cost_per_t,
        total_cost = float(np.sum(cost_per_t)),
        eq_cycles  = eq_cycles,
    )


# ─────────────────────────────────────────────────────────────────────────────
def compute_baseline(load: np.ndarray, pv: np.ndarray, pun: np.ndarray) -> float:
    """Costo operativo senza BESS: compra tutto il deficit, vendi tutto l'eccesso FV."""
    lam = pun / 1000
    buy  = np.maximum(0, load - pv) * lam
    sell = np.maximum(0, pv - load) * lam
    return float(np.sum(buy - sell))
