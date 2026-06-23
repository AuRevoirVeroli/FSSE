import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
from scipy import stats
from E2_Validar import correr_replicas

"""
E2_Parte3.py — Parte 3a: Análisis de Output del Simulador
==========================================================
Simula N_REPLICAS réplicas del supermercado y obtiene estimadores
e intervalos de confianza t-Student (95%) para:
    i)   Promedio de productos por sector
    ii)  Tiempo promedio de espera (sectores, balanzas, cajas)
    iii) Tiempo promedio de permanencia por tipo de cliente
    iv)  Mediana, P25 y P75 de la utilidad (IC por estadísticos de orden)

Se reutiliza correr_replicas() de E2_Validar.py para consistencia
con la Parte 2.

Cómo ejecutar:
--------------
  python E2_Parte3.py

Parámetros clave (sección PARÁMETROS):
  N_REPLICAS      — número de réplicas (100 o 200)
  ALPHA           — nivel de significancia (0.05)
  SEMILLA_MAESTRA — semilla maestra (misma que Parte 2 para consistencia)
"""

# ============================================================
#  PARÁMETROS
# ============================================================
N_REPLICAS      = 200
ALPHA           = 0.05
SEMILLA_MAESTRA = 7   # Misma semilla que la Parte 2 (validación)


# ============================================================
#  FUNCIÓN: IC t-Student para la media
# ============================================================
def intervalo_conf_tstudent(data: np.ndarray, alpha: float = 0.05) -> tuple:
    """
    IC bilateral t-Student para la media muestral.
    Retorna (media, límite_inferior, límite_superior).
    """
    data   = data[~np.isnan(data)]
    n      = len(data)
    media  = np.mean(data)
    se     = stats.sem(data)
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return media, media - t_crit * se, media + t_crit * se


# ============================================================
#  FUNCIÓN: IC para percentiles (aprox. normal al binomial)
# ============================================================
def est_intervalos_percentil(data: np.ndarray, percentil: float,
                              alpha: float = 0.05) -> tuple:
    """
    IC para el p-ésimo percentil usando la aproximación Normal al Binomial
    sobre estadísticos de orden (mismo método que T2 corto_plazo.py).

    percentil : en escala 0-100 (ej. 25, 50, 75).
    Retorna (estimador, límite_inferior, límite_superior).
    """
    data = data[~np.isnan(data)]
    p    = percentil / 100
    z    = stats.norm.ppf(1 - alpha / 2)
    n    = len(data)

    data_orden = np.sort(data)

    # estimador puntual: estadístico de orden ⌈n·p⌉ (1-indexado)
    k = int(np.ceil(n * p))
    k = max(1, min(k, n))
    estimador = data_orden[k - 1]

    # índices del IC: r = ⌊n·p − z·√(n·p·(1−p))⌋,  s = ⌈n·p + z·√(...)⌉
    spread = z * np.sqrt(n * p * (1 - p))
    r = max(1, int(np.floor(n * p - spread)))
    s = min(n, int(np.ceil(n * p + spread)))

    return estimador, data_orden[r - 1], data_orden[s - 1]


# ============================================================
#  FUNCIÓN: imprimir tabla de ICs para medias
# ============================================================
def _tabla_ic_medias(titulo: str, metricas: dict, df, alpha: float):
    """Imprime estimador e IC t-Student para un grupo de métricas."""
    W = 84
    print(f"\n  {titulo}")
    print(f"  {'─'*W}")
    print(f"  {'Métrica':<36} {'Estimador':>12}  {'IC inf 95%':>12}  {'IC sup 95%':>12}  {'Semiancho':>10}")
    print(f"  {'─'*W}")
    for nombre, col in metricas.items():
        data = df[col].values.astype(float)
        med, li, ls = intervalo_conf_tstudent(data, alpha)
        h = (ls - li) / 2
        print(f"  {nombre:<36} {med:>12.4f}  {li:>12.4f}  {ls:>12.4f}  {h:>10.4f}")


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":

    SEP = "=" * 84

    print(f"\n{SEP}")
    print("  PARTE 3a: ANÁLISIS DE OUTPUT DEL SIMULADOR")
    print(f"  N_REPLICAS = {N_REPLICAS}  |  alpha = {ALPHA}  |  semilla_maestra = {SEMILLA_MAESTRA}")
    print(SEP)

    # ── Correr réplicas ─────────────────────────────────────────────────────
    df = correr_replicas(N_REPLICAS, SEMILLA_MAESTRA)

    # ── i) Promedio de productos por sector ─────────────────────────────────
    _tabla_ic_medias(
        "i) Promedio de productos en estantería por sector  [ítems]",
        {
            "Almacén":      "promedio_productos_Almacén",
            "Verdurería":   "promedio_productos_Verdurería",
            "Panadería":    "promedio_productos_Panadería",
            "Refrigerados": "promedio_productos_Refrigerados",
        },
        df, ALPHA
    )

    # ── ii-a) Tiempo de espera en sectores ───────────────────────────────────
    _tabla_ic_medias(
        "ii) Tiempo promedio de espera en sectores  [minutos]",
        {
            "Espera Almacén":      "tiempo_espera_Almacén",
            "Espera Verdurería":   "tiempo_espera_Verdurería",
            "Espera Panadería":    "tiempo_espera_Panadería",
            "Espera Refrigerados": "tiempo_espera_Refrigerados",
        },
        df, ALPHA
    )

    # ── ii-b) Tiempo de espera en balanzas ──────────────────────────────────
    _tabla_ic_medias(
        "ii) Tiempo promedio de espera en balanzas  [minutos]",
        {
            "Balanza Verdurería": "tiempo_balanza_Verdurería",
            "Balanza Panadería":  "tiempo_balanza_Panadería",
        },
        df, ALPHA
    )

    # ── ii-c) Tiempo de espera en cajas ─────────────────────────────────────
    _tabla_ic_medias(
        "ii) Tiempo promedio de espera en cajas  [minutos]",
        {
            "Caja Autoservicio":  "tiempo_caja_Autoservicio",
            "Caja Normal":        "tiempo_caja_Normal",
            "Caja Preferencial":  "tiempo_caja_Preferencial",
        },
        df, ALPHA
    )

    # ── iii) Tiempo de permanencia por tipo de cliente ───────────────────────
    _tabla_ic_medias(
        "iii) Tiempo promedio de permanencia por tipo de cliente  [minutos]",
        {
            "Permanencia Normal":       "tiempo_permanencia_Normal",
            "Permanencia Preferencial": "tiempo_permanencia_Preferencial",
        },
        df, ALPHA
    )

    # ── iv) Percentiles de la utilidad ───────────────────────────────────────
    utilidad = df["utilidad"].values.astype(float)

    print(f"\n  iv) Percentiles de la utilidad del supermercado  [$]")
    print(f"  {'─'*84}")
    print(f"  {'Percentil':<22} {'Estimador':>15}  {'IC inf 95%':>14}  {'IC sup 95%':>14}")
    print(f"  {'─'*84}")
    for nombre, q in [
        ("P25 (percentil 25)", 25),
        ("P50 (mediana)",      50),
        ("P75 (percentil 75)", 75),
    ]:
        est, li, ls = est_intervalos_percentil(utilidad, q, ALPHA)
        print(f"  {nombre:<22} {est:>15.2f}  {li:>14.2f}  {ls:>14.2f}")

    # Estadísticas adicionales de la utilidad
    print(f"\n  Estadísticas descriptivas de utilidad  (N = {len(utilidad)}):")
    media_u, li_u, ls_u = intervalo_conf_tstudent(utilidad, ALPHA)
    print(f"    Media   = {media_u:>15.2f}    IC 95%: [{li_u:.2f},  {ls_u:.2f}]")
    print(f"    Std     = {np.std(utilidad, ddof=1):>15.2f}")
    print(f"    Mínimo  = {np.min(utilidad):>15.2f}")
    print(f"    Máximo  = {np.max(utilidad):>15.2f}")

    print(f"\n{SEP}\n")
