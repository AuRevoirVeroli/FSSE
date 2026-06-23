import random
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mann_whitney_utest as mwu
import simpy
import os
from E2_Parte1 import Operacion_Supermercado

"""
E2_Validar.py — Parte 2: Validación del modelo de simulación del supermercado
=======================================================================
Implementa dos métodos estadísticos para validar el modelo:
  1. Test U de Mann-Whitney (no paramétrico, dos muestras)
  2. IC de Welch (intervalo de confianza para zeta = μ_real - μ_sim)
Además genera histogramas comparativos para cada métrica.

Cómo ejecutar:
--------------
  python E2_Validar.py

Parámetros clave (modificar en la sección PARÁMETROS al inicio):
  N_REPLICAS      — número de réplicas de simulación a correr (recomendado: 200)
  ALPHA           — nivel de significancia (default: 0.05)
  CSV_PATH        — ruta al archivo con datos reales del supermercado
  SEMILLA_MAESTRA — semilla para generar las semillas de cada réplica
  GUARDAR_FIGURAS — True para guardar los histogramas como PNG, False para mostrar

Archivos requeridos:
  E2_Parte1.py              — clase Operacion_Supermercado con la lógica de simulación
  E2_Clientes.py            — clase Clientes
  mann_whitney_utest.py     — implementación manual del test U
  validar_supermercado.csv  — datos reales del supermercado (200 filas, 16 columnas)
"""

# ============================================================
#  PARÁMETROS
# ============================================================
N_REPLICAS      = 200
ALPHA           = 0.05
CSV_PATH        = "validar_supermercado.csv"
SEMILLA_MAESTRA = 7
GUARDAR_FIGURAS = True   # False → mostrar en pantalla, True → guardar PNG

# Nombres de columnas del CSV (en orden)
COLUMNAS = [
    "utilidad",
    "promedio_productos_Almacén",
    "promedio_productos_Verdurería",
    "promedio_productos_Panadería",
    "promedio_productos_Refrigerados",
    "tiempo_espera_Almacén",
    "tiempo_espera_Verdurería",
    "tiempo_espera_Panadería",
    "tiempo_espera_Refrigerados",
    "tiempo_balanza_Verdurería",
    "tiempo_balanza_Panadería",
    "tiempo_caja_Autoservicio",
    "tiempo_caja_Normal",
    "tiempo_caja_Preferencial",
    "tiempo_permanencia_Normal",
    "tiempo_permanencia_Preferencial",
]


# ============================================================
#  FUNCIÓN: correr una réplica del simulador
# ============================================================
def correr_replica(semilla: int) -> dict:
    """
    Instancia y ejecuta una réplica de un día del supermercado.
    Retorna un dict con las 16 métricas de validación.
    """
    env = simpy.Environment()
    super_sim = Operacion_Supermercado(env, debug=False)
    super_sim.iniciar_simulacion(semilla)

    def prom(total, n):
        return total / n if n > 0 else 0.0

    return {
        "utilidad": super_sim.utilidades_generadas - super_sim.costos_operativos_diarios,

        "promedio_productos_Almacén":     super_sim.area_productos[super_sim.estanque_almacen]      / 720,
        "promedio_productos_Verdurería":  super_sim.area_productos[super_sim.estanque_verduleria]   / 720,
        "promedio_productos_Panadería":   super_sim.area_productos[super_sim.estanque_panaderia]    / 720,
        "promedio_productos_Refrigerados": super_sim.area_productos[super_sim.estanque_refrigerados] / 720,

        "tiempo_espera_Almacén":      prom(super_sim.espera_secciones["Almacén"],    super_sim.clientes_almacen),
        "tiempo_espera_Verdurería":   prom(super_sim.espera_secciones["Verdulería"], super_sim.clientes_verduleria),
        "tiempo_espera_Panadería":    prom(super_sim.espera_secciones["Panadería"],  super_sim.clientes_panaderia),
        "tiempo_espera_Refrigerados": prom(super_sim.espera_secciones["Refrigerados"], super_sim.clientes_refrigerados),

        "tiempo_balanza_Verdurería": prom(super_sim.espera_balanzas["Verdulería"], super_sim.uso_balanzas["Verdulería"]),
        "tiempo_balanza_Panadería":  prom(super_sim.espera_balanzas["Panadería"],  super_sim.uso_balanzas["Panadería"]),

        "tiempo_caja_Autoservicio":  prom(super_sim.espera_cajas["Autoservicio"], super_sim.clientes_autoservicio),
        "tiempo_caja_Normal":        prom(super_sim.espera_cajas["Normal"],       super_sim.clientes_normal),
        "tiempo_caja_Preferencial":  prom(super_sim.espera_cajas["Preferente"],   super_sim.clientes_preferente),

        "tiempo_permanencia_Normal":      prom(super_sim.tiempo_permanencia_clientes["normal"],     super_sim.total_clientes_completados["normal"]),
        "tiempo_permanencia_Preferencial": prom(super_sim.tiempo_permanencia_clientes["preferente"], super_sim.total_clientes_completados["preferente"]),
    }


# ============================================================
#  FUNCIÓN: correr N réplicas y recolectar métricas
# ============================================================
def correr_replicas(n: int, semilla_maestra: int) -> pd.DataFrame:
    """
    Corre n réplicas del simulador.
    Retorna un DataFrame con una fila por réplica y una columna por métrica.
    """
    random.seed(semilla_maestra)
    semillas = [random.randint(0, 1_000_000) for _ in range(n)]

    registros = []
    print(f"\nCorriendo {n} réplicas de simulación...")
    for i, sem in enumerate(semillas):
        if (i + 1) % 20 == 0:
            print(f"  Réplica {i+1}/{n}...")
        registros.append(correr_replica(sem))
    print("  ¡Listo!\n")

    return pd.DataFrame(registros, columns=COLUMNAS)


# ============================================================
#  FUNCIÓN: Test U de Mann-Whitney
# ============================================================
def mann_whitney(datos_reales: np.ndarray, datos_sim: np.ndarray,
                 nombre_metrica: str, alpha: float) -> float:
    """
    Contrasta H0: ambas muestras provienen de la misma distribución.
    Usa la implementación manual del test U (igual que en T2).
    """
    x = datos_reales[~np.isnan(datos_reales)]
    y = datos_sim[~np.isnan(datos_sim)]
    nx, ny = len(x), len(y)

    U_stat = mwu.calcular_U(x, y)
    p_value = mwu.calcular_valor_p_U(U_stat, nx, ny)

    print(f"\n{'─'*55}")
    print(f"  Test Mann-Whitney — {nombre_metrica}")
    print(f"{'─'*55}")
    print(f"  n_real = {nx},  n_sim = {ny}")
    print(f"  U      = {U_stat:.4f}")
    print(f"  p-value= {p_value:.4f}")
    if p_value > alpha:
        print(f"  → No se rechaza H0  (p={p_value:.4f} > alpha={alpha})  ✓")
    else:
        print(f"  → Se rechaza H0     (p={p_value:.4f} ≤ alpha={alpha})  ✗")

    return p_value


# ============================================================
#  FUNCIÓN: IC de Welch para zeta = μ_real − μ_sim
# ============================================================
def ic_welch(datos_reales: np.ndarray, datos_sim: np.ndarray,
             nombre_metrica: str, alpha: float) -> tuple:
    """
    Construye un IC al (1-alpha)% para zeta = μ_real - μ_sim usando Welch.
    0 ∈ IC → no hay diferencia significativa → modelo compatible con datos reales.
    """
    x = datos_reales[~np.isnan(datos_reales)]
    y = datos_sim[~np.isnan(datos_sim)]
    nx, ny = len(x), len(y)

    x_bar, y_bar = np.mean(x), np.mean(y)
    s2x, s2y = np.var(x, ddof=1), np.var(y, ddof=1)

    zeta_hat = x_bar - y_bar
    var_zeta = s2x / nx + s2y / ny

    df = (var_zeta)**2 / (
        (s2x / nx)**2 / (nx - 1) + (s2y / ny)**2 / (ny - 1)
    )

    t_crit = st.t.ppf(1 - alpha / 2, df=df)
    margen  = t_crit * np.sqrt(var_zeta)
    ic_inf, ic_sup = zeta_hat - margen, zeta_hat + margen

    print(f"\n{'─'*55}")
    print(f"  IC Welch — {nombre_metrica}")
    print(f"{'─'*55}")
    print(f"  n_real = {nx},  n_sim = {ny}")
    print(f"  μ_real = {x_bar:.4f}  |  μ_sim = {y_bar:.4f}")
    print(f"  zeta_gorro = μ_real - μ_sim = {zeta_hat:.4f}")
    print(f"  Var(zeta_gorro) = {var_zeta:.6f}  |  df = {df:.2f}")
    print(f"  t_crit ({100*(1-alpha):.0f}%, df={df:.1f}) = {t_crit:.4f}")
    print(f"  IC {100*(1-alpha):.0f}%: [{ic_inf:.4f},  {ic_sup:.4f}]")
    if ic_inf <= 0 <= ic_sup:
        print(f"  → 0 ∈ IC: no hay diferencia significativa  ✓")
    else:
        print(f"  → 0 ∉ IC: diferencia significativa         ✗")

    return ic_inf, ic_sup


# ============================================================
#  FUNCIÓN: Histogramas comparativos
# ============================================================
def graficar_histogramas(df_real: pd.DataFrame, df_sim: pd.DataFrame,
                         columnas: list, guardar: bool):
    """
    Genera 4 archivos PNG, cada uno con 4 histogramas superpuestos (real vs simulado).
    Los 16 gráficos se reparten en grupos de 4 métricas consecutivas.
    """
    grupos = [columnas[i:i+4] for i in range(0, len(columnas), 4)]

    for num_fig, grupo in enumerate(grupos, start=1):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for ax, col in zip(axes, grupo):
            r = df_real[col].dropna().values
            s = df_sim[col].dropna().values

            lo = min(r.min(), s.min())
            hi = max(r.max(), s.max())
            bins = np.linspace(lo, hi, 31)

            ax.hist(r, bins=bins, alpha=0.5, color="steelblue", label="Real",     density=True)
            ax.hist(s, bins=bins, alpha=0.5, color="tomato",    label="Simulado", density=True)
            ax.set_title(col.replace("_", " "), fontsize=9)
            ax.set_xlabel("Valor", fontsize=7)
            ax.set_ylabel("Densidad", fontsize=7)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)

        fig.suptitle(
            f"Histogramas Real vs Simulado — Figura {num_fig}/4  "
            f"(N_sim={len(df_sim)}, N_real={len(df_real)})",
            fontsize=12
        )
        plt.tight_layout()

        if guardar:
            out_path = os.path.join(os.path.dirname(__file__),
                                    f"histogramas_validacion_{num_fig}.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"  Figura {num_fig} guardada en: {out_path}")
        else:
            plt.show()

        plt.close(fig)

    if guardar:
        print()


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":

    # Cargar datos reales
    csv_path = os.path.join(os.path.dirname(__file__), CSV_PATH)
    print(f"Cargando datos reales desde '{csv_path}'...")
    df_real = pd.read_csv(csv_path)
    df_real.columns = [c.strip() for c in df_real.columns]  # limpiar espacios
    print(f"  Columnas: {list(df_real.columns)}")
    print(f"  Filas: {len(df_real)}\n")
    print(df_real.describe())

    # Correr réplicas del simulador
    df_sim = correr_replicas(N_REPLICAS, SEMILLA_MAESTRA)

    # Histogramas comparativos
    graficar_histogramas(df_real, df_sim, COLUMNAS, GUARDAR_FIGURAS)

    # Resumen estadístico
    print("\n" + "="*55)
    print("  RESUMEN ESTADÍSTICO")
    print("="*55)
    for col in COLUMNAS:
        r = df_real[col].dropna().values.astype(float)
        s = df_sim[col].dropna().values
        print(f"\n  {col}")
        print(f"    Real → media={np.mean(r):.4f}  std={np.std(r, ddof=1):.4f}  n={len(r)}")
        print(f"    Sim  → media={np.mean(s):.4f}  std={np.std(s, ddof=1):.4f}  n={len(s)}")

    # Método 1: Test U de Mann-Whitney
    print("\n\n" + "="*55)
    print("  MÉTODO 1: TEST U DE MANN-WHITNEY")
    print(f"  H0: ambas muestras vienen de la misma distribución")
    print(f"  significancia = {ALPHA}")
    print("="*55)

    p_values = {}
    for col in COLUMNAS:
        r = df_real[col].dropna().values.astype(float)
        s = df_sim[col].dropna().values
        p_values[col] = mann_whitney(r, s, col, ALPHA)

    # Método 2: IC de Welch para μ_real − μ_sim
    print("\n\n" + "="*55)
    print("  MÉTODO 2: IC DE WELCH (zeta = μ_real - μ_sim)")
    print(f"  Si 0 ∈ IC → modelo válido para esa métrica")
    print(f"  significancia = {ALPHA}")
    print("="*55)

    ic_values = {}
    for col in COLUMNAS:
        r = df_real[col].dropna().values.astype(float)
        s = df_sim[col].dropna().values
        ic_values[col] = ic_welch(r, s, col, ALPHA)

    # Conclusión general
    print("\n\n" + "="*55)
    print("  CONCLUSIÓN GENERAL DE VALIDACIÓN")
    print("="*55)
    print(f"\n  {'Métrica':<40} {'Mann-Whitney':^14} {'IC Welch':^14}")
    print(f"  {'─'*70}")
    for col in COLUMNAS:
        mw_str    = "No rechaza" if p_values[col] > ALPHA else "Rechaza   "
        lo, hi    = ic_values[col]
        welch_str = "0 ∈ IC    " if lo <= 0 <= hi else "0 ∉ IC    "
        print(f"  {col:<40} {mw_str:^14} {welch_str:^14}")

    n_validas = sum(
        (p_values[col] > ALPHA) and (ic_values[col][0] <= 0 <= ic_values[col][1])
        for col in COLUMNAS
    )
    print(f"\n  → {n_validas}/{len(COLUMNAS)} métricas pasan ambos tests")
    print(f"    (alpha = {ALPHA}, N_REPLICAS = {N_REPLICAS})")
    print("="*55)
