import random
import numpy as np
import pandas as pd
import scipy.stats as st
import mann_whitney_utest as mwu
from scipy.stats import mannwhitneyu
import simpy
from puerto import Puerto


"""
validacion.py — Parte 2: Validación del modelo de simulación del puerto
=======================================================================
Implementa dos métodos estadísticos para validar el modelo:
  1. Test U de Mann-Whitney (no paramétrico, dos muestras)
  2. IC de Welch (intervalo de confianza para zeta = μ_real - μ_sim)

Cómo ejecutar:
--------------
  python validacion.py

Parámetros clave (modificar en la sección PARÁMETROS al inicio):
  N_REPLICAS      — número de réplicas de simulación a correr (recomendado: 200)
  ALPHA           — nivel de significancia (default: 0.05)
  CSV_PATH        — ruta al archivo con datos reales del puerto
  SEMILLA_MAESTRA — semilla para generar las semillas de cada réplica

Archivos requeridos:
  puerto.py           — clase Puerto con la lógica de simulación (Parte 1)
  validar_puerto.csv  — datos reales del puerto (200 filas, 3 columnas de métricas)
"""

# ============================================================
#  PARÁMETROS  (actualmente son los predeterminados - ajustar a preferencia)
# ============================================================
N_REPLICAS = 200       # réplicas de simulación (= tamaño muestra real)
ALPHA = 0.05           # nivel de significancia
CSV_PATH = "validar_puerto.csv"
SEMILLA_MAESTRA = 7
DURACION = 5 * 24      # 5 días en horas (igual que los datos reales)
SCI_PY = False         # utilizar scipy para test mann-whitney = True

# Parámetros del puerto (idénticos a main.py)
SIGMA = 10
GAMMA = 12
KAPPA = 100
PSI = 30000
RHO = 0.4
ETA = 2
CONTENEDORES_INICIALES = 18000

TAU_CALL = int(np.ceil(0.7  * PSI))
TAU_1 = int(np.ceil(0.8  * PSI))
TAU_2 = int(np.ceil(0.95 * PSI))
DELTA_1 = int(np.ceil(0.8  * GAMMA))
DELTA_2 = int(np.ceil(0.9  * GAMMA))
DELTA_3 = GAMMA

LAMBDA = 100
MIN_CONT_CAMION = 1
MAX_CONT_CAMION = 2
T_MIN_1ER_TREN = 8
T_MAX_1ER_TREN = 10
T_MIN_2DO_TREN = 17
T_MAX_2DO_TREN = 19
MIN_CONT_TREN = 30
MAX_CONT_TREN = 40
SHAPE_DESC = 3.5
SCALE_DESC = 1
SHAPE_CARGA = 0.5
SCALE_CARGA = 2
SHAPE_BUQUE = 8
SCALE_BUQUE = 2
FACTOR_CAP_MIN = 8
FACTOR_CAP_MAX = 30


# ============================================================
#  FUNCIÓN: correr una réplica del simulador
# ============================================================
def correr_replica(replica_id: int, semilla: int):
    """
    Instancia y ejecuta una réplica de 5 días del puerto.

    Retorna:
        espera    (float)  — espera media de camiones atendidos [min]
        rechazo   (float)  — tasa de rechazo de camiones [0,1]
        est_total (float)  — estadía total de buques en esa réplica [hrs]
                             (np.nan si no llegó ningún buque)
    """
    env = simpy.Environment()
    puerto = Puerto(
        env, False, replica_id, None,
        SIGMA, GAMMA, KAPPA, PSI, RHO, ETA,
        TAU_CALL, TAU_1, TAU_2, DELTA_1, DELTA_2, DELTA_3,
        CONTENEDORES_INICIALES
    )
    puerto.setear_parametros_distribuciones(
        LAMBDA, MIN_CONT_CAMION, MAX_CONT_CAMION,
        T_MIN_1ER_TREN, T_MAX_1ER_TREN, T_MIN_2DO_TREN, T_MAX_2DO_TREN,
        MIN_CONT_TREN, MAX_CONT_TREN,
        SHAPE_DESC, SCALE_DESC, SHAPE_CARGA, SCALE_CARGA,
        SHAPE_BUQUE, SCALE_BUQUE, FACTOR_CAP_MIN, FACTOR_CAP_MAX
    )

    espera, rechazo, estadias = puerto.iniciar_simulacion(
        DURACION, replica_id, seed=semilla, nombre_log=None
    )

    # Para validar usamos la estadía total por réplica (un valor por período de 5 días)
    est_total = np.sum(estadias) if len(estadias) > 0 else 0

    return espera, rechazo, est_total

# ============================================================
#  FUNCIÓN: correr N réplicas y recolectar métricas
# ============================================================
def correr_replicas(n: int, semilla_maestra: int):
    """
    Corre n réplicas del simulador.

    Retorna tres arrays (uno por métrica), cada uno de largo n.
    Las réplicas sin buques producen np.nan en estadía (se manejan luego).
    """
    random.seed(semilla_maestra)
    semillas = [random.randint(0, 1_000_000) for _ in range(n)]

    esperas = np.empty(n)
    rechazos = np.empty(n)
    estadias = np.empty(n)

    print(f"\nCorriendo {n} réplicas de simulación...")
    for i in range(n):
        if (i + 1) % 20 == 0:
            print(f"  Réplica {i+1}/{n}...")
        esperas[i], rechazos[i], estadias[i] = correr_replica(i, semillas[i])

    print(f"  ¡Listo!\n")
    return esperas, rechazos, estadias

# ============================================================
#  FUNCIÓN: Test U de Mann-Whitney
# ============================================================
def mann_whitney(datos_reales: np.ndarray, datos_sim: np.ndarray,
                 nombre_metrica: str, alpha: float, sci_py: bool):
    """
    Contrasta H0: ambas muestras provienen de la misma distribución.

    Usa la aproximación asintótica Normal (válida cuando nx, ny ≥ 7).
    Reporta el estadístico U, el p-value y la conclusión.
    """
    # Eliminar NaN antes del test
    x = datos_reales[~np.isnan(datos_reales)]
    y = datos_sim[~np.isnan(datos_sim)]

    # tamaño de los conjuntos
    nx, ny = len(x), len(y)

    # se puede calcular con el test implementado manual o con scipy
    if sci_py:
        # SciPy con corrección de continuidad para muestras grandes
        U_stat, p_value = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")

    else:
        # test implementado manualmente
        U_stat = mwu.calcular_U(x, y)
        p_value = mwu.calcular_valor_p_U(U_stat, nx, ny)

    print(f"\n{'─'*55}")
    print(f"  Test Mann-Whitney — {nombre_metrica}")
    print(f"{'─'*55}")
    print(f"  n_real = {nx},  n_sim = {ny}")
    print(f"  U      = {U_stat:.4f}")
    print(f"  p-value= {p_value:.4f}")
    if p_value > alpha:
        print(f"  → No se rechaza H0  (p={p_value:.4f} > significancia={alpha})")
        print(f"    Las distribuciones son estadísticamente similares ✓")
    else:
        print(f"  → Se rechaza H0  (p={p_value:.4f} ≤ significancia={alpha})")
        print(f"    Hay diferencia estadísticamente significativa ✗")

    return p_value

# ============================================================
#  FUNCIÓN: IC de Welch para zeta = μ_real − μ_sim
# ============================================================
def ic_welch(datos_reales: np.ndarray, datos_sim: np.ndarray,
             nombre_metrica: str, alpha: float):
    """
    Construye un IC al (1-alpha)% para zeta = μ_real - μ_sim usando el método de Welch.

    - Si 0 ∈ IC → no hay diferencia significativa → modelo compatible con datos reales
    - Si 0 ∉ IC → diferencia significativa → posible problema de validez

    El método de Welch NO asume igualdad de varianzas entre las dos muestras,
    lo que es apropiado porque el simulador y el sistema real pueden tener
    varianzas distintas.
    """
    # Eliminar NaN
    x = datos_reales[~np.isnan(datos_reales)]
    y = datos_sim[~np.isnan(datos_sim)]

    # tamaño de los conjuntos
    nx, ny = len(x), len(y)

    # media de los conjuntos
    x_bar, y_bar = np.mean(x), np.mean(y)

    # varianza muestral de los conjuntos
    s2x, s2y = np.var(x, ddof=1), np.var(y, ddof=1)

    # Estimador de zeta y su varianza
    zeta_hat = x_bar - y_bar
    var_zeta = s2x / nx + s2y / ny

    # Grados de libertad de Welch-Satterthwaite
    df = (var_zeta)**2 / (
        (s2x / nx)**2 / (nx - 1) + (s2y / ny)**2 / (ny - 1)
    )

    # estadistico t para determinar intervalo de confianza
    t_crit = st.t.ppf(1 - alpha / 2, df=df)
    margen = t_crit * np.sqrt(var_zeta)

    # intervalos de confianza
    ic_inf = zeta_hat - margen
    ic_sup = zeta_hat + margen

    print(f"\n{'─'*55}")
    print(f"  IC Welch — {nombre_metrica}")
    print(f"{'─'*55}")
    print(f"  n_real          = {nx},  n_sim = {ny}")
    print(f"  μ_real          = {x_bar:.4f}  |  μ_sim = {y_bar:.4f}")
    print(f"  zeta_gorro      = μ_real - μ_sim = {zeta_hat:.4f}")
    print(f"  Var(zeta_gorro) = {var_zeta:.6f}  |  df = {df:.2f}")
    print(f"  t_crit ({100*(1-alpha):.0f}%, df={df:.1f}) = {t_crit:.4f}")
    print(f"  IC {100*(1-alpha):.0f}%: [{ic_inf:.4f},  {ic_sup:.4f}]")
    if ic_inf <= 0 <= ic_sup:
        print(f"  → 0 ∈ IC: no hay diferencia significativa ✓")
    else:
        print(f"  → 0 ∉ IC: diferencia significativa ✗")

    return ic_inf, ic_sup


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":

    # cargar datos reales
    print(f"Cargando datos reales desde '{CSV_PATH}'...")
    df_real = pd.read_csv(CSV_PATH)

    print(f"  Columnas detectadas: {list(df_real.columns)}")
    print(f"  Filas: {len(df_real)}\n")
    print(df_real.describe())

    # ajustar los nombres de columna según el CSV de validacion (real)
    cols = df_real.columns.tolist()
    real_esperas  = df_real[cols[0]].values.astype(float)
    real_rechazos = df_real[cols[1]].values.astype(float)
    real_estadias = df_real[cols[2]].values.astype(float)


    # correr N_REPLICAS del simulador
    sim_esperas, sim_rechazos, sim_estadias = correr_replicas(N_REPLICAS, SEMILLA_MAESTRA)


    # resumen estadístico de ambas muestras
    print("\n" + "="*55)
    print("  RESUMEN ESTADÍSTICO")
    print("="*55)
    metricas = [
        ("Espera media camiones [min]", real_esperas,  sim_esperas),
        ("Tasa de rechazo",             real_rechazos, sim_rechazos),
        ("Estadía total buques [hrs]",  real_estadias, sim_estadias),
    ]
    for nombre, real, sim in metricas:
        r = real[~np.isnan(real)]
        s = sim[~np.isnan(sim)]
        print(f"\n  {nombre}")
        print(f"    Real → media={np.mean(r):.4f}  std={np.std(r, ddof=1):.4f}  n={len(r)}")
        print(f"    Sim  → media={np.mean(s):.4f}  std={np.std(s, ddof=1):.4f}  n={len(s)}")

    # método 1: test U de Mann-Whitney
    print("\n\n" + "="*55)
    print("  MÉTODO 1: TEST U DE MANN-WHITNEY")
    print(f"  H0: ambas muestras vienen de la misma distribución")
    print(f"  significancia = {ALPHA}")
    print("="*55)

    p_espera  = mann_whitney(real_esperas,  sim_esperas,  "Espera media camiones [min]", ALPHA, SCI_PY)
    p_rechazo = mann_whitney(real_rechazos, sim_rechazos, "Tasa de rechazo",             ALPHA, SCI_PY)
    p_estadia = mann_whitney(real_estadias, sim_estadias, "Estadía total buques [hrs]",  ALPHA, SCI_PY)

    # método 2: IC de Welch para μ_real − μ_sim
    print("\n\n" + "="*55)
    print("  MÉTODO 2: IC DE WELCH (zeta = μ_real - μ_sim)")
    print(f"  Si 0 ∈ IC → modelo válido para esa métrica")
    print(f"  significancia = {ALPHA}")
    print("="*55)

    ic_espera  = ic_welch(real_esperas,  sim_esperas,  "Espera media camiones [min]", ALPHA)
    ic_rechazo = ic_welch(real_rechazos, sim_rechazos, "Tasa de rechazo",             ALPHA)
    ic_estadia = ic_welch(real_estadias, sim_estadias, "Estadía total buques [hrs]",  ALPHA)

    # conclusión general de validación
    print("\n\n" + "="*55)
    print("  CONCLUSIÓN GENERAL DE VALIDACIÓN")
    print("="*55)

    resultados = {
        "Espera media camiones": {
            "MW":    p_espera  > ALPHA,
            "Welch": ic_espera[0] <= 0 <= ic_espera[1]
        },
        "Tasa de rechazo": {
            "MW":    p_rechazo > ALPHA,
            "Welch": ic_rechazo[0] <= 0 <= ic_rechazo[1]
        },
        "Estadía buques": {
            "MW":    p_estadia > ALPHA,
            "Welch": ic_estadia[0] <= 0 <= ic_estadia[1]
        },
    }

    print(f"\n  {'Métrica':<30} {'Mann-Whitney':^15} {'IC Welch':^15}")
    print(f"  {'─'*60}")
    for metrica, res in resultados.items():
        mw_str    = "No rechaza" if res["MW"]    else "Rechaza"
        welch_str = "0 ∈ IC"    if res["Welch"] else "0 ∉ IC"
        print(f"  {metrica:<30} {mw_str:^15} {welch_str:^15}")

    todos_validos = all(v for res in resultados.values() for v in res.values())
    print(f"\n  → Conclusión: el modelo {'ES VÁLIDO' if todos_validos else 'PRESENTA DIFERENCIAS SIGNIFICATIVAS'}")
    print(f"    (usando alpha = {ALPHA}, N_REPLICAS = {N_REPLICAS})")
    print("="*55)