import random
import simpy as s
import numpy as np
from scipy import stats
from puerto import Puerto
 

# parámetros del puerto  (idénticos a main.py)
SIGMA = 10
GAMMA = 12
KAPPA = 100
PSI = 30_000
RHO = 0.4
ETA = 2
 
TAU_CALL = int(np.ceil(0.70 * PSI))
TAU_1 = int(np.ceil(0.80 * PSI))
TAU_2 = int(np.ceil(0.95 * PSI))
DELTA_1 = int(np.ceil(0.80 * GAMMA))
DELTA_2 = int(np.ceil(0.90 * GAMMA))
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
 
DURACION = 5 * 24   # horas
CONTENEDORES_INICIALES = 18000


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
    env    = s.Environment()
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

    esperas   = np.empty(n)
    rechazos  = np.empty(n)
    estadias  = np.empty(n)

    print(f"\nCorriendo {n} réplicas de simulación...")
    for i in range(n):
        if (i + 1) % 20 == 0:
            print(f"  Réplica {i+1}/{n}...")
        esperas[i], rechazos[i], estadias[i] = correr_replica(i, semillas[i])

    print(f"  ¡Listo!\n")
    return esperas, rechazos, estadias

# ============================================================
#  FUNCIÓN: intervalo de confianza con t-student
# ============================================================
def intervalo_conf_tstudent(data: np.ndarray, alpha: float = 0.05) -> tuple:
    """
    Intervalo de confianza bilateral t-Student.
 
    Retorna (media, límite_inferior, límite_superior).
    """
    n      = len(data)
    media  = np.mean(data)
    se     = stats.sem(data)                         # desv. estándar del estimador
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return media, media - t_crit * se, media + t_crit * se

# ============================================================
#  FUNCIÓN: intervalo de confianza probabilidad con normal
# ============================================================
def est_intervalo_probabilidad(S, n, alpha):
    """
    Intervalo de confianza probabilidad.
 
    Retorna (estimador, límite_inferior, límite_superior).
    """
    estimador = S/n
    des_est = np.sqrt(estimador*(1-estimador)/n)
    z = stats.norm.ppf(1-alpha/2)
    return estimador, estimador - z * des_est, estimador + z * des_est

# ============================================================
#  FUNCIÓN: intervalo de confianza percentil con normal
# ============================================================
def est_intervalos_percentil(data: np.ndarray, percentil, alpha):
    """
    Intervalo de confianza para el p-ésimo percentil (aprox. normal).

    percentil : en escala 0-100 (ej. 25, 50, 75)
    Retorna (estimador, límite_inferior, límite_superior).
    """
    p = percentil / 100                       # fracción, ej. 0.25
    z = stats.norm.ppf(1 - alpha / 2)
    n = len(data)

    # np.sort devuelve un nuevo array ordenado (list.sort() devuelve None)
    data_orden = np.sort(data)

    # estimador puntual: estadístico de orden ⌈n·p⌉ (1-indexado → Python: -1)
    k = int(np.ceil(n * p))
    k = max(1, min(k, n))
    estimador = data_orden[k - 1]

    # índices del IC usando aproximación normal al binomial (1-indexados)
    spread = z * np.sqrt(n * p * (1 - p))
    r = int(np.floor(n * p - spread))         # límite inferior usa  -
    s = int(np.ceil(n * p + spread))          # límite superior usa  +
    r = max(1, r)                             # al menos la primera obs.
    s = min(n, s)                             # a lo más la última

    li = data_orden[r - 1]
    ls = data_orden[s - 1]

    return estimador, li, ls


if __name__ == "__main__":

    # parámetros del análisis
    REPLICAS = 100          # réplicas a simular
    ALPHA = 0.05            # nivel de significancia
    ERROR_REL = 0.02        # error relativo para parte b (2 %)
    N0 = 10                 # réplicas piloto
    SEMILLA_MAESTRA = 42    # reproducibilidad
    UMBRAL_BUQUE = 25       # horas – para P(estadía ≤ 25 h)
    ERROR_REL_PROB = 0.10   # error relativo para parte c (10 %)
 
    # cargar datos simulados
    esperas, rechazos, estadias = correr_replicas(REPLICAS, SEMILLA_MAESTRA)

    # proporción de buques que estan menos de 25 horas en el puerto
    prop_25h = np.array([
        np.mean(estadia <= UMBRAL_BUQUE)
        for estadia in estadias
    ])
    n_reps_con_buque = int(np.sum(prop_25h))   # réplicas donde estadía ≤ 25 h

    # inciso a - parte 1 - proporción de camiones rechazados
    media_rechazados, li1, ls1 = intervalo_conf_tstudent(rechazos, ALPHA)
    print(f"""
          a-i)  Proporción media de camiones rechazados
          Estimador (media) = {media_rechazados:.6f}  ({media_rechazados*100:.4f} %)
          IC 95 %           = [{li1:.6f},  {ls1:.6f}]
          Semiancho         = {(ls1 - li1)/2:.6f}""")
    
    # inciso a - parte 2 - 
    # probabilidad que un barco en el puerto este menos de 25 horas
    media_25h, li2, ls2 = est_intervalo_probabilidad(n_reps_con_buque, len(estadias), ALPHA)
    print(f"""
          a-ii)  P(estadía buque ≤ {UMBRAL_BUQUE} h)
          Estimador (media) = {media_25h:.6f}
          IC 95 %           = [{li2:.6f},  {ls2:.6f}]
          Semiancho         = {(ls2 - li2)/2:.6f}""")
    
    # inciso a - parte 3 - 
    # los percentiles 25, 50 y 75 para los tiempos medios de espera de los camiones
    print(f"""
          a-iii)  Percentiles de la espera media de camiones [min]
          (IC bootstrap, {10000:,}""")
    for q in [25, 50, 75]:
        est, lo, hi = est_intervalos_percentil(esperas, q, ALPHA)
        print(f"       P{q:>2}         {est:>12.4f}  {lo:>18.4f}  {hi:>18.4f}")

    # inciso b - parte 1
    # arreglo para facilitar la legibilidad
    datos_output = {
        "Espera media camiones [min]": esperas,
        "Proporción rechazados":       rechazos,
        "Total estadías buques [hrs]": estadias,
    }

    print(f"\nb-i)\n")

    # poblamos con las métricas necesarias
    variabilidad = {}
    for nombre, datos in datos_output.items():
        var  = np.var(datos, ddof=1)
        med  = np.mean(datos)
        vrel = var / med if med != 0 else np.inf
        variabilidad[nombre] = (vrel, datos, var, med)
        print(f"      {nombre:<32}  {var:>12.6f}  {med:>12.6f}  {vrel:>12.6f}")

    # tomar la variable con mayor variabilidad
    nombre_max, (vrel_max, datos_max, var_max, med_max) = max(
        variabilidad.items(), key=lambda kv: kv[1][0]
    )
    print(f"\n      → Mayor variabilidad: '{nombre_max}'")
    print(f"        S²/x̄ = {vrel_max:.6f}")
    print(f"        Esta variable se usa en b-ii y b-iii.")

    # inciso b - parte 2
    # n_min = ceil[ (t_{α/2, n0-1} · s / (γ · x̄))² ]
    x0_ii   = datos_max[:N0]
    s0_ii   = np.std(x0_ii, ddof=1)
    mu0_ii  = np.mean(x0_ii)
    t0_ii   = stats.t.ppf(1 - ALPHA / 2, df=N0 - 1)
    n_analt = int(np.ceil((t0_ii * s0_ii / (ERROR_REL * mu0_ii)) ** 2))

    print(f"""
          \nb-ii) Método analítico  (n0 = {N0}, gamma = {ERROR_REL:.0%})
          Piloto n0={N0}: x̄₀ = {mu0_ii:.4f},  s₀ = {s0_ii:.4f}
          t_{{alpha/2, n0-1}} = t_{{0.025, {N0-1}}} = {t0_ii:.4f}
          Fórmula:  n* = ⌈(t · s₀ / (gamma · x̄₀))²⌉
          n* = ⌈({t0_ii:.4f} * {s0_ii:.4f} / ({ERROR_REL} * {mu0_ii:.4f}))^2⌉
          n* = {n_analt}
          ¿100 réplicas son suficientes? {'Sí' if n_analt <= REPLICAS else 'No'}""")
    
    # inciso b - parte 3
    # Condición de parada: semiancho IC ≤ γ · x̄
    # Comenzamos en n0 y vamos añadiendo una réplica por paso.
    n_seq = N0
    convergido = False
    while n_seq <= len(datos_max):
        muestra  = datos_max[:n_seq]
        media_s  = np.mean(muestra)
        std_s    = np.std(muestra, ddof=1)
        t_s      = stats.t.ppf(1 - ALPHA / 2, df=n_seq - 1)
        semiancho = t_s * std_s / np.sqrt(n_seq)
        if semiancho <= ERROR_REL * media_s:
            convergido = True
            break
        n_seq += 1

    print(f"""
          b-iii) Método secuencial  (n0 = {N0}, γ = {ERROR_REL:.0%})
          Proceso: se parte con n0={N0} y se añade 1 réplica hasta que
          el semiancho del IC cumpla:  h ≤ γ · x̄
          Condición en última iteración:
          n_seq  = {n_seq}
          x̄      = {np.mean(datos_max[:n_seq]):.4f}
          s      = {np.std(datos_max[:n_seq], ddof=1):.4f}
          h      = {t_s * np.std(datos_max[:n_seq], ddof=1) / np.sqrt(n_seq):.4f}
          γ · x̄  = {ERROR_REL * np.mean(datos_max[:n_seq]):.4f}
          n* secuencial = {n_seq if convergido else "> " + str(len(datos_max))}
          ¿100 réplicas son suficientes? {'✓ Sí' if (convergido and n_seq <= REPLICAS) else '✗ No'}

          Comparación:
          Analítico  n* = {n_analt}
          Secuencial n* = {n_seq}
          Ambos métodos usan los mismos datos y una estimación similar de
          s², por lo que sus resultados suelen coincidir o diferir en 1-2
          réplicas. La diferencia proviene de que el método secuencial
          actualiza s² con cada nueva réplica, mientras que el analítico
          la fija en el piloto n0.""")
    
    print(f"\nPARTE 3c: Método analítico para estimación de probabilidades\n")

    print(f"""
  MODELO DE OPTIMIZACIÓN
  ──────────────────────
  Se quiere estimar p = P(estadía buque ≤ {UMBRAL_BUQUE} h) con error
  relativo ≤ γ = {ERROR_REL_PROB:.0%} y nivel de confianza 1-α = {1-ALPHA:.0%}.

  El estimador puntual es p̂ (proporción muestral), con varianza p(1-p)/n.

  Problema de optimización:
    min  n
    s.t. P(|p̂ − p| ≤ γ · p) ≥ 1 − α

  Con aproximación Normal(0,1) para n > 40:
    z_{{α/2}} · √(p̂(1−p̂) / n)  ≤  γ · p̂

  Despejando n:
    n  ≥  z²_{{α/2}} · (1 − p̂) / (γ² · p̂)

  Solución óptima:
    n* = ⌈ z²_{{α/2}} · (1 − p̂) / (γ² · p̂) ⌉
  """)

    z_crit = stats.norm.ppf(1 - ALPHA / 2)    # ≈ 1.96 para α=0.05
    print(f"  Parámetros: z_{{α/2}} = {z_crit:.4f},  γ = {ERROR_REL_PROB},  α = {ALPHA}")
    print(f"  p̂ estimado con las {REPLICAS} réplicas: {media_25h:.6f}\n")
    print(f"  {'n0':>5}  {'p̂ (piloto)':>14}  {'n*':>10}  Comentario")
    print("  " + "─" * 65)

    for n0_c in [10, 50, 100]:
        # Usar las primeras n0_c réplicas (del array prop_25h) como piloto
        p_hat = np.mean(prop_25h[:n0_c]) if n0_c <= len(prop_25h) else media_25h
        if p_hat <= 0:
            n_prob = float("inf")
            comentario = "p̂ = 0, fórmula indefinida"
        else:
            n_prob = int(np.ceil(z_crit**2 * (1 - p_hat) / (ERROR_REL_PROB**2 * p_hat)))
            sufic  = "✓ 100 réplicas bastan" if n_prob <= 100 else f"✗ faltan {n_prob-100} más"
            comentario = sufic
        print(f"  {n0_c:>5}  {p_hat:>14.6f}  {n_prob:>10}  {comentario}")

    print(f"""
          Comentario:
          A medida que n0 aumenta, p̂ converge al valor poblacional y n* se
          estabiliza. Con n0=10 la estimación de p̂ tiene mayor varianza,
          por lo que n* puede sobre- o subestimarse significativamente.
          Con n0=100 se usa la información completa disponible y n* refleja
          mejor cuántas réplicas son necesarias realmente.
          La fórmula supone n > 40 (aprox. Normal); si n* < 40 se debe
          verificar con la distribución binomial exacta.
          """)











