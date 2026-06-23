import os
import random
import simpy as s
import numpy as np
from puerto import Puerto
import matplotlib.pyplot as plt
import scipy.stats as st


# ============================================================
#  FUNCIÓN: correr una réplica del simulador
# ============================================================
def correr_replica_estacionario(sigma, gamma, kappa, psi, rho, eta,
                   tau_call, tau_1, tau_2, delta_1, delta_2, delta_3,
                   contenedores_iniciales, landa, min_cont_camion, 
                   max_cont_camion, t_min_1er_tren, t_max_1er_tren, 
                   t_min_2do_tren, t_max_2do_tren, min_cont_tren, 
                   max_cont_tren, shape_desc, scale_desc, shape_carga, 
                   scale_carga, shape_buque, scale_buque, factor_cap_min, 
                   factor_cap_max, duracion, replica_id: int, semilla: int):
    """
    Instancia y ejecuta una réplica de 5 días del puerto.

    Retorna:
        camiones_atendidos  (float) -   cantidad de camiones atendidos en el puerto
        tiempos_espera      (array) -   tiempos de espera de cada camion que fue 
                                        atendido en el puerto
    """
    env = s.Environment()
    puerto = Puerto(
        env, False, replica_id, None,
        sigma, gamma, kappa, psi, rho, eta,
        tau_call, tau_1, tau_2, delta_1, delta_2, delta_3,
        contenedores_iniciales
    )
    puerto.setear_parametros_distribuciones(
        landa, min_cont_camion, max_cont_camion,
        t_min_1er_tren, t_max_1er_tren, t_min_2do_tren, t_max_2do_tren,
        min_cont_tren, max_cont_tren,
        shape_desc, scale_desc, shape_carga, scale_carga,
        shape_buque, scale_buque, factor_cap_min, factor_cap_max
    )

    tiempos_espera, camiones_atendidos = puerto.iniciar_simulacion_estado_estacionario(
        duracion, replica_id, seed=semilla, nombre_log=None
    )

    return np.array(tiempos_espera) * 60, camiones_atendidos  # convertir horas → minutos

# ============================================================
#  FUNCIÓN: correr N réplicas y recolectar m camiones
# ============================================================
def correr_replicas_estacionario(sigma, gamma, kappa, psi, rho, eta,
                   tau_call, tau_1, tau_2, delta_1, delta_2, delta_3,
                   contenedores_iniciales, landa, min_cont_camion, 
                   max_cont_camion, t_min_1er_tren, t_max_1er_tren, 
                   t_min_2do_tren, t_max_2do_tren, min_cont_tren, 
                   max_cont_tren, shape_desc, scale_desc, shape_carga, 
                   scale_carga, shape_buque, scale_buque, factor_cap_min, 
                   factor_cap_max, duracion, n: int, semilla_maestra: int):
    """
    Corre n réplicas del simulador.

    Retorna un array con n arrays con los correspondientes tiempos de
    llegada de los primeros m camiones. Es decir, retorna una matriz de
    n por m.
    """
    random.seed(semilla_maestra)
    semillas = [random.randint(0, 1_000_000) for _ in range(n)]

    tiempos_espera = [None] * n      # lista de arrays (uno por réplica)
    camiones_atendidos = np.empty(n)

    print(f"\nCorriendo {n} réplicas de simulación...")
    for j in range(n):
        if (j + 1) % 20 == 0:
            print(f"  Réplica {j+1}/{n}...")
        tiempos_espera[j], camiones_atendidos[j] = correr_replica_estacionario(
            sigma, gamma, kappa, psi, rho, eta,
            tau_call, tau_1, tau_2, delta_1, delta_2, delta_3,
            contenedores_iniciales, landa, min_cont_camion, 
            max_cont_camion, t_min_1er_tren, t_max_1er_tren, 
            t_min_2do_tren, t_max_2do_tren, min_cont_tren, 
            max_cont_tren, shape_desc, scale_desc, shape_carga, 
            scale_carga, shape_buque, scale_buque, factor_cap_min, 
            factor_cap_max, duracion,
            j, semillas[j]
            )

    # cantidad de camiones por réplica para aplicar el método (entero para slicing)
    m = int(np.min(camiones_atendidos))

    # actualizamos los tiempos de espera de cada réplica para que sean
    # iguales en cantidad de camiones atendidos
    print(f"\nAjustando {n} réplicas de simulación a {m} camiones por réplica...")
    for i, lista_interna in enumerate(tiempos_espera):
        tiempos_espera[i] = lista_interna[:m]

    # convertir a matriz 2D numpy (n réplicas × m camiones)
    tiempos_espera = np.array(tiempos_espera)

    print(f"  ¡Listo!\n")
    return tiempos_espera, m

# ============================================================
#  FUNCIÓN: transformar tiempos a binario si cumple que haya 
#           esperado más de M minutos
# ============================================================
def transformar_matriz_binaria(tiempos_espera: np.array, M: float):
    matriz_actualizada = (tiempos_espera > M).astype(int)
    return matriz_actualizada
        
# ============================================================
#  FUNCIÓN: promediar entre réplicas
# ============================================================
def promediar_entre_replicas(tiempos_espera: np.array):
    medias = np.average(tiempos_espera, axis=0)
    return medias

# ============================================================
#  FUNCIÓN: tomar medias rodantes
# ============================================================
def medias_rodantes(tiempos_espera_media: np.array, w: int, m: int):
    medias_rodantes = np.empty(m-w)
    for i in range(1, w+1):
        medias_rodantes[i-1] = np.sum(tiempos_espera_media[0:2*i-1])/(2*i-1)
    for i in range(w+1, m-w+1):
        medias_rodantes[i-1] = np.sum(tiempos_espera_media[i-w-1:i+w])/(2*w+1)
    return medias_rodantes

# ============================================================
#  FUNCIÓN: graficar medias rodantes
# ============================================================
def plotear_media_rodantes(datos, w, nombre_archivo: str):
    fig, ax = plt.subplots()
    ax.plot(datos, linestyle='-', color='b')
    ax.set_title(f"Medias Rodantes — w={w}")
    ax.set_xlabel("Camión j")
    ax.set_ylabel("P(espera > 20 min)")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(nombre_archivo)
    plt.close(fig)
    print(f"  Gráfico guardado: {nombre_archivo}")


if __name__ == "__main__":

    # parametros del puerto
    SIGMA = 10
    GAMMA = 12
    KAPPA = 100
    PSI = 30000
    RHO = 0.4
    ETA = 2

    # parámetros derivados del puerto
    TAU_CALL = np.ceil(0.7*PSI)
    TAU_1 = np.ceil(0.8*PSI)
    TAU_2 = np.ceil(0.95*PSI)
    DELTA_1 = np.ceil(0.8*GAMMA)
    DELTA_2 = np.ceil(0.9*GAMMA)
    DELTA_3 = GAMMA

    # parámetros del camión
    LAMBDA = 100
    MIN_CONTENEDOR_CAMION = 1
    MAX_CONTENEDOR_CAMION = 2

    # parámetros de los trenes
    TIEMPO_MIN_1ER_TREN = 8
    TIEMPO_MAX_1ER_TREN = 10
    TIEMPO_MIN_2DO_TREN = 17
    TIEMPO_MAX_2DO_TREN = 19
    MIN_CONTENEDOR_TREN = 30
    MAX_CONTENEDOR_TREN = 40

    # parámetros de las gruas
    SHAPE_DESCARGA = 3.5
    SCALE_DESCARGA = 1
    SHAPE_CARGA = 0.5
    SCALE_CARGA = 2

    # parámetros del buque
    SHAPE_LLEGADA_BUQUE = 8
    SCALE_LLEGADA_BUQUE = 2
    FACTOR_CAPACIDAD_MIN = 8
    FACTOR_CAPACIDAD_MAX = 30

    # parámetros de la simulación
    # Producto cartesiano: se prueban TODAS las combinaciones de duración × réplicas × w
    DURACIONES  = [20*24, 30*24]   # horas: 20 y 30 días
    REPLICAS    = [50, 100, 250, 300]
    W_VALORES   = [100, 1000, 5000, 10000]
    CONTENEDORES_INICIALES = 18000
    SEMILLA_MAESTRA = 42
    TIEMPO_LIMITE = 20              # 20 minutos como límite 
    CARPETA_FIGURAS = "figuras"
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)

    # flag para ejecutar el inciso a y el inciso b
    inciso_a = False
    inciso_b = True

    if inciso_a:
        total = len(DURACIONES) * len(REPLICAS)
        combo = 0
        for duracion in DURACIONES:
            for replicas in REPLICAS:
                combo += 1
                print(f"\n{'='*60}")
                print(f"Combinación {combo}/{total} — {int(duracion/24)}h, {replicas} réplicas")
                print(f"{'='*60}")

                # correr réplicas una sola vez por combinación (duracion, replicas)
                tiempos_espera_replicas, m = correr_replicas_estacionario(
                    SIGMA, GAMMA, KAPPA, PSI, RHO, ETA,
                    TAU_CALL, TAU_1, TAU_2, DELTA_1, DELTA_2, DELTA_3,
                    CONTENEDORES_INICIALES, LAMBDA, MIN_CONTENEDOR_CAMION,
                    MAX_CONTENEDOR_CAMION, TIEMPO_MIN_1ER_TREN, TIEMPO_MAX_1ER_TREN,
                    TIEMPO_MIN_2DO_TREN, TIEMPO_MAX_2DO_TREN, MIN_CONTENEDOR_TREN,
                    MAX_CONTENEDOR_TREN, SHAPE_DESCARGA, SCALE_DESCARGA, SHAPE_CARGA,
                    SCALE_CARGA, SHAPE_LLEGADA_BUQUE, SCALE_LLEGADA_BUQUE,
                    FACTOR_CAPACIDAD_MIN, FACTOR_CAPACIDAD_MAX,
                    duracion, replicas, SEMILLA_MAESTRA
                )

                # binarizar: 1 si el camión esperó más de TIEMPO_LIMITE minutos
                matriz_binaria = transformar_matriz_binaria(tiempos_espera_replicas, TIEMPO_LIMITE)

                # promedio entre réplicas → proporción por posición de camión
                media_camiones_20_min = promediar_entre_replicas(matriz_binaria)

                # generar un gráfico por cada valor de w
                for w in W_VALORES:
                    if w >= m:
                        print(f"  Saltando w={w}: m={m} es muy pequeño para esta ventana.")
                        continue

                    medias_rodantes_20_min = medias_rodantes(media_camiones_20_min, w, m)

                    nombre_archivo = os.path.join(CARPETA_FIGURAS, f"HRS{int(duracion)}_w{w}_replicas{replicas}.png")
                    plotear_media_rodantes(medias_rodantes_20_min, w, nombre_archivo)

    if inciso_b:
        # parámetros de simulación
        DURACION = 20 * 24      # 30 días de simulación - se alcanzan como 60k camiones
        n_prima = 100
        l = 15000
        m_prima = 40000
        ALPHA = 0.05

        print(f"\n{'='*60}")
        print(f"Combinación - {l} camiones en transiente, {int(DURACION/24)} días, {n_prima} réplicas")
        print(f"{'='*60}")

        # paso 1: simular y obtener matriz binaria reccortada con datos a utilizar

        # correr réplicas una sola vez
        tiempos_espera_replicas, m = correr_replicas_estacionario(
            SIGMA, GAMMA, KAPPA, PSI, RHO, ETA,
            TAU_CALL, TAU_1, TAU_2, DELTA_1, DELTA_2, DELTA_3,
            CONTENEDORES_INICIALES, LAMBDA, MIN_CONTENEDOR_CAMION,
            MAX_CONTENEDOR_CAMION, TIEMPO_MIN_1ER_TREN, TIEMPO_MAX_1ER_TREN,
            TIEMPO_MIN_2DO_TREN, TIEMPO_MAX_2DO_TREN, MIN_CONTENEDOR_TREN,
            MAX_CONTENEDOR_TREN, SHAPE_DESCARGA, SCALE_DESCARGA, SHAPE_CARGA,
            SCALE_CARGA, SHAPE_LLEGADA_BUQUE, SCALE_LLEGADA_BUQUE,
            FACTOR_CAPACIDAD_MIN, FACTOR_CAPACIDAD_MAX,
            DURACION, n_prima, SEMILLA_MAESTRA
        )

        # eliminar transiente [0:l) y truncar en m_prima → shape (n_prima, m_prima-l)
        tiempos_espera_replicas = tiempos_espera_replicas[:, l:m_prima]
        print(f"\nMatriz recortada: {tiempos_espera_replicas.shape} (réplicas × camiones en régimen)")

        # binarizar: 1 si el camión esperó más de TIEMPO_LIMITE minutos
        matriz_binaria = transformar_matriz_binaria(tiempos_espera_replicas, TIEMPO_LIMITE)

        # paso 2: tomar la media de espera de cada réplica
        X_j = np.average(matriz_binaria, axis=1)

        # paso 3: estimar mediante la media
        X_barra = np.mean(X_j)

        # paso 4: calcular intervalos de confianza

        # desviación estándar muestral insesgada (ddof=1)
        S_x = np.std(X_j, ddof=1)

        # estadístico t con n-1 grados de libertad
        df = n_prima - 1
        t_crit = st.t.ppf(1 - ALPHA / 2, df=df)
        margen = t_crit * S_x / np.sqrt(n_prima)

        # intervalos de confianza
        ic_inf = X_barra - margen
        ic_sup = X_barra + margen

        print(f"\n{'='*60}")
        print(f"RESULTADOS — Replication-Deletion (l={l}, n={n_prima})")
        print(f"{'='*60}")
        print(f"  Estimador P(espera > 20 min): {X_barra:.4f}  ({X_barra*100:.2f}%)")
        print(f"  IC {int((1-ALPHA)*100)}%:  [{ic_inf:.4f}, {ic_sup:.4f}]")
        print(f"  Semiancho del IC:            {margen:.4f}")
        print(f"{'='*60}")