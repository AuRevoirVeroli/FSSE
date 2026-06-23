import simpy as s
import numpy as np
import random
from puerto import Puerto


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
    DURACION = 5 * 24       # 5 días de simulación (120 horas)
    REPLICAS = 2
    DEBUG = False            # True para ver eventos en consola
    ESCRIBIR_LOG = False     # True para guardar archivo de log
    SEMILLAS_ALEATORIAS = True
    CONTENDORES_INICIALES = 18000

    # semillas - poner una cantidad de semillas igual a la cantidad
    # de replicas que se solicita. Si no quieres especificar semillas
    # deja la lista vacía, y se utiliza el número de replica como semilla
    semillas = []

    # si queremos semillas aleatorias para cada replica
    if SEMILLAS_ALEATORIAS:
        semilla_maestra = 42
        random.seed(semilla_maestra)
        # Generamos N=REPLICAS semillas en un rango amplio (ej. 0 a 10^6)
        semillas = [random.randint(0, 1000000) for _ in range(REPLICAS)]

    # métrica global    
    todas_esperas   = []
    todas_rechazos  = []
    todas_estadias  = []    # lista de listas


    # simulación
    for replica in range(REPLICAS):
        # creo mi simulador
        env = s.Environment()
        puerto = Puerto(env, DEBUG, replica, ESCRIBIR_LOG, SIGMA, GAMMA, 
                        KAPPA, PSI, RHO, ETA, TAU_CALL, TAU_1, TAU_2, DELTA_1,
                        DELTA_2, DELTA_3, CONTENDORES_INICIALES)
        
        # setear parametros de distribuciones
        puerto.setear_parametros_distribuciones(
            LAMBDA, MIN_CONTENEDOR_CAMION, MAX_CONTENEDOR_CAMION, TIEMPO_MIN_1ER_TREN,
            TIEMPO_MAX_1ER_TREN, TIEMPO_MIN_2DO_TREN, TIEMPO_MAX_2DO_TREN, 
            MIN_CONTENEDOR_TREN, MAX_CONTENEDOR_TREN, SHAPE_DESCARGA, SCALE_DESCARGA,
            SHAPE_CARGA, SCALE_CARGA, SHAPE_LLEGADA_BUQUE, SCALE_LLEGADA_BUQUE, 
            FACTOR_CAPACIDAD_MIN, FACTOR_CAPACIDAD_MAX
        )

        # nombre del log: None si no se quiere escribir
        nombre_log = f"log_replica_{replica}.txt" if ESCRIBIR_LOG else None

        # el número de replica es la semilla predeterminada
        semilla = replica 

        # si hay semillas en la lista y son igual a la cantidad de replicas, se aplica
        # la semilla especificada en semillas
        if bool(semillas) and REPLICAS == len(semillas):
            semilla = semillas[replica]

        # iniciar la simulación
        espera, rechazo, estadias = puerto.iniciar_simulacion(
            DURACION, replica, seed=semilla, nombre_log=nombre_log
        )

        # recopilar métricas
        todas_esperas.append(espera)
        todas_rechazos.append(rechazo)
        todas_estadias.append(np.sum(estadias))

    # resumen global entre réplicas
    print(f"\n{'='*50}")
    print(f"RESUMEN GLOBAL ({REPLICAS} réplicas)")
    print(f"{'='*50}")
    print(f"Espera media camiones:   {np.mean(todas_esperas):.4f} ± "
          f"{np.std(todas_esperas):.4f} min")
    print(f"Tasa de rechazo media:   {np.mean(todas_rechazos):.4f} "
          f"({np.mean(todas_rechazos)*100:.2f}%)")
    if todas_estadias:
        print(f"Estadía media buques:    {np.mean(todas_estadias):.4f} hrs")
        print(f"Estadía total buques:    {np.sum(todas_estadias):.4f} hrs")
    print(f"{'='*50}")