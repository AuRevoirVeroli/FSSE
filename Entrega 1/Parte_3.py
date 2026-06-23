import numpy as np
import matplotlib.pyplot as plt

''' Código desarrollado por Diego Bustos Lagos. Basado en los códigos publicados por la docente
del curso, así como en los códigos desarrollados en la Tarea 1'''


''' DEFINICIÓN DE TASAS LAMBDA PARA LOS PROCESOS POISSON SEGÚN TIPO DE CLIENTE'''
# OJO, Aquí se define t en horas, no en minutos. De lo contrario, hay que cambiar los límites de los tramos de la función.

def lambda_clientes (tipo_cliente, t):
    if tipo_cliente == "normal":
        # retorna Lambda
        if 9 <= t < 10:
            return 28.257
        elif 10 <= t < 11:
            return 42.614
        elif 11 <= t < 12:
            return 59.214
        elif 12 <= t < 13:
            return 77.571
        elif 13 <= t < 14:
            return 97.200
        elif 14 <= t < 15:
            return 81.886
        elif 15 <= t < 16:
            return 55.971
        elif 16 <= t < 17:
            return 68.743
        elif 17 <= t < 18:
            return 92.314
        elif 18 <= t < 19:
            return 134.314
        elif 19 <= t < 20:
            return 141.857
        elif 20 <= t < 21: 
            return 96.886
        else:
            raise ValueError("t debe estar en el rango [9, 21).")

    elif tipo_cliente == "preferencial":
        if 9 <= t < 10:
            return 11.271
        elif 10 <= t < 11:
            return 17.571
        elif 11 <= t < 12:
            return 17.514
        elif 12 <= t < 13:
            return 11.986
        elif 13 <= t < 14:
            return 11.800
        elif 14 <= t < 15:
            return 7.686
        elif 15 <= t < 16:
            return 9.414
        elif 16 <= t < 17:
            return 11.800
        elif 17 <= t < 18:
            return 13.557
        elif 18 <= t < 19:
            return 11.400
        elif 19 <= t < 20:
            return 9.714
        elif 20 <= t < 21: 
            return 4.643
        raise ValueError("t debe estar en el rango [9, 21).")  
    
#UTILIZACIÓN DE PROPIEDAD 2 PARA SIMULAR PROCESOS POISSON. CAP 2 DEL CURSO.
def simular_poisson(lambda_, time_i, time_f, rng): #con alpha = lambda (tasa en un proceso Poisson)
    # print(f"\n--- Simulando un proceso Poisson entre [{time_i}, {time_f}) con lambda = {alpha} ---\n")

    #número de eventos
    m = rng.poisson(lambda_*(time_f - time_i))
    # print("Cantidad de eventos procesos poison a tasa constante: ", m)

    #Tiempos de eventos desordados
    u_m = rng.uniform(low= time_i, high= time_f, size = m) #Arreglo de m eventos entre time_i y time_f

    #Ordenar los tiempos de los eventos
    u_m = np.sort(u_m)

    return u_m

def simular_jornada(intervalos, tipo_cliente, rng):
    tiempos = []
    for time_i, time_f in intervalos:
        lambda_ = lambda_clientes(tipo_cliente, (time_i + time_f)/2) #toma el punto medio del intervalo para determinar la tasa lambda (como es constante en el intervalo no hay problema)
        s_n = simular_poisson(lambda_, time_i, time_f, rng)
        tiempos.extend(s_n)
    return np.array(tiempos)

def histograma_media_por_tiempo(intervalos, tipo_cliente, n_replicas, bins=12, seed=2133):
    rng = np.random.default_rng(seed)
    acumulado_tasas = np.zeros(bins)
    bordes = np.linspace(9, 21, bins + 1)
    ancho_bin = bordes[1] - bordes[0]

    for _ in range(n_replicas):
        tiempos = simular_jornada(intervalos, tipo_cliente, rng) # Genera los tiempos de llegada simulados de una jornada.
        conteos, _ = np.histogram(tiempos, bins=bordes) # Cuenta cuántos eventos cayeron en cada bin temporal.
        tasa_por_bin = conteos / ancho_bin # Convierte conteos a tasa (clientes por unidad de tiempo).
        acumulado_tasas += tasa_por_bin # Suma esas tasas al acumulado para luego sacar el promedio.

    tasa_media = acumulado_tasas / n_replicas # Usado para graficar
    centros = 0.5 * (bordes[:-1] + bordes[1:])

    plt.figure(figsize=(10, 5))
    plt.bar(
        centros,
        tasa_media,
        width=ancho_bin,
        alpha=0.6,
        edgecolor='black',
        label='Media simulada (clientes/unidad de tiempo)'
    )

    x = np.linspace(9, 21, 400, endpoint=False)
    y = np.vectorize(lambda t: lambda_clientes(tipo_cliente, t))(x)  
    plt.plot(x, y, 'r-', linewidth=2, label='Intensidad de lambda(t)')

    plt.title(f'Tasa media por unidad de tiempo en {n_replicas} réplicas')
    plt.xlabel('Tiempo')
    plt.ylabel('Clientes por unidad de tiempo')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

def tabla_comparativa_tasas(tipo_cliente, n_replicas=200, seed=2133):
    """
    Inciso b) Parte 3: simula n_replicas jornadas y construye una tabla
    comparativa entre la tasa teórica λ_h (de la Parte 2.e) y la tasa
    empírica obtenida del promedio de llegadas por hora en la simulación.

    Parameters
    ----------
    tipo_cliente : str
        "normal" o "preferencial".
    n_replicas : int
        Número de jornadas simuladas (enunciado pide 200).
    seed : int
        Semilla para reproducibilidad.

    Returns
    -------
    dict con las tasas teóricas, simuladas y errores por hora.
    """
    rng = np.random.default_rng(seed)
    horas = list(range(9, 21))
    conteos_por_hora = {h: [] for h in horas}

    # --- Simulación de n_replicas jornadas completas ---
    intervalos = [[h, h + 1] for h in horas]
    for _ in range(n_replicas):
        tiempos = simular_jornada(intervalos, tipo_cliente, rng)
        for h in horas:
            n_h = np.sum((tiempos >= h) & (tiempos < h + 1))
            conteos_por_hora[h].append(n_h)

    # --- Comparación por hora ---
    print(f"\n{'='*70}")
    print(f"Comparación λ teórica vs simulada — {tipo_cliente}  "
          f"(n_réplicas = {n_replicas})")
    print(f"{'='*70}")
    print(f"{'Hora':>7} {'λ teórica':>12} {'λ sim':>12} "
          f"{'Δ abs':>10} {'Δ rel %':>10}")
    print("-"*70)

    resultados = []
    for h in horas:
        lam_teor = lambda_clientes(tipo_cliente, h + 0.5)
        lam_sim = np.mean(conteos_por_hora[h])
        delta_abs = lam_sim - lam_teor
        delta_rel = 100 * delta_abs / lam_teor
        resultados.append({
            'hora': h, 'lam_teor': lam_teor, 'lam_sim': lam_sim,
            'delta_abs': delta_abs, 'delta_rel': delta_rel,
        })
        print(f"{h:02d}-{h+1:02d} {lam_teor:>12.4f} {lam_sim:>12.4f} "
              f"{delta_abs:>+10.4f} {delta_rel:>+9.2f}%")

    # --- Totales ---
    sum_teor = sum(r['lam_teor'] for r in resultados)
    sum_sim = sum(r['lam_sim'] for r in resultados)
    print("-"*70)
    print(f"{'Σ':>7} {sum_teor:>12.4f} {sum_sim:>12.4f} "
          f"{sum_sim - sum_teor:>+10.4f} "
          f"{100*(sum_sim - sum_teor)/sum_teor:>+9.2f}%")

    return resultados

if __name__ == "__main__":
    # armar intervalos
    intervalos = [[h, h + 1] for h in range(9, 21)]
    print(intervalos)

    # --- tabla comparativa ---
    tabla_comparativa_tasas("normal", n_replicas=200, seed=2133)
    tabla_comparativa_tasas("preferencial", n_replicas=200, seed=2133)

    # --- Validación visual (histograma + λ(t)) ---
    histograma_media_por_tiempo(intervalos, "normal",
                                 n_replicas=200, bins=12, seed=2133)
    histograma_media_por_tiempo(intervalos, "preferencial",
                                 n_replicas=200, bins=12, seed=2133)
