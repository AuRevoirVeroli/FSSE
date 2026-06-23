import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# TASAS λ_h ESTIMADAS EN LA PARTE 2 (inciso e)
# =========================================================

def lambda_clientes(tipo_cliente, t, hora_apertura, hora_cierre, lambdas):
    """
    Tasa de llegada λ_h(t) constante por tramos horarios.
    t en horas, intervalo [9, 21).

    Recibe el tipo de cliente, el tiempo en que llego, la hora de apertura,
    la hora de cierre, y un diccionario de tipos que como llave tiene al tipo
    de cliente y como valor un diccionario con las horas de llegada como 
    llaves y el lambda correspondiente a la hora como valor.
    """
    if not (hora_apertura <= t < hora_cierre):
        raise ValueError(f"t debe estar en [{hora_apertura}, {hora_cierre}).")
    return lambdas[tipo_cliente][int(t)]


def simular_poisson_homogeneo(landa, t_ini, t_fin, rng):
    """
    Simula un proceso Poisson homogéneo en [t_ini, t_fin) con tasa `landa`.
    Usa la Propiedad 2: genera M ~ Poisson(landa·Δt) y luego M uniformes
    en el intervalo, ordenadas.
    """
    m = rng.poisson(landa * (t_fin - t_ini))
    tiempos = rng.uniform(low=t_ini, high=t_fin, size=m)
    return np.sort(tiempos)


def simular_jornada(tipo_cliente, rng, hora_apertura, hora_cierre, lambdas):
    """
    Simula una jornada completa [9, 21) concatenando 12 procesos Poisson
    homogéneos independientes, uno por hora. Esto reproduce el proceso
    Poisson NO homogéneo global, ya que en la Parte 2 (inciso e) se
    verificó que el proceso es homogéneo dentro de cada hora.

    Recibe el tipo de cliente, el tiempo en que llego, la hora de apertura,
    la hora de cierre, y un diccionario de tipos que como llave tiene al tipo
    de cliente y como valor un diccionario con las horas de llegada como 
    llaves y el lambda correspondiente a la hora como valor.
    """
    tiempos = []
    for h in range(hora_apertura, hora_cierre):
        lam = lambda_clientes(tipo_cliente, h + 0.5, hora_apertura, hora_cierre, lambdas)
        t_hora = simular_poisson_homogeneo(lam, h, h + 1, rng)
        tiempos.extend(t_hora)
    return np.array(tiempos)


def validar_simulacion(tipo_cliente, hora_apertura, hora_cierre, 
                       lambdas,
                       n_replicas=200, seed=2133, 
                       guardar_fig=None):
    """
    Inciso b): simula `n_replicas` jornadas y compara la tasa empírica
    por hora con la tasa teórica λ_h.

    Retorna un dict con:
      - lambdas_teoricas: dict {h: λ_h}
      - lambdas_simuladas: dict {h: promedio de llegadas por hora}
      - errores_absolutos y errores_relativos por hora
    """
    rng = np.random.default_rng(seed)
    horas = list(range(hora_apertura, hora_cierre))
    conteos_por_hora = {h: [] for h in horas}

    for _ in range(n_replicas):
        tiempos = simular_jornada(tipo_cliente, rng, hora_apertura, hora_cierre, lambdas)
        for h in horas:
            n_h = np.sum((tiempos >= h) & (tiempos < h + 1))
            conteos_por_hora[h].append(n_h)

    # --- Tabla comparativa ---
    print(f"\n{'='*70}")
    print(f"Validación para tipo: {tipo_cliente}  (n_réplicas = {n_replicas})")
    print(f"{'='*70}")
    print(f"{'Hora':>6} {'λ teórica':>12} {'λ sim':>12} {'Δ abs':>10} "
          f"{'Δ rel %':>10}")
    print("-"*70)

    lambdas_sim, errores = {}, {}
    for h in horas:
        lam_teor = lambda_clientes(tipo_cliente, h + 0.5, hora_apertura,
                                   hora_cierre, lambdas)
        lam_sim = np.mean(conteos_por_hora[h])
        delta_abs = lam_sim - lam_teor
        delta_rel = 100 * delta_abs / lam_teor
        lambdas_sim[h] = lam_sim
        errores[h] = (delta_abs, delta_rel)
        print(f"{h:02d}-{h+1:02d} {lam_teor:>12.4f} {lam_sim:>12.4f} "
              f"{delta_abs:>+10.4f} {delta_rel:>+9.2f}%")

    sum_teor = sum(lambda_clientes(tipo_cliente, h+0.5, hora_apertura,
                                   hora_cierre, lambdas) for h in horas)
    sum_sim = sum(lambdas_sim.values())
    print("-"*70)
    print(f"{'Σ':>6} {sum_teor:>12.4f} {sum_sim:>12.4f}")

    # --- Gráfico ---
    fig, ax = plt.subplots(figsize=(10, 5))
    lambdas_teor = [lambda_clientes(tipo_cliente, h + 0.5, hora_apertura,
                                   hora_cierre, lambdas) for h in horas]
    lambdas_sim_list = [lambdas_sim[h] for h in horas]
    centros = [h + 0.5 for h in horas]

    ax.bar(centros, lambdas_sim_list, width=0.9,
           alpha=0.6, edgecolor='black',
           label=f'Media simulada ({n_replicas} días)')
    ax.plot(centros, lambdas_teor, 'ro-', linewidth=2, markersize=4,
            label=r'$\hat{\lambda}_h$ teórica (Parte 2.e)')
    ax.set_title(f"Validación del simulador — clientes {tipo_cliente}")
    ax.set_xlabel('Hora del día')
    ax.set_ylabel('Llegadas promedio por hora')
    ax.set_xticks(centros)
    ax.set_xticklabels([f"{h:02d}-{h+1:02d}" for h in horas], rotation=45)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if guardar_fig:
        plt.savefig(guardar_fig, dpi=200, bbox_inches='tight')
        print(f"\nFigura guardada en: {guardar_fig}")
        plt.close()
    else:
        plt.show()

    return {'lambdas_teoricas': dict(zip(horas, lambdas_teor)),
            'lambdas_simuladas': lambdas_sim,
            'errores': errores}


if __name__ == "__main__":
    # Parametros
    LAMBDAS = {
    "normal": {9: 28.257, 10: 42.614, 11: 59.214, 12: 77.571,
               13: 97.200, 14: 81.886, 15: 55.971, 16: 68.743,
               17: 92.314, 18: 134.314, 19: 141.857, 20: 96.886},
    "preferencial": {9: 11.271, 10: 17.571, 11: 17.514, 12: 11.986,
                     13: 11.800, 14: 7.686, 15: 9.414, 16: 11.800,
                     17: 13.557, 18: 11.400, 19: 9.714, 20: 4.643},
    }
    HORA_APERTURA = 9
    HORA_CIERRE = 21   # ingreso permitido hasta 20:59, intervalo [9, 21)
    
    # Validar simulación
    res_n = validar_simulacion("normal", HORA_APERTURA, HORA_CIERRE, LAMBDAS, 
                               n_replicas=200, seed=2133,
                                guardar_fig="./figuras/sim_validacion_normal.png")
    res_p = validar_simulacion("preferencial", HORA_APERTURA, HORA_CIERRE, LAMBDAS, 
                               n_replicas=200, seed=2133,
                                guardar_fig="./figuras/sim_validacion_preferencial.png")