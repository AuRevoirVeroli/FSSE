import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ---------------------------------------------------------
# DEFINICIÓN DE LA TASA DE LLEGADA TEÓRICA
# ---------------------------------------------------------
def lambda_t_arr(t_arr):
    """
    Evalúa la tasa teórica λ(t) de forma vectorizada para la graficación.
    Esta es la función base del Proceso de Poisson No Homogéneo.
    """
    # Usamos piecewise para evaluar arreglos de numpy de forma eficiente
    conds = [
        (t_arr >= 7) & (t_arr < 10),
        (t_arr >= 10) & (t_arr < 12),
        (t_arr >= 12) & (t_arr < 16),
        (t_arr >= 16) & (t_arr <= 20)
    ]
    funcs = [
        lambda t: 5*t - 34,
        lambda t: 15,
        lambda t: 5 + 2.5 * (t - 14)**2,
        lambda t: -3.75*t + 76
    ]
    return np.piecewise(t_arr, conds, funcs)

def lambda_t(t):
    """
    Evalúa la tasa teórica λ(t) de forma escalar para cálculos algebraicos.
    """
    if t >= 7 and t < 10:
        lamb = 5*t - 34
    elif t >= 10 and t < 12:
        lamb = 15
    elif t >= 12 and t < 16:
        lamb = 5 + 5/2 * (t - 14) ** 2
    elif t >= 16 and t <= 20:
        lamb = -15/4 * t + 76
    return lamb

# ---------------------------------------------------------
# CÁLCULO ALGEBRAICO DE INTERVALOS PARA THINNING
# ---------------------------------------------------------
def calcular_intervalos(proba, intervalos, lambdas, partes):
    """
    Calcula los intervalos óptimos para el algoritmo de Thinning asegurando que
    la probabilidad de aceptación p(t) = λ(t)/λ* >= 0.7 (max 30% rechazo).
    Utiliza cálculo simbólico (SymPy) para encontrar los límites exactos.
    """
    t = sp.symbols('t')

    for parte in partes:
        inicio = partes[parte]["range"][0]
        fin = partes[parte]["range"][1]
        tiempo = inicio
        expr_actual = partes[parte]["expr"]

        # TRAMO CRECIENTE: El λ_max está al final del intervalo.
        # Condición límite: λ(t_fin) = λ(t_inicio) / proba
        if parte == "lineal_plus":
            while tiempo < fin:
                a = [tiempo] # Inicio del sub-intervalo
                lambda_siguiente = lambda_t(tiempo) / proba

                # Resolvemos algebraicamente en qué tiempo t se alcanza este λ_max
                ecuacion = sp.Eq(expr_actual, lambda_siguiente)
                tiempo = sp.solve(ecuacion, t)[0]

                if tiempo > fin:
                    f_num = sp.lambdify(t, expr_actual, 'numpy')
                    lambda_siguiente = f_num(fin)
                    tiempo = fin

                a.append(tiempo) # Fin del sub-intervalo
                intervalos.append(a)

                lambdas.append(lambda_siguiente) # Guardamos el λ* (λ_max) del tramo
        
        # TRAMO CONSTANTE: λ(t) es constante, probabilidad de aceptación = 1.
        elif parte == "constante":
            intervalos.append([inicio, fin])
            lambdas.append(lambda_t(tiempo))

        # TRAMO CONVEXO (Cuadrático): Buscamos el mínimo y nos expandimos hacia los bordes.
        elif parte == "square_minus":
            f_num = sp.lambdify(t, expr_actual, 'numpy')
            # Encontramos el vértice de la parábola (mínimo)
            minimo = minimize(f_num, 14).x[0]
            
            if minimo > inicio and minimo < fin:
                lambda_siguiente = lambda_t(minimo) / proba
                
                # Buscamos los tiempos hacia la izq y der que cumplan la condición límite
                ecuacion = sp.Eq(expr_actual, lambda_siguiente)
                tiempos = sp.solve(ecuacion, t)
                tiempo_menor = tiempos[0]
                tiempo_mayor = tiempos[1]
                
                # el tiempo menor encontrado es menor al tiempo inicio
                if tiempo_menor < inicio:
                    tiempo_menor = inicio

                # el tiempo mayor encontrado es menor al tiempo fin
                if tiempo_mayor > fin:
                    tiempo_mayor = fin

                # añadimos el intervalo
                intervalos.append([tiempo_menor, tiempo_mayor])

                # guardamos los lambdas máximos de cada intervalo
                lambdas.append(lambda_siguiente)

                # Iteramos hacia la izquierda (comportamiento decreciente) y derecha (comportamiento creciente)
                while tiempo_menor > inicio or tiempo_mayor < fin:
                    if tiempo_menor > inicio:
                        a = [tiempo_menor]
                        lambda_siguiente = lambda_t(tiempo_menor) / proba
                        ecuacion = sp.Eq(expr_actual, lambda_siguiente)
                        tiempos_new = sp.solve(ecuacion, t)
                        tiempo_menor = float(tiempos_new[0])
                        
                        a.insert(0, max(tiempo_menor, inicio))
                        intervalos.append(a)
                        if tiempo_menor < inicio:
                            lambdas.append(lambda_t(inicio))
                        else:
                            lambdas.append(lambda_siguiente)

                    if tiempo_mayor < fin:
                        b = [tiempo_mayor]
                        lambda_siguiente = lambda_t(tiempo_mayor) / proba
                        ecuacion = sp.Eq(expr_actual, lambda_siguiente)
                        tiempos_new = sp.solve(ecuacion, t)
                        tiempo_mayor = float(tiempos_new[1])
                        
                        b.append(min(tiempo_mayor, fin))
                        intervalos.append(b)
                        if tiempo_mayor > fin:
                            lambdas.append(lambda_t(fin))
                        else:
                            lambdas.append(lambda_siguiente)

        # TRAMO DECRECIENTE: El λ_max está al inicio del intervalo.
        # Condición límite: λ(t_fin) = proba * λ(t_inicio)            
        elif parte == "lineal_minus":
            while tiempo < fin:
                # añadimos el tiempo de inicio del intervalo
                a = [tiempo]

                # obtenemos el siguiente lambda
                lambda_siguiente = lambda_t(tiempo) * proba

                # calculamos el tiempo siguiente
                ecuacion = sp.Eq(expr_actual, lambda_siguiente)
                tiempo = sp.solve(ecuacion, t)[0]

                # el tiempo encontrado es mayor al tiempo final
                if tiempo > fin:
                    lambda_siguiente = lambda_t(fin)
                    tiempo = fin

                # añadimos el tiempo de fin del intervalo
                a.append(tiempo)
                intervalos.append(a)

                # guardamos los lambdas máximos de cada intervalo
                lambdas.append(lambda_t(a[0])) # El λ_max es el λ al inicio del intervalo
    
    return {"intervalos": intervalos, "lambdas": lambdas}

# ---------------------------------------------------------
# FUNCIONES AUXILIARES PARA PROCESAMIENTO DE INTERVALOS
# ---------------------------------------------------------
def ordenar_intervalos(intervalos, lambdas):
    """Ordena los intervalos cronológicamente tras la búsqueda bidireccional del tramo cuadrático."""
    pares = zip(intervalos, lambdas)
    pares_ordenados = sorted(pares)
    intervalos_ordenados, lambdas_ordenadas = zip(*pares_ordenados)
    intervalos_ordenados = list(intervalos_ordenados)
    lambdas_ordenadas = list(lambdas_ordenadas)
    return [intervalos_ordenados, lambdas_ordenadas]

def fusionar_intervalos(intervalos):
    """
    Fusiona intervalos adyacentes si comparten la misma tasa máxima λ*.
    Esto reduce el número total de intervalos de procesamiento para el algoritmo,
    optimizando la carga computacional (haciéndolo más eficiente).
    """
    if not intervalos:
        return []
    
    # Inicializamos la lista con el primer intervalo
    intervalos_fusionados = [intervalos[0]]
    
    for actual in intervalos[1:]:
        ultimo = intervalos_fusionados[-1]
        
        # Comparamos el lambda del intervalo actual con el lambda del último guardado
        # ultimo[2] es el lambda del último, actual[2] es el lambda del actual
        if ultimo[2] == actual[2]:
            # Si tienen el mismo lambda, actualizamos el fin del último intervalo
            # Creamos una nueva tupla: (Inicio del último, Fin del actual, Lambda)
            intervalos_fusionados[-1] = (ultimo[0], actual[1], ultimo[2])
        else:
            # Si no coinciden, agregamos el intervalo actual a la lista
            intervalos_fusionados.append(actual)
            
    return intervalos_fusionados

# ---------------------------------------------------------
# VISUALIZACIÓN
# ---------------------------------------------------------
def generar_grafico(intervalos_data):
    """
    Grafica la tasa teórica λ(t) frente a la tasa escalonada λ* propuesta por el algoritmo.
    El área sombreada representa el espacio de probabilidad de aceptación.
    """
    plt.figure(figsize=(12, 6))

    # Dibujar la función continua real
    t_cont = np.linspace(7, 20, 500)
    y_cont = lambda_t_arr(t_cont)
    plt.plot(t_cont, y_cont, label='$\lambda(t)$ real', color='darkblue', linewidth=2.5)

    # Dibujar los escalones (λ* constantes por intervalo)
    for i, (inicio, fin, lamb) in enumerate(intervalos_data):
        # La línea horizontal del escalón
        plt.hlines(y=lamb, xmin=inicio, xmax=fin, color='darkorange', linewidth=2, 
                label='$\lambda^*$ (Thinning)' if i == 0 else "")
        # Las líneas verticales para cerrar los "cajones" visuales
        if i < len(intervalos_data) - 1:
            plt.vlines(x=fin, ymin=intervalos_data[i+1][2], ymax=lamb, color='darkorange', linestyle='--', alpha=0.5)
        else:
            # Última caída
            plt.vlines(x=fin, ymin=0, ymax=lamb, color='darkorange', linestyle='--', alpha=0.5)
        if i == 0:
            # Primera subida
            plt.vlines(x=inicio, ymin=0, ymax=lamb, color='darkorange', linestyle='--', alpha=0.5)

    # Detalles estéticos del gráfico
    plt.title('Método de Thinning: Función de Tasa de Llegada vs. Tasa Máxima por Intervalos', fontsize=14, fontweight='bold')
    plt.xlabel('Tiempo del día (Horas)', fontsize=12)
    plt.ylabel('Tasa de llegada (clientes/hora)', fontsize=12)
    plt.xticks(np.arange(7, 21, 1))
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12, loc='upper right')
    plt.xlim(6.8, 20.2)
    plt.ylim(0, 18)

    # Rellenar el área de aceptación p(t)
    plt.fill_between(t_cont, y_cont, color='cornflowerblue', alpha=0.3, label='Área de Aceptación')

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------
if __name__ == "__main__":
    t = sp.symbols('t')
    proba = 0.7 # Probabilidad mínima de aceptación (1 - 0.3 rechazo)
    inicio = 7
    fin = 10
    intervalos = []
    lambdas = []

    # Expresiones simbólicas para la función por partes
    expr_1 = 5*t - 34
    expr_2 = 15
    expr_3 = 5 + 2.5 * (t - 14)**2
    expr_4 = -3.75 * t + 76

    partes_tipo = {
        "lineal_plus":  {"range": [7, 10],  "expr": expr_1},
        "constante":    {"range": [10, 12], "expr": expr_2},
        "square_minus": {"range": [12, 16], "expr": expr_3},
        "lineal_minus": {"range": [16, 20], "expr": expr_4}
    }

    # Calculamos, ordenamos y fusionamos los intervalos
    resul = calcular_intervalos(proba, intervalos, lambdas, partes_tipo)
    intervalos_completos = resul["intervalos"]
    lambdas_completos = resul["lambdas"]

    kompo = ordenar_intervalos(intervalos_completos, lambdas_completos)
    intervalos_ordenados = kompo[0]
    lambdas_ordenados = kompo[1]

    # Crear la lista de tuplas (Inicio, Fin, Lambda*)
    intervalos_data = []
    for intervalo, lambd in zip(intervalos_ordenados, lambdas_ordenados):
        # Convertimos a float para quitar el formato de SymPy
        inicio_val = float(intervalo[0])
        fin_val = float(intervalo[1])
        lambda_val = float(lambd)
        
        intervalos_data.append((inicio_val, fin_val, lambda_val))

    intervalos_data = fusionar_intervalos(intervalos_data)

    # Imprimir con el formato exacto de código Python
    print(f"\n Los datos de mis {len(intervalos_data)} intervalos (Inicio, Fin, Lambda)")
    print("intervalos_data = [")
    for i, data in enumerate(intervalos_data):
        # Agrega la coma a todas las líneas excepto a la última
        coma = "," if i < len(intervalos_data) - 1 else ""
        print(f"    ({data[0]}, {data[1]}, {data[2]}){coma}")
    print("]")

    # Generamos la visualización
    generar_grafico(intervalos_data)