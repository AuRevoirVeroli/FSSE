import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# TASA DE LLEGADA TEÓRICA (NO HOMOGÉNEA)
# ---------------------------------------------------------
def lambda_t(t_arr):
    """
    Función de tasa por partes lambda(t).
    Representa la intensidad teórica del Proceso de Poisson No Homogéneo (PPNH).
    """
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

# ---------------------------------------------------------
# ALGORITMO DE THINNING VECTORIZADO
# ---------------------------------------------------------
def simular_dia(intervalos, rng):
    """
    Simula 1 día de operación utilizando el método de Thinning.
    En lugar de generar tiempos exponenciales secuenciales, utiliza la 
    Propiedad 2 de los Procesos de Poisson: Tiempos de eventos desordenados.
    """
    llegadas_dia = []
    
    # Aplicar thinning por intervalos contiguos
    for inicio, fin, lamb_max in intervalos:
        largo_intervalo = fin - inicio
        
        # Simular total de eventos propuestos en este tramo (Poisson Homogéneo)
        m = rng.poisson(lamb_max * largo_intervalo)
        
        if m > 0:
            # Tiempos desordenados (Distribución Uniforme)
            tiempos_propuestos = rng.uniform(low=inicio, high=fin, size=m)
            
            # Calcular probabilidad de aceptación p(t) = lambda(t) / lambda_max
            p_t = lambda_t(tiempos_propuestos) / lamb_max
            
            # Simular variables uniformes para el test de aceptación
            un = rng.uniform(low=0, high=1, size=m)
            
            # Filtrar (Aceptar) los eventos que cumplen la condición
            aceptados = tiempos_propuestos[un < p_t]
            
            # Añadir a la lista del día
            llegadas_dia.extend(aceptados)
            
    return np.array(llegadas_dia)

def print_valores(x_n, n):
    print("Los primeros", n, "valores son:")
    print(x_n[:n])

# ---------------------------------------------------------
# VISUALIZACIÓN Y COMPROBACIÓN EMPÍRICA
# ---------------------------------------------------------
def histograma(todas_las_llegadas, N_SIMULACIONES):
    # --- Generación del Histograma ---
    plt.figure(figsize=(10, 5))
    
    # Para tener la "cantidad media por unidad de tiempo", los pesos de cada dato deben ser 1 / N_SIMULACIONES
    # Además, dividimos el área en bins regulares (ej: cada 15 o 30 minutos)
    bins = np.linspace(7, 20, 50) 
    pesos = np.ones_like(todas_las_llegadas) / N_SIMULACIONES
    
    # Ancho del bin para normalizar la altura al graficar la tasa (densidad)
    ancho_bin = bins[1] - bins[0]
    
    # El histograma mostrará clientes/bin. Para llevarlo a clientes/hora, dividimos los pesos por el ancho del bin
    pesos_por_hora = pesos / ancho_bin

    # Histogramas con azul acero
    plt.hist(todas_las_llegadas, bins=bins, weights=pesos_por_hora, 
            alpha=0.6, color='#4D4D4D', edgecolor="#1B1D1F", 
            label='Llegadas Simuladas (Promedio)')

    # Línea teórica con rojo coral
    t_plot = np.linspace(7, 20, 200)
    plt.plot(t_plot, lambda_t(t_plot), color='#FFCC00', 
            linewidth=3, label=r'Tasa Teórica $\lambda(t)$')
    
    # Superponer la función teórica lambda(t)
    plt.title('Simulación vs Tasa Teórica de Llegadas', fontweight='bold')
    plt.xlabel('Hora del Día (h)')
    plt.ylabel('Tasa de Llegada Promedio (clientes/hora)')
    plt.xticks(np.arange(7, 21, 1))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------
if __name__ == "__main__":

    # Intervalos optimizados (calculados analíticamente en el inciso 2a)
    intervalos = [
        (7.0, 7.085714285714285, 1.4285714285714286),
        (7.085714285714285, 7.208163265306123, 2.0408163265306154),
        (7.208163265306123, 7.383090379008746, 2.915451895043739),
        (7.383090379008746, 7.632986255726781, 4.164931278633901),
        (7.632986255726781, 7.989980365323972, 5.949901826619859),
        (7.989980365323972, 8.499971950462818, 8.499859752314082),
        (8.499971950462818, 9.228531357804025, 12.142656789020135),
        (9.228531357804025, 10.0, 16.0),
        (10.0, 12.04273052696174, 15.0),
        (12.04273052696174, 12.557213580233988, 14.57725947521867),
        (12.557213580233988, 13.074179900227449, 10.20408163265306),
        (13.074179900227449, 14.925820099772551, 7.142857142857143),
        (14.925820099772551, 15.442786419766012, 10.20408163265306),
        (15.442786419766012, 15.95726947303826, 14.57725947521867),
        (15.95726947303826, 17.28, 16.0),
        (17.28, 18.176, 11.199999999999989),
        (18.176, 18.8032, 7.840000000000003),
        (18.8032, 19.24224, 5.4879999999999995),
        (19.24224, 19.549568, 3.8415999999999997),
        (19.549568, 19.764697599999998, 2.6891200000000026),
        (19.764697599999998, 19.91528832, 1.8823840000000018),
        (19.91528832, 20.0, 1.317668800000007)
    ]

    # Cambiar a 10000 para observar un ajuste casi perfecto a la curva teórica
    N_SIMULACIONES = 10000
    todas_las_llegadas = []

    # Inicializar generador con semilla fija para reproducibilidad
    rng = np.random.default_rng(seed=7)
    
    print(f"Iniciando simulación de {N_SIMULACIONES} días...")
    
    for i in range(N_SIMULACIONES):
        llegadas_hoy = simular_dia(intervalos, rng)
        todas_las_llegadas.extend(llegadas_hoy)
        
    todas_las_llegadas = np.array(todas_las_llegadas)
    print(f"Simulación terminada. Total llegadas históricas: {len(todas_las_llegadas)}")
    print_valores(todas_las_llegadas, len(todas_las_llegadas))

    # Generación del Histograma
    histograma(todas_las_llegadas, N_SIMULACIONES)