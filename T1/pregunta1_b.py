import numpy as np
import matplotlib.pyplot as plt


# Función de densidad de Z = |X| con X ~ Normal(0,1)
def h(x):
    return 2/(np.sqrt(2*np.pi))*np.exp(-np.power(x,2)/2)

# Función de densidad propuesta Y ~ Exponencial(1)
def g(x):
    return np.exp(-x)

# ---------------------------------------------------------
# MÉTODO 1: Transformada Inversa
# ---------------------------------------------------------
def simular_exponencial(rng, alpha):
    u_n = rng.random()

    x_n = - np.log(u_n)/alpha
    return x_n

# ---------------------------------------------------------
# MÉTODO 2: Aceptación y Rechazo
# ---------------------------------------------------------
def simular_lognormal(rng, mu, sigma):
    """
    Genera una variable Log-Normal(mu, sigma).
    Primero simula Z ~ Normal(0,1) usando aceptación y rechazo con una Exponencial(1),
    y luego aplica la transformación X = exp(mu + sigma*Z).
    """
    # Constante c calculada analíticamente: c = max(h(x)/g(x))
    c = 2/np.sqrt(2*np.pi)*np.exp(0.5)

    i = 0
    while i < 1:
        u1 = rng.random()
        u2 = rng.random()

        # Simulamos la variable propuesta Y ~ Exp(1) usando Transformada Inversa
        y = simular_exponencial(rng, 1)

        # Condición de aceptación: u1 < h(Y) / (c * g(Y))
        if u1 < h(y)/(g(y)*c):
            # Asignamos el signo aleatoriamente (50% positivo, 50% negativo) 
            # para emular la simetría de la Normal(0,1)
            if u2 < 0.5:
                x_n = np.exp(mu+sigma*y)
            else:
                x_n = np.exp(mu-sigma*y)
            i = i + 1

    return x_n

# ---------------------------------------------------------
# MÉTODO 1 (Aplicación): Transformada Inversa para Gamma
# ---------------------------------------------------------
def simular_gamma(rng, beta):
    """
    Genera una variable Gamma(k=2, beta) sumando dos variables Exponenciales(beta)
    generadas de manera independiente mediante transformada inversa.
    """
    exp_1 = simular_exponencial(rng, beta)
    exp_2 = simular_exponencial(rng, beta)

    x_n = exp_1 + exp_2

    return x_n

# ---------------------------------------------------------
# MÉTODO 3: Composición
# ---------------------------------------------------------
def simular_variable(n, landa, mu, sigma):
    """
    Genera n instancias de la variable X, cuya f.d.a es una composición:
    0.3 * LogNormal + 0.7 * Gamma.
    """
    # Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    x_n = np.zeros(n)

    j = 0
    intentos = 0
    while j < n:
        i = rng.random()
        # Con probabilidad 0.3 generamos una Log-Normal
        if i <= 0.3:
            x_n[j] = simular_lognormal(rng, mu, sigma)
        # Con probabilidad 0.7 generamos una Gamma(k=2, beta)
        else:
            x_n[j] = simular_gamma(rng, landa)
        j = j + 1
    return x_n

def f_densidad(x, mu, sigma, beta):
    """
    Función de densidad teórica f(x) (Mezcla de Lognormal y Gamma).
    """
    # Parte Lognormal (pesada con 0.3)
    termino_lognormal = 0.3 * (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu)**2) / (2 * sigma**2))
    
    # Parte Gamma / Erlang con k=2 (pesada con 0.7)
    termino_gamma = 0.7 * (beta**2) * x * np.exp(-beta * x)
    
    return termino_lognormal + termino_gamma

def print_media_varianza(x_n):
    print("Media =", np.mean(x_n), "\t Varianza =", np.var(x_n) )

def print_valores(x_n, n):
    print("Los primeros", n, "valores son:")
    print(x_n[:n])

def histograma(x_n, mu, sigma, beta):
    plt.figure(figsize=(10, 6))
    
    # Graficar el Histograma (Simulación)
    # Se usa density=True para normalizar el área a 1, permitiendo la comparación con la curva teórica.
    # Usamos plt.hist directamente ya que es más flexible que np.histogram manual.
    plt.hist(x_n, bins=60, density=True, alpha=0.6, color='skyblue', edgecolor='black', label='Histograma (Simulada)')
    
    # Graficar la Curva de Densidad (Teórica)
    # Generamos los puntos x dinámicamente según el valor máximo que arrojó la simulación
    x_teorico = np.linspace(0.01, max(x_n), 1000)
    y_teorico = f_densidad(x_teorico, mu, sigma, beta)
    plt.plot(x_teorico, y_teorico, label='Densidad Teórica f(x)', color='purple', linewidth=2.5)
    
    # Detalles estéticos del gráfico
    plt.title('Simulación vs Función de Densidad Teórica (Mezcla)', fontsize=14)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('Densidad f(x)', fontsize=12)
    plt.xlim(0, max(x_n)) # Ajustamos el límite X visualmente
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11)
    
    plt.show()


if __name__ == "__main__":

    n = 10000 # Iteraciones para asegurar convergencia según la Ley de los Grandes Números
    tipo = "continua"
    mu = 2
    landa = 1 # Beta para la Gamma y tasa para la exponencial base
    sigma = 0.3

    if tipo == "continua":
        print("\n--- Simulando ", n, " veces una distribución continua ---")
        x_n = simular_variable(n, landa, mu, sigma)
        print_media_varianza(x_n)
        print_valores(x_n, 15)
        histograma(x_n, mu, sigma, landa)
