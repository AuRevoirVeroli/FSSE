import numpy as np
import matplotlib.pyplot as plt

def simular_va_discreta(n):

    #Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    x_n = np.zeros(n)
    p = np.array([0.11, 0.12, 0.09, 0.08, 0.12, 0.10, 0.09, 0.09, 0.10, 0.10])

    #Calculando la media real (empirica) con las probabilidades como pesos
    val = np.array([1,2,3,4,5,6,7,8,9,10])
    print("Media empírica = ",np.average(val, weights=p))

    # Método de aceptación y rechazo
    i = 0
    intentos = 0
    while i < n:
        u = rng.random()
        y = rng.integers(low = 1, high = 10, endpoint = True)

        if u < p[y-1]/0.12:
            x_n[i] = y
            i = i + 1
        intentos = intentos + 1

    print("Ratio aceptaciones/intentos (probabilidad de aceptar) = ", n/intentos)
    print("Probabilidad teórica de aceptar (1/c) = ", 1/1.2 )

    return x_n

def h(x):
    return 2/(np.sqrt(2*np.pi))*np.exp(-np.power(x,2)/2)

def g(x):
    return np.exp(-x)

def simular_normal(n):
    # Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    x_n = np.zeros(n)
    c = 2/np.sqrt(2*np.pi)*np.exp(0.5)

    # Método de aceptación y rechazo.
    i = 0
    intentos = 0
    while i < n:
        u1 = rng.random()
        u2 = rng.random()
        y = rng.exponential(scale=1)

        if u1 < h(y)/(g(y)*c):
            if u2 < 0.5:
                x_n[i] = y
            else:
                x_n[i] = -y
            i = i + 1
        intentos = intentos + 1

    print("Ratio aceptaciones/intentos (probabilidad de aceptar) = ", n / intentos)
    print("Probabilidad teórica de aceptar (1/c) = ", 1 / c)

    return x_n


def print_media_varianza(x_n):
    print("Media =", np.mean(x_n), "\t Varianza =", np.var(x_n) )

def print_valores(x_n, n):
    print("Los primeros", n, "valores son:")
    print(x_n[:n])

def histograma(x_n):
    counts, bins = np.histogram(x_n)
    plt.hist(bins[:-1], bins, weights=counts,density=True)
    plt.show()

if __name__ == "__main__":

    n = 100000
    #tipo = "discreta"
    tipo = "normal"

    if tipo == "discreta":
        print("\n--- Simulando ", n, " veces una distribución discreta ---")
        x_n = simular_va_discreta(n)
        print_media_varianza(x_n)
        print_valores(x_n, 15)
        histograma(x_n)

    elif tipo == "normal":
        print("\n--- Simulando ", n, " veces una Normal(0,1) ---")
        x_n = simular_normal(n)
        print_media_varianza(x_n)
        print_valores(x_n, 15)
        histograma(x_n)