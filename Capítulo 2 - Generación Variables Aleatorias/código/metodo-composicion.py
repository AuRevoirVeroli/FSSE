import numpy as np
import matplotlib.pyplot as plt

def simular_va_discreta(n):

    #Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    p = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.15, 0.15])

    #Calculando la media real (empírica) con las probabilidades como pesos
    val = np.array([1,2,3,4,5,6,7,8,9,10])
    print("Media empírica = ",np.average(val, weights=p))


    #Método de composición
    I = rng.integers(low=0, high=1, endpoint=True, size=n)
    X1= rng.integers(low=1, high=10, endpoint=True, size=n)
    X2= rng.integers(low=6, high=10, endpoint=True, size=n)

    # Si I = 1, entonces X = X1. Si I = 0, entonces X = X2
    x_n = I*X1 + (1-I)*X2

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

    print("\n--- Simulando ", n, " veces una distribución discreta ---")
    x_n = simular_va_discreta(n)
    print_media_varianza(x_n)
    print_valores(x_n, 100)
    histograma(x_n)
