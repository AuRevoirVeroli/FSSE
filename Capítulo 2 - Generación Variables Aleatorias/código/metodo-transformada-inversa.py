import numpy as np
import matplotlib.pyplot as plt

def simular_exponencial(n, alpha):
    rng = np.random.default_rng(seed=0)
    u_n = rng.random(size=n)

    x_n = - np.log(u_n)/alpha
    return x_n

def simular_uniforme_discreta(n, a, b):
    rng = np.random.default_rng(seed=0)
    u_n = rng.random(size=n)

    x_n = np.zeros(n)
    valores = b - a + 1
    prob = 1/valores

    for i in range(n):
        for j in range(valores):
            if u_n[i] < prob*(j+1):
                x_n[i] = a + j
                break

    return x_n

def print_media_varianza(x_n):
    print("Media =", np.mean(x_n), "\t Varianza =", np.var(x_n) )

def print_valores(x_n, n):
    print("Los primeros ", n, "valores son:")
    print(x_n[:n])

def histograma(x_n):
    counts, bins = np.histogram(x_n)
    plt.hist(bins[:-1], bins, weights=counts,density=True)
    plt.show()

if __name__ == "__main__":

    n = 100000
    #tipo="Exponencial"
    tipo="Uniforme"

    # ==============================================
    # Simulación de una v.a. Exponencial
    # ==============================================
    if tipo == "Exponencial":
        alpha = 0.5

        print("\n--- Simulando ", n, " veces una Exponencial(", alpha, ") ---")
        x_n = simular_exponencial(n, alpha)
        print_valores(x_n, 5)
        print_media_varianza(x_n)
        histograma(x_n)

    # ==============================================
    # Simulación de una v.a. Uniforme discreta
    # ==============================================
    elif tipo == "Uniforme":
        a = 0
        b =100

        print("\n--- Simulando ", n," veces una Uniforme(", a, ", ", b, ") ---")

        x_n = simular_uniforme_discreta(n, a, b)
        print_valores(x_n, 15)
        print_media_varianza(x_n)
        histograma(x_n)

