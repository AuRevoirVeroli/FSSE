import numpy as np
import matplotlib.pyplot as plt


def simular_poisson(alpha, time):

    print("\n--- Simulando un proceso Poisson entre [0,",s, ") con lambda = ", alpha," ---\n")

    # Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    #número de eventos
    m = rng.poisson(alpha*time)
    print("Cantidad de eventos: ", m)

    #Tiempos de eventos desordenados
    u_m = rng.uniform(low= 0, high= time, size = m)

    #Ordenar los tiempos de los eventos
    u_m = np.sort(u_m)

    #Tiempo entre eventos
    T_n = np.zeros(m)
    T_n[0] = u_m[0]
    T_n[1:m] =  u_m[1:m] - u_m[0:m-1]

    return T_n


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

    s = 1000
    alpha = 2

    t_n = simular_poisson(alpha, s)

    print_media_varianza(t_n)
    print_valores(t_n, 10)
    histograma(t_n)