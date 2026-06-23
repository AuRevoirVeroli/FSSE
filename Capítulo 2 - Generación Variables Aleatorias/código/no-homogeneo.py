import numpy as np
import matplotlib.pyplot as plt
from PIL.SgiImagePlugin import SGI16Decoder


def simular_poisson(alpha, time):

    print("\n--- Simulando un proceso Poisson entre [0,",s, ") con lambda = ", alpha," ---\n")

    # Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=10)

    #número de envetos
    m = rng.poisson(alpha*time)
    print("Cantidad de eventos p.p: ", m)

    #Tiempos de enventos desordanos
    u_m = rng.uniform(low= 0, high= time, size = m)

    #Ordenar los tiempos de los eventos
    u_m = np.sort(u_m)

    return u_m


def alpha_t(t):
    return 4*np.sqrt(t)

def simular_poissson_no_homogeneo(time):
    # Calculamos el alpha_max de 4*sqrt(time)
    alpha = alpha_t(time)

    # Simulamos los tiempos entre eventos de un p.p(alpha)
    sn = simular_poisson(alpha, time)
    m = np.size(sn)

    # Creamos las probabilidades de aceptar
    pt= alpha_t(sn)/alpha

    # Simulamos uniformes(0,1)
    rng = np.random.default_rng(seed=0)
    un = rng.uniform(low=0, high=1, size=m)

    # Vemos que valores aceptamos
    acepto = 0
    S_n = np.zeros(m)
    for i in range(m):
        if un[i] < pt[i]:
            S_n[acepto] = sn[i]
            acepto = acepto + 1

    S_n = np.resize(S_n,acepto)

    print("Cantidad de eventos p.p.n.h: ", acepto)

    return S_n

def print_valores(x_n, n):
    print("Los primeros", n, "valores son:")
    print(x_n[:n])

def histograma(x_n):
    counts, bins = np.histogram(x_n, bins=10)
    plt.hist(bins[:-1], bins, weights=counts,density=False)
    plt.show()

if __name__ == "__main__":

    s = 100

    S_n = simular_poissson_no_homogeneo(s)
    print_valores(S_n, np.size(S_n))
    histograma(S_n)