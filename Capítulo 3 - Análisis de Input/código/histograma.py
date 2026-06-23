import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, expon, chi2


def print_media_varianza(x_n):
    print("Media =", np.mean(x_n), "\t Varianza =", np.var(x_n) )

def histograma(x_n):
    # Parámetros clave
    # bins: número de barras (default = 10)
    # density:
        # False: cuenta número de observaciones en cada bin
        # True: normaliza para que paresca una densidad
    counts, bins = np.histogram(x_n, bins=50, density=False)
    plt.hist(bins[:-1], bins, weights=counts)
    plt.show()

if __name__ == "__main__":

    n = 100000

    print("\n--- Simulando ", n, " veces una Normal(0,1) ---")
    x_n = norm.rvs(loc= 0, scale=1, size=n)
    print_media_varianza(x_n)
    histograma(x_n)

    lambda_val =3
    print("\n--- Simulando ", n, " veces una Exponencial(",lambda_val,") ---")
    x_n = expon.rvs(scale=1/lambda_val, size=n)
    print_media_varianza(x_n)
    histograma(x_n)
