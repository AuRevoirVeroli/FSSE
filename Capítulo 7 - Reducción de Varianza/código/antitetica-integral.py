import numpy as np
from numpy.ma.core import concatenate
from scipy.stats import expon


def variables_independientes(seed):
    rng = np.random.default_rng(seed=seed)
    u_n = rng.random(size=2)

    return u_n

def variables_antiteticas(seed):

    rng = np.random.default_rng(seed=seed)
    u_n = rng.random(size=1)
    u_n = np.array([u_n, 1 - u_n])

    return u_n

def estimar_integral(m, inpedendiente=True, h_expo = True):

    X = []
    seed = 0

    for i in range(m):
        if inpedendiente:
            u_n = variables_independientes(seed + i)
        else:
            u_n = variables_antiteticas(seed + i)

        if h_expo:
            h_n = np.exp(u_n)
        else:
            h_n = np.cos(2*np.pi*u_n)

        X.append(np.mean(h_n))

    estimador = np.mean(X)
    s_cuadrado = np.var(X, ddof=1)

    return estimador, s_cuadrado/m


if __name__ == "__main__":

    num_pares = [20, 100, 1000, 10000]

    for h_expo in [True, False]:
        if h_expo:
            print("\n\n== Integral de h(x) = e^x == ")
        else:
            print("\n\n== Integral de h(x) = cos(2*pi*x) ==")

        ### Variables Independientes
        print("\n--- Variables Independientes ---")
        for n in num_pares:
            theta, varianza = estimar_integral(n, inpedendiente=True, h_expo = h_expo)
            theta = float("{:.5f}".format(theta))
            s2 = float("{:.4f}".format(varianza*n))
            varianza = float("{:.7f}".format(varianza))
            print("pares = ", n, "\tEstimador = ", theta, "\tS^2(n) =" , s2 ,"\tVarianza = ", varianza)

        #### Variables Antitéticas
        print("\n--- Variables Antitéticas ---")
        for n in num_pares:
            theta, varianza = estimar_integral(n, inpedendiente=False, h_expo = h_expo)
            theta = float("{:.5f}".format(theta))
            s2 = float("{:.4f}".format(varianza*n))
            varianza = float("{:.7f}".format(varianza))
            print("pares = ", n, "\tEstimador = ", theta, "\tS^2(n) =" , s2 ,"\tVarianza = ", varianza)
