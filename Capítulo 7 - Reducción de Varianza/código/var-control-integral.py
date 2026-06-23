import numpy as np
from numpy.ma.core import concatenate
from scipy.stats import expon



def estimar_integral_varaible_de_control(n, h_expo = True):

    seed = 0
    rng = np.random.default_rng(seed=seed)
    u_n = rng.random(size=n)

    if h_expo:
        x_n = np.exp(u_n)
        c = -(1 - (np.exp(1) -1)/2)*12
    else:
        x_n = np.cos(2*np.pi*u_n)
        c = 1

    x_c = x_n + c*(u_n - 0.5)

    estimador = np.mean(x_c)
    s_cuadrado = np.var(x_c, ddof=1)

    return estimador, s_cuadrado/n

def estimar_integral_independiente(n, h_expo = True):

    seed = 0
    rng = np.random.default_rng(seed=seed)
    u_n = rng.random(size=n)

    if h_expo:
        x_n = np.exp(u_n)
    else:
        x_n = np.cos(2*np.pi*u_n)

    estimador = np.mean(x_n)
    s_cuadrado = np.var(x_n, ddof=1)

    return estimador, s_cuadrado/n


if __name__ == "__main__":

    num_replicas = [20, 100, 1000, 10000]

    for h_expo in [True, False]:
        if h_expo:
            print("\n\n== Integral de h(x) = e^x == ")
        else:
            print("\n\n== Integral de h(x) = cos(2*pi*x) ==")

        ### Variables Independientes
        print("\n--- Variables Independientes ---")
        for n in num_replicas:
            theta, varianza = estimar_integral_independiente(n, h_expo = h_expo)
            theta = float("{:.5f}".format(theta))
            s2 = float("{:.4f}".format(varianza*n))
            varianza = float("{:.7f}".format(varianza))
            print("réplicas = ", n, "\tEstimador = ", theta, "\tS^2(n) =" , s2 ,"\tVarianza = ", varianza)

        #### Variables  de Control
        print("\n--- Variables de Control ---")
        for n in num_replicas:
            theta, varianza = estimar_integral_varaible_de_control(n, h_expo = h_expo)
            theta = float("{:.5f}".format(theta))
            s2 = float("{:.4f}".format(varianza*n))
            varianza = float("{:.7f}".format(varianza))
            print("réplicas = ", n, "\tEstimador = ", theta, "\tS^2(n) =" , s2 ,"\tVarianza = ", varianza)
