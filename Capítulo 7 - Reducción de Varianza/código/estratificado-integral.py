import numpy as np
from numpy.ma.core import concatenate
from scipy.stats import expon



def estimar_integral_estraticifando(n, k, h_expo = True):

    seed = 0
    rng = np.random.default_rng(seed=seed)
    ni = int(n/k)
    pi = 1/k

    barx_i = np.zeros(k)
    si_cuadrado = np.zeros(k)

    for i in range(k):
        u_i = rng.uniform(low= i/k, high= (i+1)/k, size=ni)

        if h_expo:
            x_i = np.exp(u_i)
        else:
            x_i = np.cos(2*np.pi*u_i)

        barx_i[i] = np.mean(x_i)
        si_cuadrado[i] = np.var(x_i, ddof=1)

    estimador = np.sum(barx_i)*pi
    varianza = np.sum(si_cuadrado)*pi/n

    return estimador, varianza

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

        #### Muestreo Estratificado
        for k in [2, 4, 10]:
            print("\n--- Muestreo Estratificado  k =",k," ---")
            for n in num_replicas:
                theta, varianza = estimar_integral_estraticifando(n, k, h_expo = h_expo)
                theta = float("{:.5f}".format(theta))
                s2 = float("{:.4f}".format(varianza*n))
                varianza = float("{:.7f}".format(varianza))
                print("réplicas = ", n, "\tEstimador = ", theta, "\tS^2(n) =" , s2 ,"\tVarianza = ", varianza)
