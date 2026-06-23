import numpy as np
from scipy.stats import mannwhitneyu, norm

def calcular_R(x,y):
    z = np.concatenate((np.array(x), np.array(y)) )
    rank = z.argsort().argsort() + 1
    R = np.sum(rank[:len(x)])

    return R

def calcular_valor_p(R, nx, ny):
    mu = nx * (nx + ny + 1) / 2
    sigma = np.sqrt(nx * ny * (nx + ny + 1) / 12)
    pvalue = 2 * min(1 - norm.cdf((R - mu) / sigma), norm.cdf((R - mu) / sigma))

    print("pvalue(R)=", pvalue)

def calcular_U(x,y):
    # Calular U-test (alternativo\original)
    Rx = calcular_R(x,y)
    nx = len(x)
    ny = len(y)

    Ux = Rx - nx*(nx+1)/2
    Uy = nx * ny - Ux
    U = max(Ux, Uy)

    return U

def calcular_valor_p_U(U, nx, ny):
    # Calular pvalue U-test (alternativo\original)
    mu = nx * ny/ 2
    sigma = np.sqrt(nx * ny * (nx + ny + 1) / 12)
    pvalue = 2 * (1 - norm.cdf((U - mu) / sigma))

    print("pvalue(U)=", pvalue)

    return pvalue