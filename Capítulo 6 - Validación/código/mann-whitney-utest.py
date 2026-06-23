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

    Rx = calcular_R(x,y)
    nx = len(x)
    ny = len(y)

    Ux = Rx - nx*(nx+1)/2
    Uy = nx * ny - Ux
    U = max(Ux, Uy)

    return U

def calcular_valor_p_U(U, nx, ny):
    mu = nx * ny/ 2
    sigma = np.sqrt(nx * ny * (nx + ny + 1) / 12)
    pvalue = 2 * (1 - norm.cdf((U - mu) / sigma))

    print("pvalue(U)=", pvalue)


if __name__ == "__main__":
    # Datos aleatorios -- si son muchos la corrección de scipy es despreciable
    np.random.seed(0)
    x = np.random.normal(size=100, loc=0, scale=1)
    y = np.random.normal(size=100, loc=0, scale=1)
    #y = np.random.exponential(size=100)

    nx = len(x)
    ny = len(y)

    # Calcular pvalue Mann-Whitney (Ross)
    print("\n== Test Mann-Whitney con suma de rankings (Rx) ==")
    Rx = calcular_R(x,y)
    print("Rx = ", Rx)
    calcular_valor_p(Rx, nx, ny)

    print("\n== Test Mann-Whitney con suma de rankings (Ry) ==")
    Ry = calcular_R(y, x)
    print("Ry = ", Ry)
    calcular_valor_p(Ry, ny, nx)

    # Calular pvalue U-test (alternativo\original)
    print("\n== Test Mann-Whitney con estadístico U ==")
    U = calcular_U(x,y)
    print("U = ", U)
    calcular_valor_p_U(U, nx, ny)

    # Cálculo con SciPy
    print("\n== Test Mann-Whitney Scipy ==")
    Ux, p = mannwhitneyu(x, y, method="asymptotic")
    print("Ux =", Ux, "Uy =", nx*ny - Ux)
    print("p-value =",p)


