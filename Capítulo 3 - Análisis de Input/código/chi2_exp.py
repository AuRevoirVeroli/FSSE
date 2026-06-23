import numpy as np
from scipy.stats import chi2, expon

def leer_datos(archivo):
    # Leer el contenido del archivo y separarlos por comas
    datos = np.loadtxt(archivo, delimiter=',')
    print("Datos:", datos)

    return datos

def estimar_lambda(datos):
    param = 1/np.mean(datos)
    print("Lambda:", param)

    (loc, scale) = expon.fit(datos, loc= 0)
    print("Lambda (scipy):", 1/scale)

    return param

def contar_datos(datos, a):

    N = np.zeros(len(a))

    for i in range(len(datos)):
        for j in range(len(a)):
            if(datos[i] >= a[j][0] and datos[i] < a[j][1]):
                N[j] += 1
                break
    print("N:", N)

    return N

def calcular_T(N):
    T = 0
    n = np.sum(N)
    p_i = 0.05

    for i in range(len(N)):
        T += np.square(N[i] - n*p_i)/(n*p_i)

    print("T = ", T)
    return T

def calcular_pvalue(T, k, m):
    pvalue = 1 - chi2.cdf(T, k - m - 1)
    print("pvalue = ", pvalue)

    return pvalue

if __name__ == "__main__":

    datos = leer_datos('data2.txt')
    param = estimar_lambda(datos)

    # Intervalos - libro de Law tabla 6.12
    n = len(datos)
    a = [ [0,0.020], [0.020,0.042], [0.042,0.065], [0.065,0.089], [0.089,0.115],
          [0.115,0.142], [0.142,0.172], [0.172,0.204], [0.204,0.239], [0.239,0.277],
          [0.277,0.319], [0.319,0.366], [0.366,0.419], [0.419,0.480], [0.480,0.553],
          [0.553,0.642], [0.642,0.757], [0.757,0.919], [0.919,1.195], [1.195,2] ]
    k = len(a)
    N = contar_datos(datos, a)

    T = calcular_T(N)
    pvalue = calcular_pvalue(T, k, 1)

    if pvalue < 0.05:
        print("Se RECHAZA la hipotesis de que la muestra viene de una Exponencial(", param ,")")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de una Exponencial(", param ,")")