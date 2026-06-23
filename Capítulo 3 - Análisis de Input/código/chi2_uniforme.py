import numpy as np
from scipy.stats import chi2


def contar_numeros(archivo):
    # Leer el contenido del archivo y separarlos por comas
    datos = np.loadtxt(archivo, delimiter=',')
    print("Datos:", datos)

    # Obtener los números únicos y contar sus ocurrencias
    unicos, conteos = np.unique(datos, return_counts=True)

    # Crear un diccionario para facilitar la visualización
    resultado = dict(zip(unicos, conteos))

    print("N = ", resultado)
    return resultado

def calcular_T(N):
    T = 0
    n = 50
    p_i = 1/5

    for i in range(1, 6):
        T += np.square(N[i] - n*p_i)/(n*p_i)

    print("T = ", T)
    return T

def calcular_pvalue(T, k):
    pvalue = 1 - chi2.cdf(T, k-1)
    print("pvalue = ", pvalue)

    return pvalue


if __name__ == "__main__":

    N = contar_numeros('data1.txt')
    T = calcular_T(N)
    pvalue = calcular_pvalue(T, 5)

    if pvalue < 0.05:
        print("Se RECHAZA la hipotesis de que la muestra viene de una Uniforme(1,5)")
    else :
        print("No se puede rechazar la hipotesis de que la muestra viene de una Uniforme(1,5)")


