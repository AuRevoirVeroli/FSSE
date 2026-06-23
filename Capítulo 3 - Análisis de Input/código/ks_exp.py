import numpy as np
from scipy.stats import kstest, expon, kstwo

def leer_datos(archivo):
    # Leer el contenido del archivo y separarlos por comas
    datos = np.loadtxt(archivo, delimiter=',')
    print("Datos:", datos)

    return datos

def estimar_lambda(datos, tipo="scipy"):

    scale = 0

    if tipo == "manual":
        param = 1/np.mean(datos)
        scale = 1/param
        print("Lambda:", param)
    elif tipo == "scipy":
        (loc, scale) = expon.fit(datos, loc= 0)
        print("Lambda (scipy):", 1/scale)

    return scale

def calcular_D(datos, scale):
    datos_ordenados = sorted(datos)
    n_datos = len(datos_ordenados)

    #Calculo D_plus
    D_plus = 0
    for i in range(0, n_datos):
        aux = (i+1)/n_datos - expon.cdf(datos_ordenados[i],scale=scale, loc=0)
        if(aux > D_plus):
            D_plus = aux

    #Calculo D_minus
    D_minus = 0
    for i in range(0, n_datos):
        aux = expon.cdf(datos_ordenados[i],scale=scale, loc=0) - (i)/n_datos
        if(aux > D_minus):
            D_minus = aux

    D = max(D_plus, D_minus)

    return D

def calcular_pvalue(D, n):
    p_value = 1 - kstwo.cdf(D, n)
    return p_value

if __name__ == "__main__":

    ##Leer datos
    datos = leer_datos('data2.txt')

    ##Estimar parámetros exponencial
    scale = estimar_lambda(datos, "scipy")

    ##Test K-S ocupando scipy
    ks_result = kstest(datos, 'expon', method='exact', args=(0, scale))
    print("\n === Test K-S scipy ===")
    print("Se obtuvo D = ", ks_result.statistic)
    print("Se obtuvo p-value = ", ks_result.pvalue)

    if(ks_result.pvalue < 0.05):
        print("Se RECHAZA la hipotesis de que la muestra viene de una Exponencial(",1/scale,")")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de una Exponencial(", 1 / scale, ")")

    ## Test K-S cálculo propio
    n = len(datos)
    D = calcular_D(datos,scale)
    p_value = calcular_pvalue(D, n)

    print("\n === Test K-S propio ===")
    print("Se obtuvo D = ", D)
    print("Se obtuvo p-value = ", p_value)

    if (p_value < 0.05):
        print("Se RECHAZA la hipotesis de que la muestra viene de una Exponencial(", 1 / scale, ")")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de una Exponencial(", 1 / scale, ")")
