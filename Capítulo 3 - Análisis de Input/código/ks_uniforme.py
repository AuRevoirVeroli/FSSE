import numpy as np
from scipy.stats import kstest, expon, kstwo, uniform


def leer_datos(archivo):
    # Leer el contenido del archivo y separarlos por comas
    datos = np.loadtxt(archivo, delimiter=',')
    print("Datos:", datos)

    return datos

if __name__ == "__main__":

    ##Leer datos
    datos = leer_datos('data3.txt')
    loc = 2
    scale= 90 - loc

    ##Test K-S ocupando scipy
    ks_result = kstest(datos, 'uniform', method='exact', args=(loc, scale))
    print(ks_result)
    print("\n === Test K-S scipy ===")
    print("Se obtuvo D = ", ks_result.statistic)
    print("Se obtuvo p-value = ", ks_result.pvalue)

    if(ks_result.pvalue < 0.05):
        print("Se RECHAZA la hipotesis de que la muestra viene de una Uniforme(",loc,", ",loc + scale,")")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de una Uniforme(",loc,", ",loc + scale,")")