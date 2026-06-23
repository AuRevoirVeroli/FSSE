import numpy as np
from scipy.stats import chi2, kstest, kstwo
from scipy.optimize import root_scalar
from scipy.integrate import quad

# ---------------------------------------------------------
# FUNCIONES DE SIMULACIÓN (Misma lógica del inciso 1b)
# ---------------------------------------------------------
def h(x):
    return 2/(np.sqrt(2*np.pi))*np.exp(-np.power(x,2)/2)

def g(x):
    return np.exp(-x)

def simular_exponencial(rng, alpha):
    u_n = rng.random()

    x_n = - np.log(u_n)/alpha
    return x_n

def simular_lognormal(rng, mu, sigma):

    c = 2/np.sqrt(2*np.pi)*np.exp(0.5)

    # Método de aceptación y rechazo.
    i = 0
    while i < 1:
        u1 = rng.random()
        u2 = rng.random()
        y = simular_exponencial(rng, 1)

        if u1 < h(y)/(g(y)*c):
            if u2 < 0.5:
                x_n = np.exp(mu+sigma*y)
            else:
                x_n = np.exp(mu-sigma*y)
            i = i + 1

    return x_n

def simular_gamma(rng, beta):
    exp_1 = simular_exponencial(rng, beta)
    exp_2 = simular_exponencial(rng, beta)

    x_n = exp_1 + exp_2

    return x_n

def simular_variable(n, landa, mu, sigma):
    # Iniciando el generador de números aleatorios
    rng = np.random.default_rng(seed=0)

    x_n = np.zeros(n)

    j = 0
    intentos = 0
    while j < n:
        i = rng.random()
        if i <= 0.3:
            x_n[j] = simular_lognormal(rng, mu, sigma)
        else:
            x_n[j] = simular_gamma(rng, landa)
        j = j + 1
    return x_n

def f_densidad(x, mu, sigma, beta):
    # Parte Lognormal (pesada con 0.3)
    termino_lognormal = 0.3 * (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu)**2) / (2 * sigma**2))
    
    # Parte Gamma / Erlang con k=2 (pesada con 0.7)
    termino_gamma = 0.7 * (beta**2) * x * np.exp(-beta * x)
    
    return termino_lognormal + termino_gamma

# ---------------------------------------------------------
# TEST CHI-CUADRADO DE BONDAD DE AJUSTE
# ---------------------------------------------------------
def fda_composicion(x_val):
    """
    Calcula la Función de Distribución Acumulada (FDA) empírica 
    integrando numéricamente la función de densidad teórica.
    """
    return quad(f_densidad, 0, x_val, args=(mu, sigma, landa))[0]

def crear_intervalos():
    """
    Crea k=20 intervalos equiprobables (p_j = 0.05).
    Recomendación de Law: Intervalos equiprobables aseguran que np_j >= 5.
    Se busca la raíz 'x' donde F(x) - p = 0 para encontrar los límites.
    """
    percentiles = np.linspace(0, 1, 21)
    limites = []

    for p in percentiles:
        if p == 0:
            limites.append(0) # Tu dominio empieza en 0
        elif p == 1:
            limites.append(np.inf) # El último intervalo abarca hasta el infinito
        else:
            # Encuentra el valor x tal que la probabilidad acumulada sea igual al percentil p
            res = root_scalar(lambda datos: fda_composicion(datos) - p, bracket=[0.001, 100])
            limites.append(res.root)

    # Formatea los límites como lista de pares: [[a0, a1), [a1, a2), ...]
    a_calculado = [[limites[i], limites[i+1]] for i in range(len(limites)-1)]

    return a_calculado

def contar_datos(datos, a):
    """Cuenta la frecuencia observada (N_j) en cada intervalo."""
    N = np.zeros(len(a))

    for i in range(len(datos)):
        for j in range(len(a)):
            if(datos[i] >= a[j][0] and datos[i] < a[j][1]):
                N[j] += 1
                break
    print("N:", N)

    return N

def calcular_T(N):
    """
    Calcula el estadístico de prueba T:
    T = sum( (N_j - np_j)^2 / np_j )
    """
    T = 0
    n = np.sum(N)
    p_i = 0.05 # Probabilidad esperada por intervalo (1/20)

    for i in range(len(N)):
        T += np.square(N[i] - n*p_i)/(n*p_i)

    print("T = ", T)
    return T

def calcular_pvalue(T, k, m):
    """
    Calcula el p-value usando la distribución Chi-cuadrado.
    Grados de libertad = k - 1 - m. 
    En este caso m = 0 (parámetros conocidos y no estimados de la muestra).
    """
    pvalue = 1 - chi2.cdf(T, k - m - 1)
    print("pvalue = ", pvalue)

    return pvalue

# ---------------------------------------------------------
# TEST DE KOLMOGOROV-SMIRNOV (K-S)
# ---------------------------------------------------------
def calcular_D(datos):
    """
    Calcula el estadístico D de Kolmogorov-Smirnov.
    Compara la FDA empírica i/n con la FDA teórica F(x_(i)).
    """
    datos_ordenados = sorted(datos) # X_(1), X_(2), ..., X_(n)
    n_datos = len(datos_ordenados)

    # Cálculo diferencia por exceso (D+)
    D_plus = 0
    for i in range(0, n_datos):
        aux = (i+1)/n_datos - fda_composicion(datos_ordenados[i])
        if(aux > D_plus):
            D_plus = aux

    # Cálculo diferencia por defecto (D-)
    D_minus = 0
    for i in range(0, n_datos):
        aux = fda_composicion(datos_ordenados[i]) - (i)/n_datos
        if(aux > D_minus):
            D_minus = aux

    # El estadístico es el máximo entre D+ y D-
    D = max(D_plus, D_minus)

    return D

def calcular_pvalue_ks(D, n):
    """Calcula el p-value para D usando la distribución de Kolmogorov kstwo."""
    p_value = 1 - kstwo.cdf(D, n)
    return p_value

# ---------------------------------------------------------
# EXPORTACIÓN LaTeX
# ---------------------------------------------------------
def exportar_tabla_latex(a, N, n):
    k = len(a)
    p_j = 1.0 / k  # Al ser equiprobables, p_j es igual para todos
    esperado = n * p_j

    latex_str = []
    latex_str.append("\\begin{table}[htpb]")
    latex_str.append("\\centering")
    latex_str.append("\\begin{tabular}{|c|c|c|c|}")
    latex_str.append("\\hline")
    # Usamos doble backslash para escapar los caracteres especiales en el string de Python
    latex_str.append("$j$ & Intervalo & $N_j$ & $n \\cdot p_j$ \\\\")
    latex_str.append("\\hline")

    for j in range(k):
        lim_inf = a[j][0]
        lim_sup = a[j][1]
        
        # Formateamos a 4 decimales. Si el límite superior es infinito, usamos el comando de LaTeX
        str_inf = f"{lim_inf:.4f}"
        str_sup = "\\infty" if np.isinf(lim_sup) else f"{lim_sup:.4f}"
        
        intervalo_str = f"$[{str_inf}, {str_sup})$"
        
        # Construimos la fila de la tabla
        latex_str.append(f"{j+1} & {intervalo_str} & {int(N[j])} & {esperado:.1f} \\\\")

    latex_str.append("\\hline")
    latex_str.append("\\end{tabular}")
    latex_str.append("\\caption{Frecuencias observadas ($N_j$) y esperadas ($n \\cdot p_j$) por intervalo equiprobable.}")
    latex_str.append("\\label{tab:frecuencias}")
    latex_str.append("\\end{table}")

    print("\n=== Código LaTeX de la Tabla ===")
    print("\n".join(latex_str))
    print("================================\n")

# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------
if __name__ == "__main__":

    n = 10000
    mu = 2
    landa = 1
    sigma = 0.3

    # H0: La muestra proviene de la distribución teórica de la mezcla
    datos = simular_variable(n, landa, mu, sigma)

    n = len(datos)
    a = crear_intervalos()
    k = len(a)
    N = contar_datos(datos, a)

    # descomentar para obtener una tabla de Latex
    # exportar_tabla_latex(a, N, n)

    print("\n === Test Chi-cuadrado ===")
    T = calcular_T(N)
    pvalue = calcular_pvalue(T, k, 0) # m=0 porque los parámetros (mu, sigma, beta) son teóricos, no estimados.

    # Regla de decisión
    if pvalue < 0.05:
        print("Se RECHAZA la hipotesis de que la muestra viene de la distribución")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de la distribución")


    print("\n ------------------ \n")

    ## Test K-S cálculo propio
    n = len(datos)
    D = calcular_D(datos)
    p_value = calcular_pvalue_ks(D, n)

    print("\n === Test K-S ===")
    print("Se obtuvo D = ", D)
    print("Se obtuvo p-value = ", p_value)

    # Regla de decisión
    if (p_value < 0.05):
        print("Se RECHAZA la hipotesis de que la muestra viene de la distribución")
    else:
        print("No se puede rechazar la hipotesis de que la muestra viene de la distribución")

