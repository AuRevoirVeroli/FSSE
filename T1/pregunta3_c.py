import numpy as np
import pandas as pd
import scipy.stats as st


# ---------------------------------------------------------
# EXTRACCIÓN DE DATOS (Reutilizado del inciso 3a)
# ---------------------------------------------------------
def tiempo_atencion(df, columna_fecha_inicio, columna_fecha_fin):
    # Convertir ambas columnas a formato de fecha
    df[columna_fecha_inicio] = pd.to_datetime(df[columna_fecha_inicio])
    df[columna_fecha_fin] = pd.to_datetime(df[columna_fecha_fin])
    
    # Restar la fecha de fin menos la fecha de inicio
    # Extraer los segundos totales y dividir entre 60 para tener minutos
    duracion_atencion = (df[columna_fecha_fin] - df[columna_fecha_inicio]).dt.total_seconds() / 60.0
    
    datos = duracion_atencion.dropna().values

    return datos

def tiempo_entre_llegadas(df, columna_fechas):
    # Convertir la columna a formato de fecha y hora de pandas
    df[columna_fechas] = pd.to_datetime(df[columna_fechas])
    
    # Ordenar cronológicamente por seguridad
    df = df.sort_values(by=columna_fechas)
    
    # Calcular la diferencia entre filas contiguas (.diff())
    # Convertir a un número (ej. total de minutos) para poder graficar y promediar
    # Nota: Puedes cambiar .dt.total_seconds() / 60.0 a solo .dt.total_seconds() si prefieres segundos
    tiempos_diff = df[columna_fechas].diff().dt.total_seconds() / 60.0 
    
    # Extraer los datos, eliminando el primer valor que siempre será NaN (la primera llegada no tiene previa)
    datos = tiempos_diff.dropna().values

    return datos

def cargar_datos(archivo, columna):
    # Cargar los datos del archivo CSV
    # pd.read_csv lee el archivo y lo convierte en un DataFrame (una tabla de datos)
    df = pd.read_csv(archivo)

    # Si la columna solicitada es el tiempo entre llegadas, hacemos el cálculo especial
    if columna == 'tiempo_entre_llegadas':
        columna_fechas = 'fecha_hora_recepcion_solicitud'
        datos = tiempo_entre_llegadas(df, columna_fechas)

    elif columna == 'tiempo_atencion':
        col_inicio = 'fecha_hora_inicio_atencion'
        col_fin = 'fecha_hora_fin_atencion'
        
        datos = tiempo_atencion(df, col_inicio, col_fin)
        
    else:
        # Comportamiento normal para el resto de las columnas
        datos = df[columna].dropna().values

    return datos

# ---------------------------------------------------------
# IMPLEMENTACIÓN TEST CHI-CUADRADO (Parámetros Estimados)
# ---------------------------------------------------------
def crear_intervalos(distro, params):
    """
    Crea k=20 intervalos equiprobables (p_j = 0.05).
    Mejora notable: Utiliza la función PPF (Percent Point Function / Inversa de la FDA)
    provista por SciPy, evitando la necesidad de buscar raíces iterativamente.
    """
    # Creamos los límites de los 20 intervalos equiprobables (5% cada uno)
    percentiles = np.linspace(0, 1, 21)
    limites = []

    for p in percentiles:
        if p == 0:
            limites.append(0) # Tu dominio empieza en 0
        elif p == 1:
            limites.append(np.inf) # El último intervalo DEBE atrapar todo hacia el infinito
        else:
            valor_limite = distro.ppf(p, *params)
            limites.append(valor_limite)

    # Transformamos "limites" al formato de tu arreglo "a" (lista de pares)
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

    return N

def calcular_T(N):
    """Calcula el estadístico de prueba T = sum( (N_j - np_j)^2 / np_j )"""
    T = 0
    n = np.sum(N)
    p_i = 0.05

    for i in range(len(N)):
        T += np.square(N[i] - n*p_i)/(n*p_i)

    return T

def calcular_pvalue_chi(T, k, m):
    """
    Calcula el p-value.
    Crucial: Reduce los grados de libertad a (k - m - 1) donde 'm' es la cantidad 
    de parámetros estimados por Máxima Verosimilitud (MLE) desde la misma muestra.
    """
    pvalue = 1 - st.chi2.cdf(T, k - m - 1)

    return pvalue

# ---------------------------------------------------------
# EVALUACIÓN DE BONDAD DE AJUSTE (FIT & TESTS)
# ---------------------------------------------------------
def evaluar_ajustes_distribucion(datos, nombre_columna):
    """
    Ajusta (fit) distribuciones candidatas a los datos empíricos y ejecuta
    los tests de Kolmogorov-Smirnov y Chi-cuadrado para validar el ajuste.
    """
    print(f"\n{'='*75}")
    print(f"TESTS ESTADÍSTICOS PARA: {nombre_columna.replace('_', ' ').upper()}")
    print(f"{'='*75}")
    
    # Diccionario con las distribuciones candidatas a evaluar
    distribuciones = {
        'Exponencial': st.expon,
        'Normal': st.norm,
        'Lognormal': st.lognorm,
        'Gamma': st.gamma
    }
    
    # Filtro de seguridad: Lognormal, Gamma y Exponencial requieren dominio x > 0
    datos_positivos = datos[datos > 0]
    
    for nombre, dist in distribuciones.items():
        # Usamos los datos positivos para las de tiempo, y todos para la Normal
        datos_fit = datos_positivos if nombre != 'Normal' else datos
        
        # Ajustar los datos para obtener los parámetros (fit)
        parametros = dist.fit(datos_fit)
        
        # Test de Kolmogorov-Smirnov (KS)
        ks_stat, ks_pvalue = st.kstest(datos_fit, dist.cdf, args=parametros)
        
        # Test de Chi-cuadrado
        n = len(datos)
        a = crear_intervalos(dist, parametros)
        k = len(a)
        N = contar_datos(datos, a)
        m = len(parametros)

        T = calcular_T(N)
        chi2_pvalue = calcular_pvalue_chi(T, k, m)
            
        # Imprimimos los resultados
        print(f"\n> Distribución {nombre.upper()}:")
        print(f"  - Test K-S:        Estadístico = {ks_stat:.4f} | p-value = {ks_pvalue:.4e}")
        print(f"  - Test Chi-cuad:   Estadístico = {T:.4f} | p-value = {chi2_pvalue:.4e}")
        
        # Regla de decisión estricta de alpha = 0.05
        if ks_pvalue > 0.05 and chi2_pvalue > 0.05:
            print("    [✓] Buen ajuste: El p-value es mayor a 0.05. No se rechaza la distribución.")
        else:
            print("    [X] Mal ajuste: El p-value es menor a 0.05. Se rechaza la distribución.")


# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------
if __name__ == "__main__":
    archivo_csv = 'datos_petrolera.csv'
    
    columnas_de_interes = [
        'tiempo_entre_llegadas', 
        'tiempo_atencion', 
        'cantidad_barriles_solicitados'
    ]

    for col in columnas_de_interes:
        print(f"\n" + "="*50)
        print(f"Procesando: {col}")
        print("="*50)
        
        try:
            datos_extraidos = cargar_datos(archivo_csv, col)
            evaluar_ajustes_distribucion(datos_extraidos, col)
            
        except KeyError as e:
            print(f"Error: Faltan columnas necesarias en el archivo para procesar '{col}'. Detalle: {e}")
        except Exception as e:
            print(f"Ocurrió un error al procesar '{col}': {e}")