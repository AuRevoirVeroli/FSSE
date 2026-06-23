import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# FUNCIONES BASE DE EXTRACCIÓN (Reutilizadas)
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

# ---------------------------------------------------------
# NUEVO: FILTRADO POBLACIONAL POR TIPO DE CLIENTE
# ---------------------------------------------------------
def cargar_datos_tipo_cliente(archivo, columna, tipo_cliente):
    """
    Carga los datos y los segmenta según la subpoblación (Normal o Preferencial).
    Esto es crucial para aislar el comportamiento de cada grupo antes de 
    hacer los tests comparativos o de bondad de ajuste.
    """
    # Cargar los datos del archivo CSV
    # pd.read_csv lee el archivo y lo convierte en un DataFrame (una tabla de datos)
    df = pd.read_csv(archivo)

    df_tipo = df[df['tipo_cliente'] == tipo_cliente].copy()

    # Filtrado lógico con Pandas para aislar la muestra del tipo de cliente
    if columna == 'tiempo_entre_llegadas':
        columna_fechas = 'fecha_hora_recepcion_solicitud'
        datos = tiempo_entre_llegadas(df_tipo, columna_fechas)

    elif columna == 'tiempo_atencion':
        col_inicio = 'fecha_hora_inicio_atencion'
        col_fin = 'fecha_hora_fin_atencion'
        
        datos = tiempo_atencion(df_tipo, col_inicio, col_fin)
        
    else:
        # Comportamiento normal para el resto de las columnas
        datos = df_tipo[columna].dropna().values

    return datos

# ---------------------------------------------------------
# FUNCIONES AUXILIARES Y DE ESTADÍSTICA DESCRIPTIVA
# ---------------------------------------------------------
def obtener_unidad(columna):
    if columna == 'tiempo_entre_llegadas':
        return 'minutos'
    elif columna == 'cantidad_barriles_solicitados':
        return 'barriles'
    elif columna == 'tiempo_atencion':
        return 'minutos'
    else:
        return ''

def mostrar_estadistica(datos, columna):
    if columna == 'tipo_cliente':
        # Para texto: Calculamos el conteo de cada categoría usando pandas
        conteo = pd.Series(datos).value_counts()
        total = len(datos)
        print(f"Resumen de {columna}:")
        for tipo, cantidad in conteo.items():
            porcentaje = (cantidad / total) * 100
            print(f"  - {tipo.capitalize()}: {cantidad} clientes ({porcentaje:.1f}%)")
    else:
        # Para números: Calculamos media y varianza
        media = np.mean(datos)
        varianza = np.var(datos)
        unidad = obtener_unidad(columna)
        print(f"La media de {columna} es: {media:.2f} {unidad}")
        print(f"La varianza de {columna} es: {varianza:.2f} {unidad} al cuadrado")

# ---------------------------------------------------------
# VISUALIZACIÓN COMPARATIVA
# ---------------------------------------------------------
def mostrar_grafico(datos, columna, tipo_cliente):
    plt.figure(figsize=(10, 6))
    
    # Histograma para números
    unidad = obtener_unidad(columna)
    plt.hist(datos, bins=20, color='skyblue', edgecolor='black')
    plt.title(f'Histograma de {columna.replace("_", " ").title()} para cliente tipo {tipo_cliente}', fontsize=14)
    plt.xlabel(f'{columna.replace("_", " ").title()} ({unidad})', fontsize=12)
    plt.ylabel('Frecuencia', fontsize=12)
    
    plt.grid(axis='y', alpha=0.75)
    plt.show()

def mostrar_histograma_comparativo(datos_normal, datos_preferencial, columna):
    """
    Superpone los histogramas de ambas subpoblaciones para inspección visual 
    antes de aplicar el rigor estadístico del Test de Kruskal-Wallis.
    """
    plt.figure(figsize=(10, 6))
    
    unidad = obtener_unidad(columna)
    
    # Usamos alpha=0.6 para dar transparencia y ver la superposición de ambos
    plt.hist(datos_normal, bins=20, color='blue', alpha=0.6, edgecolor='black', label='Normal')
    plt.hist(datos_preferencial, bins=20, color='red', alpha=0.6, edgecolor='black', label='Preferencial')
    
    plt.title(f'Histograma Comparativo de {columna.replace("_", " ").title()}', fontsize=14)
    plt.xlabel(f'{columna.replace("_", " ").title()} ({unidad})', fontsize=12)
    plt.ylabel('Frecuencia', fontsize=12)
    
    # Agregamos la leyenda para distinguir los colores
    plt.legend(loc='upper right')
    plt.grid(axis='y', alpha=0.75)
    plt.show()

# ---------------------------------------------------------
# FUNCIONES TEST CHI-CUADRADO (Reutilizadas del inciso c)
# ---------------------------------------------------------
def crear_intervalos(distro, params):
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

    N = np.zeros(len(a))

    for i in range(len(datos)):
        for j in range(len(a)):
            if(datos[i] >= a[j][0] and datos[i] < a[j][1]):
                N[j] += 1
                break

    return N

def calcular_T(N):
    T = 0
    n = np.sum(N)
    p_i = 0.05

    for i in range(len(N)):
        T += np.square(N[i] - n*p_i)/(n*p_i)

    return T

def calcular_pvalue_chi(T, k, m):
    pvalue = 1 - st.chi2.cdf(T, k - m - 1)

    return pvalue

def evaluar_ajustes_distribucion(datos, nombre_columna):
    print(f"\n{'='*75}")
    print(f"TESTS ESTADÍSTICOS PARA: {nombre_columna.replace('_', ' ').upper()}")
    print(f"{'='*75}")
    
    # Diccionario con las distribuciones candidatas a evaluar
    distribuciones = {
        'Lognormal': st.lognorm,
        'Gamma': st.gamma
    }
    
    # Filtramos valores cero o negativos, ya que Lognormal, Gamma y Exponencial 
    # suelen dar errores matemáticos si se intentan ajustar con ellos.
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
        
        # Guía rápida para el usuario en consola
        if ks_pvalue > 0.05 and chi2_pvalue > 0.05:
            print("    [✓] Buen ajuste: El p-value es mayor a 0.05. No se rechaza la distribución.")
        else:
            print("    [X] Mal ajuste: El p-value es menor a 0.05. Se rechaza la distribución.")


# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL: DISEÑO MODULAR
# ---------------------------------------------------------
if __name__ == "__main__":
    archivo_csv = 'datos_petrolera.csv'
    
    columnas_de_interes = [ 
        'tiempo_atencion',  
        'cantidad_barriles_solicitados'
    ]

    tipos_de_clientes = ["normal", "preferencial"]

    # Banderas lógicas para ejecutar los distintos análisis de la Pregunta 3d
    parte_a = True # Extrae estadísticas básicas separadas por cliente
    parte_b = True # Ejecuta el Test Kruskal-Wallis comparativo
    parte_c = True # Realiza el ajuste de distribuciones a la variable segmentada
   
    if parte_a:
        for tipo in tipos_de_clientes:
            print(f"\n" + "-"*50)
            print(f"Tipo de cliente: {tipo}")
            print("-"*50)

            try:
                for col in columnas_de_interes:
                    print(f"\n" + "="*50)
                    print(f"Procesando: {col}")
                    print("="*50)
                    datos_extraidos = cargar_datos_tipo_cliente(archivo_csv, col, tipo)
                    mostrar_estadistica(datos_extraidos, col)
                    mostrar_grafico(datos_extraidos, col, tipo)

            except KeyError as e:
                print(f"Error: Faltan columnas necesarias en el archivo para procesar '{col}'. Detalle: {e}")
            except Exception as e:
                print(f"Ocurrió un error al procesar '{col}': {e}")
    
    # ---------------------------------------------------------
    # TEST DE KRUSKAL-WALLIS (Multi-sample rank test)
    # ---------------------------------------------------------
    if parte_b:
        print("\n" + "*"*50)
        print("ANÁLISIS COMPARATIVO (Kruskal-Wallis y Gráficos)")
        print("*"*50)
        
        for col in columnas_de_interes:
            print(f"\nRealizando comparación para: {col}")
            
            # Cargar los datos específicos para cada tipo
            try:
                datos_normal = cargar_datos_tipo_cliente(archivo_csv, col, "normal")
                datos_pref = cargar_datos_tipo_cliente(archivo_csv, col, "preferencial")
                
                # Mostrar el gráfico comparativo (Azul y Rojo)
                mostrar_histograma_comparativo(datos_normal, datos_pref, col)
                
                # st.kruskal evalúa H0: Las muestras provienen de la misma distribución.
                # Al ser no-paramétrico, es ideal aquí porque ya sabemos (del inciso C) 
                # que la población general no se ajusta perfectamente a una Normal clásica.
                stat, p_value = st.kruskal(datos_normal, datos_pref)
                
                print(f"Estadístico H: {stat:.4f}")
                print(f"Valor p (p-value): {p_value:.4e}")
                
                alpha = 0.05 
                # Si el p-value es muy pequeño (como en tiempo_atencion), la separación de
                # la población es imperativa para tener inputs válidos en una simulación.
                if p_value < alpha:
                    print(f"Conclusión: Se RECHAZA la hipótesis nula (p-value < {alpha}).")
                    print("-> Las distribuciones son SIGNIFICATIVAMENTE DISTINTAS.")
                else:
                    print(f"Conclusión: NO se rechaza la hipótesis nula (p-value >= {alpha}).")
                    print("-> No hay evidencia suficiente para afirmar que las distribuciones sean distintas.")
                    
            except Exception as e:
                print(f"Ocurrió un error al procesar la comparación de '{col}': {e}")

    # ---------------------------------------------------------
    # RE-EVALUACIÓN DE BONDAD DE AJUSTE (Variables Segmentadas)
    # ---------------------------------------------------------
    if parte_c:
        # Se evalúa únicamente el tiempo de atención ya que Kruskal-Wallis demostró
        # que era la única variable que distribuía distinto según el tipo de cliente.
        columna_de_interes = 'tiempo_atencion'
        print(f"\n" + "="*50)
        print(f"Procesando: {columna_de_interes}")
        print("="*50)
        
        try:
            datos_normal = cargar_datos_tipo_cliente(archivo_csv, columna_de_interes, "normal")
            datos_prefer = cargar_datos_tipo_cliente(archivo_csv, columna_de_interes, "preferencial")
            print(f"\n" + "="*50)
            print("\nSubconjuto de clientes tipo normal")
            print("="*50)
            evaluar_ajustes_distribucion(datos_normal, columna_de_interes)
            print(f"\n" + "="*50)
            print("\nSubconjuto de clientes tipo preferencial")
            print("="*50)
            evaluar_ajustes_distribucion(datos_prefer, columna_de_interes)
            
        except KeyError as e:
            print(f"Error: Faltan columnas necesarias en el archivo para procesar '{columna_de_interes}'. Detalle: {e}")
        except Exception as e:
            print(f"Ocurrió un error al procesar '{columna_de_interes}': {e}")