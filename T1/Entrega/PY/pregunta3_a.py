import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# EXTRACCIÓN Y TRANSFORMACIÓN DE DATOS TEMPORALES
# ---------------------------------------------------------
def tiempo_atencion(df, columna_fecha_inicio, columna_fecha_fin):
    """
    Calcula el tiempo de servicio (atención) de cada cliente.
    """
    # Convertir ambas columnas a formato de fecha
    df[columna_fecha_inicio] = pd.to_datetime(df[columna_fecha_inicio])
    df[columna_fecha_fin] = pd.to_datetime(df[columna_fecha_fin])
    
    # Restar la fecha de fin menos la fecha de inicio
    # Extraer los segundos totales y dividir entre 60 para tener minutos
    duracion_atencion = (df[columna_fecha_fin] - df[columna_fecha_inicio]).dt.total_seconds() / 60.0
    
    # .dropna() elimina cualquier fila que haya quedado sin datos (NaN) por errores en el CSV
    datos = duracion_atencion.dropna().values

    return datos

def tiempo_entre_llegadas(df, columna_fechas):
    """
    Calcula los tiempos entre llegadas (inter-arrival times) para validar si 
    las llegadas siguen un Proceso de Poisson.
    """
    # Convertir la columna a formato de fecha y hora de pandas
    df[columna_fechas] = pd.to_datetime(df[columna_fechas])
    
    # Ordenar cronológicamente por seguridad
    df = df.sort_values(by=columna_fechas)
    
    # Calcular la diferencia entre filas contiguas (.diff())
    # Convertir a un número (ej. total de minutos) para poder graficar y promediar
    tiempos_diff = df[columna_fechas].diff().dt.total_seconds() / 60.0 
    
    # Extraer los datos, eliminando el primer valor que siempre será NaN (la primera llegada no tiene previa)
    datos = tiempos_diff.dropna().values

    return datos

# ---------------------------------------------------------
# CARGA Y DESPACHO DE DATOS
# ---------------------------------------------------------
def cargar_datos(archivo, columna):
    """
    Actúa como un despachador (dispatcher) que aplica transformaciones especiales 
    solo cuando se requiere calcular tiempos, o devuelve la columna cruda en caso contrario.
    """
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

def obtener_unidad(columna):
    """Función auxiliar para etiquetar correctamente las salidas y gráficos."""
    if columna == 'tiempo_entre_llegadas':
        return 'minutos'
    elif columna == 'cantidad_barriles_solicitados':
        return 'barriles'
    elif columna == 'tiempo_atencion':
        return 'minutos'
    else:
        return ''

# ---------------------------------------------------------
# ANÁLISIS ESTADÍSTICO EXPLORATORIO
# ---------------------------------------------------------
def mostrar_estadistica(datos, columna):
    """
    Calcula estadísticos descriptivos diferenciando entre variables categóricas y numéricas.
    """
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
# VISUALIZACIÓN
# ---------------------------------------------------------
def mostrar_grafico(datos, columna):
    plt.figure(figsize=(10, 6))
    
    if columna == 'tipo_cliente':
        # Gráfico de barras para texto
        conteo = pd.Series(datos).value_counts()
        colores = ['#4C72B0', '#55A868'] # Azul y verde para diferenciar
        
        plt.bar(conteo.index, conteo.values, color=colores, edgecolor='black')
        plt.title(f'Distribución de {columna.replace("_", " ").title()}', fontsize=14)
        plt.xlabel('Categoría', fontsize=12)
        plt.ylabel('Cantidad de Clientes', fontsize=12)
        
    else:
        # Histograma para números
        unidad = obtener_unidad(columna)
        plt.hist(datos, bins=20, color='skyblue', edgecolor='black')
        plt.title(f'Histograma de {columna.replace("_", " ").title()}', fontsize=14)
        plt.xlabel(f'{columna.replace("_", " ").title()} ({unidad})', fontsize=12)
        plt.ylabel('Frecuencia', fontsize=12)
    
    plt.grid(axis='y', alpha=0.75)
    plt.show()


# ---------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------
if __name__ == "__main__":
    archivo_csv = 'datos_petrolera.csv'
    
    columnas_de_interes = [
        'tiempo_entre_llegadas', 
        'tiempo_atencion', 
        'tipo_cliente', 
        'cantidad_barriles_solicitados'
    ]

    for col in columnas_de_interes:
        print(f"\n" + "="*50)
        print(f"Procesando: {col}")
        print("="*50)
        
        # Bloque try-except para manejo seguro de errores en caso de que el CSV esté corrupto o falten columnas
        try:
            datos_extraidos = cargar_datos(archivo_csv, col)
            mostrar_estadistica(datos_extraidos, col)
            mostrar_grafico(datos_extraidos, col)
            
        except KeyError as e:
            print(f"Error: Faltan columnas necesarias en el archivo para procesar '{col}'. Detalle: {e}")
        except Exception as e:
            print(f"Ocurrió un error al procesar '{col}': {e}")