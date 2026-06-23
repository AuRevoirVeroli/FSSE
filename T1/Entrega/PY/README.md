***
# Tarea 1 - Fundamentos de Simulación (ICS2133)

* **Estudiante:** Oliver Marcelo Duarte López 
* **Curso:** Fundamentos de Simulación de Sistemas Estocásticos (ICS2133) 
* **Semestre:** 2026-1 

Este directorio contiene los códigos fuente en Python desarrollados para la resolución de la Tarea 1. Los scripts abarcan la generación de variables aleatorias, simulación de Procesos de Poisson no homogéneos y análisis de bondad de ajuste con datos estadísticos.

## ⚙️ Requisitos Previos 
Para ejecutar los scripts correctamente, asegúrese de tener instalado Python 3.x y las siguientes librerías:
* `numpy` 
* `scipy` 
* `matplotlib` 
* `pandas` 
* `sympy` 

Puede instalar las dependencias necesarias ejecutando el siguiente comando en su terminal:

```bash
pip install numpy scipy matplotlib pandas sympy
```

## 📂 Configuración del Entorno y Ejecución (¡IMPORTANTE!) 

* **Directorio de trabajo:** Todos los archivos `.py` deben ser ejecutados **estrictamente desde el mismo directorio** en el que se encuentran ubicados.
* **Base de Datos (Pregunta 3):** Para que los códigos correspondientes a la Pregunta 3 (`pregunta3_a.py`, `pregunta3_c.py` y `pregunta3_d.py`) se ejecuten correctamente, es **obligatorio** que el archivo de datos `datos_petrolera.csv` se encuentre guardado en la misma carpeta que los scripts. De lo contrario, los programas arrojarán un error de lectura (`FileNotFoundError`).

Para correr cualquier archivo, abra su terminal, navegue hasta el directorio de la tarea y utilice el comando:

```bash
python nombre_del_archivo.py
```

## 🚀 Descripción de los Archivos 

### Pregunta 1: Generación de Variables Aleatorias 
Simulación de una variable aleatoria de densidad mixta (Log-Normal y Gamma) mediante los métodos de Composición, Aceptación/Rechazo y Transformada Inversa[cite: 23].

* **`pregunta1_b.py`** 
    * **Descripción:** Simula 10.000 instancias de la variable aleatoria combinada.
    * **Salida:** Despliega un histograma con la muestra obtenida, superponiendo la función de densidad teórica esperada.
* **`pregunta1_c.py`** 
    * **Descripción:** Ejecuta los tests de bondad de ajuste Chi-Cuadrado y Kolmogorov-Smirnov sobre los datos simulados.
    * **Salida:** Imprime en consola los estadísticos calculados, genera el código LaTeX de la tabla de frecuencias y muestra los p-valores para determinar si la muestra proviene de la distribución teórica.

### Pregunta 2: Simulación de un Proceso de Poisson No Homogéneo 
Aplicación del algoritmo de *Thinning* para simular las llegadas de clientes a un establecimiento comercial con una tasa de llegada dinámica $\lambda(t)$.

* **`pregunta2_a.py`** 
    * **Descripción:** Calcula y define de forma analítica los intervalos óptimos para aplicar el algoritmo de Thinning, asegurando que la probabilidad de rechazo no supere el 30%.
    * **Salida:** Genera un gráfico comparativo entre la función de tasa de llegada teórica y la tasa máxima escalonada propuesta por intervalos. Imprime los tramos en consola.
* **`pregunta2_b.py`** 
    * **Descripción:** Ejecuta la simulación de llegadas de clientes para 10.000 días de operación utilizando los intervalos calculados previamente.
    * **Salida:** Genera un histograma con la tasa de llegada promedio simulada y la superpone con la función teórica de la tasa de llegadas.

### Pregunta 3: Análisis de Datos Históricos (Empresa Petrolera) 
Análisis estadístico y ajuste de distribuciones utilizando datos empíricos. *(Recordatorio: Requiere `datos_petrolera.csv` en la misma carpeta)*.

* **`pregunta3_a.py`** 
    * **Descripción:** Realiza el análisis descriptivo inicial de los tiempos entre llegadas, tiempos de atención, cantidades solicitadas y tipos de clientes.
    * **Salida:** Imprime las métricas (media, varianza, desviación estándar) en consola y despliega secuencialmente los histogramas asociados a cada variable.
* **`pregunta3_c.py`** 
    * **Descripción:** Ajusta distribuciones teóricas (Exponencial, Normal, Log-Normal, Gamma) a los datos y ejecuta tests de bondad de ajuste (K-S y Chi-Cuadrado).
    * **Salida:** Imprime en consola los estadísticos y p-valores resultantes para cada distribución candidata, indicando de forma guiada si se rechaza o es un buen ajuste.
* **`pregunta3_d.py`** 
    * **Descripción:** Separa los datos empíricos según el tipo de cliente (Normal vs. Preferencial), realiza la prueba estadística no paramétrica de Kruskal-Wallis y ajusta distribuciones diferenciadas para el tiempo de atención.
    * **Salida:** Imprime los resultados del análisis comparativo (estadístico H y valor-p), evalúa el ajuste de distribuciones por subconjunto y genera histogramas comparativos para las variables estudiadas.