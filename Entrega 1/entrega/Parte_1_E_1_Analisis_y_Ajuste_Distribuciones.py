from pathlib import Path
import warnings
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import beta as beta_dist, binom, expon, gamma, geom, nbinom, norm, poisson, weibull_min, lognorm, uniform
from scipy.stats import chi2, kruskal
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

'''ANÁLISIS DE VARIABLES ALEATORIAS - PARTE 1 ENTREGA 1 PROYECTO SEMESTRAL
CÓDIGO REALIZADO POR DIEGO BUSTOS LAGOS'''


''' NOTAS: Funcionamiento del código (basado en tarea 1)
PROCEDIMEINTOS A REALIZAR:
1. Extraer datos de archivos
2. Calcular estadísticas descriptivas (media, varianza, mediana) para cada variable 
3. Generar Histogramas.
4. Imprimir resultados procedimientos 1 - 3 para evaluación visual. Plantear tesis de distribución de cada variable.
5. Fit de distribuciones candidatas (EMV) (notar que se realiza con parámetros desconocidos, por lo que se deben estimar a partir de los datos)
6. Realización de Test Chi cuadrado y Kolmogorov-Smirnov para evaluar ajuste a distribuciones teóricas 
7. Ejecución de Codigo para estudio de variables. Posterior al análisis, se presenta grafica para visualizar mejor datos y ajuste a distribuciones teóricas.

¿Cómo ejecutar el código?
En la parte final del presente documento se presenta la ejecución del procedimiento 4 (síntesis de pasos anteriores) junto con la realización de tests y la
posterior gráfica de datos + ajuste a distribucion teórica para cada variable. 
Si es que los ayudantes desean comprobar los resultados mostrados en el informe, deben "descomentar" las líneas relativas al procedimeinto 4 y el/los tests
de interés y ejecutar el código.
Adicionalmente, se asume que la carpeta DatosInput se encuentra en la misma ubicación que el presente archivo (sin otra carpeta dentro del mismo nombre),
y que contiene los archivos CSV con los datos a analizar.

PD: En su momento se trabajo en dos computadores, para trabajar de manera simultanea con compañeros, las variables se ejecutaron en un orden inverso al 
propuesto en el enunciado.
'''

''' PROCEDIMEINTO 1: EXTRAER DATOS DE ARCHIVOS '''
# Cargar datos desde archivos CSV. Función hecha para  manejo de CSV con o sin encabezados 
def cargar_datos(nombre_csv: str) -> pd.DataFrame: # carga del archivo CSV 
	
	ruta_base = Path(__file__).resolve().parent #permite obtener ruta del archivo
	ruta_csv = ruta_base / "DatosInput" /  nombre_csv

	if not ruta_csv.exists():
		raise FileNotFoundError(f"No se encontró el archivo: {ruta_csv}")

	def es_numero(texto: str) -> bool:
		try:
			float(texto.strip())
			return True
		except ValueError:
			return False

	with open(ruta_csv, "r", encoding="utf-8") as archivo:
		primera_linea = ""
		for linea in archivo:
			linea = linea.strip()
			if linea:
				primera_linea = linea
				break

	if not primera_linea:
		return pd.DataFrame()

	# Detecta separador principal entre coma, punto y coma o tab.
	separador = max([",", ";", "\t"], key=primera_linea.count)
	campos = [campo.strip() for campo in primera_linea.split(separador)]
	headers_presentes = not all(es_numero(campo) for campo in campos)

	if headers_presentes:
		return pd.read_csv(ruta_csv, sep=separador, encoding="utf-8")

	df = pd.read_csv(ruta_csv, sep=separador, header=None, encoding="utf-8")
	df.columns = [f"col_{i + 1}" for i in range(df.shape[1])]
	return df

''' PROCEDIMEINTO 2: CALCULAR ESTADÍSTICAS DESCRIPTIVAS Y GENERAR HISTOGRAMAS '''
def imprimir_estadisticas(datos_csv: pd.Series, nombre_csv: str):
    print(f"=== Estadisticas descriptivas: {nombre_csv}===")
    if "registro" not in nombre_csv.lower():  # Si no es el archivo de registros, se asume que es numérico
        serie = datos_csv.iloc[:, 0] if isinstance(datos_csv, pd.DataFrame) else datos_csv
        print(
            f"Media={serie.mean():.4f}, "
            f"varianza={serie.var():.4f}, "
            f"Mediana = {serie.median():.4f}, "
            f"Tau = {serie.var()/serie.mean():.4f}, "
            f"Coeficiente de variación = {(serie.std()/serie.mean()):.4f} "
        )
    else:  # Sí es el archivo de registros
        print(f"\n=== Estadísticas por día: {nombre_csv} ===\n")
        # Agrupar por día y calcular estadísticas
        estadisticas_por_dia = datos_csv.groupby("Dia")["Minuto_Llegada"].agg([
            ("Media", "mean"),
            ("Varianza", "var"),
            ("Mediana", "median"),
            ("Tau", lambda x: x.var() / x.mean()),
            ("Coeficiente de variación", lambda x: x.std() / x.mean()),
            ("Cantidad_Llegadas", "count")
            
        ]).round(4)
        print(estadisticas_por_dia)

        print(f"\n=== Estadísticas globales ===")
        print(
            f"Media global={datos_csv['Minuto_Llegada'].mean():.4f}, "
            f"Varianza global={datos_csv['Minuto_Llegada'].var():.4f}, "
            f"Mediana global={datos_csv['Minuto_Llegada'].median():.4f}, "
            f"Tau = {(datos_csv['Minuto_Llegada'].var() / datos_csv['Minuto_Llegada'].mean()):.4f}, "
            f"Coeficiente de variación global = {(datos_csv['Minuto_Llegada'].std() / datos_csv['Minuto_Llegada'].mean()):.4f}, "
            f"Total llegadas={len(datos_csv)}"
        )

''' PROCEDIMEINTO 3: GENERAR HISTOGRAMAS '''
def graficar_histogramas(datos_csv: pd.Series, nombre_csv: str):
    plt.figure(figsize=(10, 6))
    plt.hist(datos_csv, bins=50, edgecolor="black")
    plt.title(f"Histograma de {nombre_csv}")
    plt.xlabel("Valor")
    plt.ylabel("Frecuencia")
    plt.grid(axis="y", alpha=0.75)
    plt.show()
    # plt.show(block=False)
    # plt.pause(0.001)

''' PROCEDIMEINTO 4: IMPRIMIR RESULTADOS PROCEDIMIENTOS 1 - 3 PARA EVALUACIÓN VISUAL '''
def procedimiento_4(nombre_csv: str):
	datos_csv = cargar_datos(nombre_csv)
	imprimir_estadisticas(datos_csv, nombre_csv)
	graficar_histogramas(datos_csv, nombre_csv)
	
''' PROCEDIMEINTO 5: FIT DE DISTRIBUCIONES CANDIDATAS -> ESTIMACIONES DE EMV ''' #distribuciones extraídas de Formulario EYP 2024-2

#Estimación de EMV para distribución Binomial -> Casella, G., & Berger, R. L. (2002). Statistical Inference (2nd ed., p. 315). Duxbury Thomson Learning. https://pages.stat.wisc.edu/~shao/stat610/Casella_Berger_Statistical_Inference.pdf
def estimar_binomial(datos_csv: pd.Series, n_max: int | None = None) -> tuple:
    """EMV conjunto para Binomial con n desconocido: retorna (n_hat, p_hat)."""
    datos = np.asarray(datos_csv, dtype=float)    #DEBEN SER ENTEROS PARA REALIZAR TEST
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    if datos.size == 0:
        raise ValueError("No hay datos validos para estimar Binomial.")

    x = np.round(datos).astype(int)
    n_min = max(1, int(np.max(x)))

    if n_max is None:
        media = float(np.mean(x))
        var = float(np.var(x, ddof=0))
        if 0 < var < media:
            # Semilla por momentos: n ~= mu^2/(mu-var) y se busca en un rango amplio.
            n_mm = int(np.ceil((media ** 2) / max(media - var, 1e-12)))
            n_max = max(n_min, n_mm + max(10, int(0.2 * n_mm)))
        else:
            # Si no hay soporte por momentos (p.ej., sobre-dispersión), usar rango conservador.
            n_max = max(n_min + 50, int(np.ceil(2 * n_min)))
    else:
        n_max = max(int(n_max), n_min)

    step = max(25, int(0.25 * n_max))
    n_cap = max(n_max + 5 * step, n_min + 500)
    while True:
        best_ll, best_n, best_p = -np.inf, n_min, float(np.mean(x) / n_min)
        for n in range(n_min, n_max + 1):
            p = float(np.clip(np.mean(x) / n, 1e-12, 1 - 1e-12)) # recorta (p) para que nunca sea exactamente 0 ni exactamente 1
            ll = float(np.sum(binom.logpmf(x, n, p)))
            if ll > best_ll:
                best_ll, best_n, best_p = ll, n, p
        if best_n <= n_max - 3 or n_max >= n_cap:
            break
        n_max = min(n_cap, n_max + step)

    return int(best_n), float(best_p)

#Estimación de EMV para distribución Geométrica     
def estimar_geometrica(datos_csv: pd.Series) -> float: #DEBEN SER ENTEROS PARA REALIZAR TEST
    """Ajusta una Geométrica por EMV usando fit y retorna p.

    Convención: datos en {0,1,2,...} (fracasos antes del primer éxito).
    SciPy `geom` usa {1,2,3,...}, por eso se ajusta sobre (datos + 1).
    """
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    x = np.round(datos).astype(int)
    if np.any(x < 0):
        raise ValueError("La Geometrica requiere datos no negativos.")
    # EMV para X~Geom(p) en {0,1,2,...}: p_hat = 1/(mean(X)+1)
    p_hat = 1.0 / (float(np.mean(x)) + 1.0)
    return float(np.clip(p_hat, 1e-12, 1 - 1e-12))

#Estimación de EMV para distribución Binomial Negativa    #CON FIT
def estimar_binomial_negativa(datos_csv: pd.Series) -> tuple:    
    """EMV para Binomial Negativa y retorna (r, p)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    if datos.size == 0:
        raise ValueError("No hay datos validos para estimar Binomial Negativa.")
    x = np.round(datos).astype(int)
    if np.any(x < 0):
        raise ValueError("La Binomial Negativa requiere datos no negativos.")
    media = float(np.mean(x))
    if media <= 0:
        return 1.0, 1 - 1e-12

    n_obs = x.size
    sum_x = float(np.sum(x))
    var = float(np.var(x, ddof=0))
    r_mm = (media ** 2) / max(var - media, 1e-12)
    r_hi = max(1e3, 100.0 * r_mm) if var > media else 1e8

    def neg_loglik_profile(log_r: float) -> float:
        r = float(np.exp(log_r))
        p = r / (r + media)
        ll = np.sum(gammaln(x + r) - gammaln(r) - gammaln(x + 1))
        ll += n_obs * r * np.log(p) + sum_x * np.log1p(-p)
        return float(-ll)

    res = minimize_scalar(
        neg_loglik_profile,
        bounds=(np.log(1e-8), np.log(r_hi)),
        method="bounded",
    )
    r_hat = float(np.exp(res.x)) if res.success else float(max(r_mm, 1e-8))
    p_hat = r_hat / (r_hat + media)
    return float(max(r_hat, 1e-8)), float(np.clip(p_hat, 1e-12, 1 - 1e-12))

#Estimación de EMV para distribución Poisson #https://www.uv.es/ceaces/tex1t/4%20estimacion/emvpoiss.htm
def estimar_poisson(datos_csv: pd.Series) -> float:
    """Ajusta una Poisson por EMV y retorna lambda."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    lambda_hat = np.mean(datos) # lambda se estima como la media de los datos
    return float(lambda_hat)



#Estimación de EMV para distribución Exponencial #CON FIT
def estimar_exponencial(datos_csv: pd.Series) -> float:
	"""Ajusta una Exponencial por EMV y retorna lambda = 1/scale."""
	datos = np.asarray(datos_csv, dtype=float)
	datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
	loc, scale = expon.fit(datos, loc=0)
	lambda_hat = 1.0 / scale
	return float(lambda_hat)

#Estimación de EMV para distribución Gamma #CON FIT
def estimar_gamma(datos_csv: pd.Series) -> tuple:
    """Ajusta una Gamma por EMV y retorna (alpha, beta) = (shape, scale)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    alpha_hat, loc, beta_hat = gamma.fit(datos, loc=0)
    return float(alpha_hat), float(beta_hat)

#Estimación de EMV para distribución Normal #CON FIT
def estimar_normal(datos_csv: pd.Series) -> tuple:
    """Ajusta una Normal por EMV y retorna (mu, sigma)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    mu_hat, sigma_hat = norm.fit(datos)
    return float(mu_hat), float(sigma_hat)  

#Estimación de EMV para distribución LogNormal #CON FIT
def estimar_lognormal(datos_csv: pd.Series) -> tuple:
    """Ajusta una LogNormal por EMV y retorna (mu, sigma) de la variable logarítmica."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    log_datos = np.log(datos[datos > 0]) # Solo valores positivos para LogNormal
    mu_hat, sigma_hat = norm.fit(log_datos)
    return float(mu_hat), float(sigma_hat)

#Estimación de EMV para distribución Uniforme 
def estimar_uniforme(datos_csv: pd.Series) -> tuple:
    """Ajusta una Uniforme por EMV y retorna (a, b)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    a_hat = np.min(datos) # a se estima como el mínimo observado
    b_hat = np.max(datos) # b se estima como el máximo observado
    return float(a_hat), float(b_hat)

#Estimación de EMV para distribución Beta en soporte [a, b] #CON FIT
def estimar_beta(datos_csv: pd.Series, a: float | None = None, b: float | None = None) -> tuple:
    """Ajusta una Beta por EMV con fit y retorna (alpha, beta, a, b)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[np.isfinite(datos)]  # Eliminar NaN e infinitos si existen
    if datos.size == 0:
        raise ValueError("No hay datos validos para estimar Beta.")

    eps = 1e-10

    # Si no se entrega soporte, se fija al rango observado (version mas estable que ajustar loc/scale libres).
    if a is None:
        a = float(np.min(datos))
    if b is None:
        b = float(np.max(datos))

    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        raise ValueError("Soporte invalido para Beta: se requiere a y b finitos con b > a.")

    ancho = b - a
    datos_fit = np.clip(datos, a + eps * ancho, b - eps * ancho)
    datos_esc = (datos_fit - a) / ancho

    # Inicializacion por metodo de momentos sobre datos escalados a (0,1).
    m = float(np.mean(datos_esc))
    v = float(np.var(datos_esc, ddof=0))
    m = float(np.clip(m, 1e-6, 1 - 1e-6))

    if v <= 1e-12 or not np.isfinite(v):
        alpha_mm = 1.0
        beta_mm = 1.0
    else:
        t = m * (1 - m) / v - 1.0
        if not np.isfinite(t) or t <= 0:
            alpha_mm = 1.0
            beta_mm = 1.0
        else:
            alpha_mm = max(m * t, 1e-6)
            beta_mm = max((1 - m) * t, 1e-6)

    # Refinamiento por EMV con loc/scale fijos para evitar inestabilidades numericas.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            alpha_hat, beta_hat, _, _ = beta_dist.fit(
                datos_fit,
                alpha_mm,
                beta_mm,
                floc=a,
                fscale=ancho,
            )
        if np.isfinite(alpha_hat) and np.isfinite(beta_hat) and alpha_hat > 0 and beta_hat > 0:
            return float(alpha_hat), float(beta_hat), float(a), float(b)
    except Exception:
        pass

    # Fallback robusto si el fit falla: retornar estimadores de momentos validos.
    return float(alpha_mm), float(beta_mm), float(a), float(b)

#Estimación de EMV para distribución Weibull #CON FIT
def estimar_weibull(datos_csv: pd.Series) -> tuple:
    """Ajusta una Weibull por EMV y retorna (k, lambda)."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    k_hat, loc, lambda_hat = weibull_min.fit(datos, loc=0)
    return float(k_hat), float(lambda_hat)


''' PROCEDIMIENTO 6: TEST CHI CUADRADO '''

#CONSTRUCCIÓN DE INTERVALOS POR PERCENTILES PARA TEST CHI CUADRADO

def construir_intervalos_percentiles(datos_csv: pd.Series, paso_percentil: int = 5) -> tuple:
    """Construye subintervalos [a_i, b_i) usando percentiles cada `paso_percentil`."""
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)]

    percentiles = np.arange(0, 101, paso_percentil)
    bordes = np.percentile(datos, percentiles)
    bordes = np.unique(bordes)  # Evita intervalos de ancho 0 por empates.

    # if bordes.size < 2:
    #     raise ValueError("No se pudieron formar intervalos: demasiados valores repetidos.")

    bordes[-1] = np.nextafter(bordes[-1], np.inf)  # Incluye el maximo observado.
    intervalos = [[bordes[i], bordes[i + 1]] for i in range(len(bordes) - 1)]
    return percentiles, bordes, intervalos


''' Test Chi cuadrado para evaluar ajuste a distribuciones teóricas'''

def test_chi_cuadrado(datos_csv: pd.Series, dist_name: str) -> tuple:
    """Realiza el test Chi cuadrado para evaluar ajuste a una distribución teórica.

    Retorna (chi2_stat, p_value).
    """
    if isinstance(datos_csv, str):
        datos_csv = cargar_datos(datos_csv)

    datos_serie = datos_csv.iloc[:, 0] if isinstance(datos_csv, pd.DataFrame) else datos_csv

    datos = np.asarray(datos_serie, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    n = len(datos)
    dist_discretas = {"binomial", "geometrica", "binomial_negativa", "poisson"}

    # PASO 1.1: Conteo observado por intervalo (discreto o continuo).
    if dist_name.lower() in dist_discretas:
        x_int = np.round(datos).astype(int)
        k_min, k_max = int(np.min(x_int)), int(np.max(x_int))
        valores = np.arange(k_min, k_max + 1)
        intervalos = [[k - 0.5, k + 0.5] for k in valores]
        observados = np.array([np.sum(x_int == k) for k in valores], dtype=float)
    else:
        _, _, intervalos = construir_intervalos_percentiles(datos, paso_percentil=5)  #Sólo nos interesan los intervalos
        observados = np.array([
            np.sum((datos >= inf) & (datos < sup))
            for inf, sup in intervalos
        ], dtype=float)

    # PASO 1.2: N_j corresponde al conteo observado por intervalo.
    N = observados.copy()

    # PASO 2: Cálculo de probabilidades teóricas con F y parametros estimados, por cada intervalo.
    probabilidades = np.zeros(len(intervalos), dtype=float)
    
    
    if dist_name.lower() == "binomial":
        params = estimar_binomial(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        n_param, p_param = params
        cdf_func = lambda x: binom.cdf(x, n_param, p_param)
    elif dist_name.lower() == "geometrica":
        params = estimar_geometrica(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        p_param = params
        cdf_func = lambda x: geom.cdf(x + 1, p_param)  # Ajuste por convención de geom
    elif dist_name.lower() == "binomial_negativa":
        params = estimar_binomial_negativa(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        r_param, p_param = params
        cdf_func = lambda x: nbinom.cdf(x, r_param, p_param)
    elif dist_name.lower() == "poisson":
        params = estimar_poisson(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        lambda_param = params
        cdf_func = lambda x: poisson.cdf(x, lambda_param)
    elif dist_name.lower() == "exponencial":
        params = estimar_exponencial(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        lambda_param = params
        cdf_func = lambda x: expon.cdf(x, scale=1/lambda_param)
    elif dist_name.lower() == "gamma":
        params = estimar_gamma(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        alpha_param, beta_param = params
        cdf_func = lambda x: gamma.cdf(x, alpha_param, scale=beta_param)
    elif dist_name.lower() == "normal":
        params = estimar_normal(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        mu_param, sigma_param = params
        cdf_func = lambda x: norm.cdf(x, mu_param, sigma_param)
    elif dist_name.lower() == "lognormal":
        params = estimar_lognormal(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        mu_param, sigma_param = params
        cdf_func = lambda x: lognorm.cdf(x, s=sigma_param, scale=np.exp(mu_param))
    elif dist_name.lower() == "uniforme":
        params = estimar_uniforme(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        a_param, b_param = params
        cdf_func = lambda x: uniform.cdf(x, loc=a_param, scale=b_param - a_param)
    elif dist_name.lower() == "beta":
        params = estimar_beta(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        alpha_param, beta_param, a_param, b_param = params
        cdf_func = lambda x: beta_dist.cdf(x, alpha_param, beta_param, loc=a_param, scale=b_param - a_param)
    elif dist_name.lower() == "weibull":
        params = estimar_weibull(datos_serie)  # Para asegurar que se han estimado los parámetros antes de construir la función CDF
        k_param, lambda_param = params
        cdf_func = lambda x: weibull_min.cdf(x, k_param, loc=0, scale=lambda_param)

    cantidad_parametros = len(params) if isinstance(params, tuple) else 1



    # Probabilidades teoricas por intervalo: p_j = F(b_j) - F(a_j)
    for j, (inf, sup) in enumerate(intervalos):
        probabilidades[j] = cdf_func(sup) - cdf_func(inf)

    probabilidades = np.clip(probabilidades, 0.0, None)
    suma_p = np.sum(probabilidades)

    # #Renormaliza por estabilidad numerica para que sumen 1 en los intervalos construidos.
    # probabilidades = probabilidades / suma_p

    esperados = n * probabilidades #frecuencias esperadas por intervalo

    # Regla usual del test: priorizar celdas con esperado >= 5.
    mascara_valida = esperados >= 5            #REGLA np_j > 5 para todo intervalo. Si no se cumple, se relaja a np_j = 0
    if int(np.sum(mascara_valida)) < (cantidad_parametros + 2):
        # Si quedan muy pocas celdas para gl = k - m - 1, vuelve al criterio mínimo > 0.
        mascara_valida = esperados > 0

    # esperados[mascara_valida] > 0 garantiza que solo se consideren intervalos con frecuencias esperadas positivas para el cálculo del estadístico chi-cuadrado.
    # esperados[mascara_valida] corresponde a np_j en PDF ANALISIS DE INPUTS, y N[mascara_valida] a N_j

    # NOTA: Si hacemos lo de esperados[mascara_valida], debe haber una correspondencia exacta entre los índices de N[mascara_valida] y esperados[mascara_valida]
    chi2_stat = np.sum(((N[mascara_valida] - esperados[mascara_valida]) ** 2) / esperados[mascara_valida])

    # Grados de libertad aproximados: k - m - 1
    k = int(np.sum(mascara_valida))
    m = cantidad_parametros
    gl = max(k - m - 1, 1)
    p_value = 1 - chi2.cdf(chi2_stat, df=gl)

    # return float(chi2_stat), float(p_value)
    
    print(f"Test Chi cuadrado para {dist_name} con parámetros {params}:")
    print(f"Chi2_stat: {chi2_stat:.4f}, p-value: {p_value:.4f}, grados de libertad: {gl}")
    print("-" * 50)


''' Test de Kolmogorov-Smirnov para evaluar ajuste a distribuciones teóricas'''

def test_kolmogorov_smirnov(datos_csv: pd.Series, dist_name: str) -> tuple:
    """Realiza el test de Kolmogorov-Smirnov para evaluar ajuste a una distribución teórica.

    Retorna (ks_stat, p_value).
    """
   
    if isinstance(datos_csv, str):
        datos_csv = cargar_datos(datos_csv)
    if isinstance(datos_csv, pd.DataFrame):
        datos_csv = datos_csv.iloc[:, 0]
    
    #PASO 1: CREACIÓN DE MUESTRA OCUPANDO PARÁMETROS ORIGINALES
    datos = np.asarray(datos_csv, dtype=float)
    datos = datos[~np.isnan(datos)] # Eliminar NaN si existen
    n = len(datos)
    # rng = np.random.default_rng(seed=2133)  # SEMILLA DEL CURSO :D

    def crear_muestra():
        if dist_name.lower() == "binomial":
            params = estimar_binomial(datos_csv)
            n_param, p_param = params
            muestra_teorica = binom.rvs(n_param, p_param, size=n, random_state=rng,)
        elif dist_name.lower() == "geometrica":
            params = estimar_geometrica(datos_csv)
            p_param = params
            muestra_teorica = geom.rvs(p_param, size=n, random_state=rng,) - 1  # Ajuste por convención de geom
        elif dist_name.lower() == "binomial_negativa":
            params = estimar_binomial_negativa(datos_csv)
            r_param, p_param = params
            muestra_teorica = nbinom.rvs(r_param, p_param, size=n, random_state=rng,)
        elif dist_name.lower() == "poisson":
            params = estimar_poisson(datos_csv)
            lambda_param = params
            muestra_teorica = poisson.rvs(lambda_param, size=n, random_state=rng,)
        elif dist_name.lower() == "exponencial":
            params = estimar_exponencial(datos_csv)
            lambda_param = params
            muestra_teorica = expon.rvs(scale=1/lambda_param, size=n, random_state=rng,)
        elif dist_name.lower() == "gamma":
            params = estimar_gamma(datos_csv)
            alpha_param, beta_param = params
            muestra_teorica = gamma.rvs(alpha_param, scale=beta_param, size=n, random_state=rng,)
        elif dist_name.lower() == "normal":
            params = estimar_normal(datos_csv)
            mu_param, sigma_param = params
            muestra_teorica = norm.rvs(mu_param, sigma_param, size=n, random_state=rng,)
        elif dist_name.lower() == "lognormal":
            params = estimar_lognormal(datos_csv)
            mu_param, sigma_param = params
            muestra_teorica = lognorm.rvs(s=sigma_param, scale=np.exp(mu_param), size=n, random_state=rng,)
        elif dist_name.lower() == "uniforme":
            params = estimar_uniforme(datos_csv)
            a_param, b_param = params
            muestra_teorica = uniform.rvs(loc=a_param, scale=b_param - a_param, size=n, random_state=rng,)
        elif dist_name.lower() == "beta":
            params = estimar_beta(datos_csv)
            alpha_param, beta_param, a_param, b_param = params
            muestra_teorica = beta_dist.rvs(alpha_param, beta_param, loc=a_param, scale=b_param - a_param, size=n, random_state=rng)
        
        elif dist_name.lower() == "weibull":
            params = estimar_weibull(datos_csv)
            k_param, lambda_param = params
            muestra_teorica = weibull_min.rvs(k_param, loc=0, scale=lambda_param, size=n, random_state=rng)

        return muestra_teorica, params
    #PASO 2: Re-estimación de Parámetros con la muestra teórica generada y Generar muestra con parámetros estimados
    def construir_cdf_estimada(muestra_teorica):
        if dist_name.lower() == "binomial":
            n_est, p_est = estimar_binomial(muestra_teorica)
            cdf_func = lambda x: binom.cdf(x, n_est, p_est) 
        elif dist_name.lower() == "geometrica":
            p_est = estimar_geometrica(muestra_teorica)
            cdf_func = lambda x: geom.cdf(x + 1, p_est)  # Ajuste por convención de geom  
        elif dist_name.lower() == "binomial_negativa":
            r_est, p_est = estimar_binomial_negativa(muestra_teorica)
            cdf_func = lambda x: nbinom.cdf(x, r_est, p_est)
        elif dist_name.lower() == "poisson":
            lambda_est = estimar_poisson(muestra_teorica)
            cdf_func = lambda x: poisson.cdf(x, lambda_est)
        elif dist_name.lower() == "exponencial":
            lambda_est = estimar_exponencial(muestra_teorica)
            cdf_func = lambda x: expon.cdf(x, scale=1/lambda_est)
        elif dist_name.lower() == "gamma":
            alpha_est, beta_est = estimar_gamma(muestra_teorica)
            cdf_func = lambda x: gamma.cdf(x, alpha_est, scale=beta_est)
        elif dist_name.lower() == "normal":
            mu_est, sigma_est = estimar_normal(muestra_teorica)
            cdf_func = lambda x: norm.cdf(x, mu_est, sigma_est)
        elif dist_name.lower() == "lognormal":
            mu_est, sigma_est = estimar_lognormal(muestra_teorica)
            cdf_func = lambda x: lognorm.cdf(x, s=sigma_est, scale=np.exp(mu_est))
        elif dist_name.lower() == "uniforme":
            a_est, b_est = estimar_uniforme(muestra_teorica)
            cdf_func = lambda x: uniform.cdf(x, loc=a_est, scale=b_est - a_est)
        elif dist_name.lower() == "beta":
            alpha_est, beta_est, a_est, b_est = estimar_beta(muestra_teorica)
            cdf_func = lambda x: beta_dist.cdf(x, alpha_est, beta_est, loc=a_est, scale=b_est - a_est)
        elif dist_name.lower() == "weibull":
            k_est, lambda_est = estimar_weibull(muestra_teorica)
            cdf_func = lambda x: weibull_min.cdf(x, k_est, loc=0, scale=lambda_est)
        return cdf_func
    
    #PASO 3: Cálculo del estadístico D+ y D- 
    def calcular_ks_stat(datos, cdf_func):
        datos_ordenados = np.sort(datos)
        i = np.arange(1, n + 1)  # Índices: 1, 2, ..., n
        # cdf_teorica = np.array([cdf_func(x) for x in datos_ordenados]) #lo cambiamos para ahorrar tiempo de ejcución
        cdf_teorica = cdf_func(datos_ordenados)  # Vectorizado: scipy CDF acepta arrays
        
        # D+ = max(i/n - F(x_i))  -> máxima distancia CDF empírica POR ENCIMA
        d_plus = np.max(i / n - cdf_teorica)
        
        # D- = max(F(x_i) - (i-1)/n)  -> máxima distancia CDF empírica POR DEBAJO
        d_minus = np.max(cdf_teorica - (i - 1) / n)
        
        # KS statistic = max(D+, D-)
        ks_stat = max(d_plus, d_minus)
        
        return ks_stat

    cdf_real_estimada = construir_cdf_estimada(datos)
    ks_stat_observada = calcular_ks_stat(datos, cdf_real_estimada)

    #PASO 4: Repetir pasos 1 - 3 m veces y contar veces que D_y >= d
    m = 500
    count_extremos = 0
    rng = np.random.default_rng(seed=2133)  # SEMILLA DEL CURSO :D
    for _ in range(m):
        muestra_teorica, params = crear_muestra() #PASO 1: CREACIÓN DE MUESTRA OCUPANDO PARÁMETROS ORIGINALES
        cdf_estimada = construir_cdf_estimada(muestra_teorica) #PASO 2: Re-estimación de Parámetros con la muestra teórica generada y Generar muestra con parámetros estimados
        ks_stat_teorica = calcular_ks_stat(muestra_teorica, cdf_estimada) #PASO 3: Cálculo del estadístico D+ y D- para la muestra teórica generada
        if ks_stat_teorica >= ks_stat_observada:
            count_extremos += 1

    p_value = count_extremos / m #Esta proporción corresponde a nuestro p-value
    # return float(ks_stat_observada), float(p_value)
    print(f"Test Kolmogorov-Smirnov para {dist_name} con parámetros {params}:")
    print(f"KS_stat: {ks_stat_observada:.4f}, p-value: {p_value:.4f} (m={m} simulaciones)")
    print("-" * 50)



''' HISTOGRAMAS DE DATOS + GRAFICA DISTRIBUCIÓN AJUSTADA '''

def graficar_histograma_y_distribucion_ajustada(
    nombre_csv: str,
    dist_name: str,
    params: tuple | float,
    bins: int = 50,
):
    """Grafica histograma de datos y superpone la distribución teórica ajustada.

    Args:
        nombre_csv: Nombre del archivo dentro de DatosInput.
        dist_name: Nombre de la distribución (ej: poisson, exponencial, gamma, ...).
        params: Parámetros de la distribución en el mismo orden usado en el código.
        bins: Cantidad de bins del histograma (solo para distribuciones continuas).
    """
    datos_csv = cargar_datos(nombre_csv)
    datos_serie = datos_csv.iloc[:, 0] if isinstance(datos_csv, pd.DataFrame) else datos_csv
    datos = np.asarray(datos_serie, dtype=float)
    datos = datos[np.isfinite(datos)]

    if datos.size == 0:
        raise ValueError("No hay datos validos para graficar.")

    dist = dist_name.lower().strip()
    discretas = {"binomial", "geometrica", "binomial_negativa", "poisson"}

    plt.figure(figsize=(10, 6))

    if dist in discretas:
        x_int = np.round(datos).astype(int)
        min_x, max_x = int(np.min(x_int)), int(np.max(x_int))
        valores = np.arange(min_x, max_x + 1)

        # Histograma discreto: un bin por entero observado.
        bins_discretos = np.arange(min_x - 0.5, max_x + 1.5, 1)
        plt.hist(x_int, bins=bins_discretos, edgecolor="black", alpha=0.6, label="Datos (histograma)")

        if dist == "binomial":
            n_param, p_param = params
            prob = binom.pmf(valores, n_param, p_param)
        elif dist == "geometrica":
            p_param = params[0] if isinstance(params, tuple) else params
            prob = geom.pmf(valores + 1, p_param)  # Convencion de SciPy: soporte en {1,2,...}
        elif dist == "binomial_negativa":
            r_param, p_param = params
            prob = nbinom.pmf(valores, r_param, p_param)
        else:  # poisson
            lambda_param = params[0] if isinstance(params, tuple) else params
            prob = poisson.pmf(valores, lambda_param)

        esperados = len(x_int) * prob
        plt.plot(valores, esperados, "o-", color="crimson", linewidth=2, label=f"Ajuste {dist_name}")
        plt.xlabel("Valor")
        plt.ylabel("Frecuencia")

    else:
        conteos, bordes, _ = plt.hist(
            datos,
            bins=bins,
            edgecolor="black",
            alpha=0.6,
            label="Datos (histograma)",
        )
        ancho_bin = bordes[1] - bordes[0] if len(bordes) > 1 else 1.0
        x_grid = np.linspace(np.min(datos), np.max(datos), 500)

        if dist == "exponencial":
            lambda_param = params[0] if isinstance(params, tuple) else params
            densidad = expon.pdf(x_grid, scale=1 / lambda_param)
        elif dist == "gamma":
            alpha_param, beta_param = params
            densidad = gamma.pdf(x_grid, alpha_param, scale=beta_param)
        elif dist == "normal":
            mu_param, sigma_param = params
            densidad = norm.pdf(x_grid, mu_param, sigma_param)
        elif dist == "lognormal":
            mu_param, sigma_param = params
            densidad = lognorm.pdf(x_grid, s=sigma_param, scale=np.exp(mu_param))
        elif dist == "uniforme":
            a_param, b_param = params
            densidad = uniform.pdf(x_grid, loc=a_param, scale=b_param - a_param)
        elif dist == "beta":
            alpha_param, beta_param, a_param, b_param = params
            densidad = beta_dist.pdf(x_grid, alpha_param, beta_param, loc=a_param, scale=b_param - a_param)
        elif dist == "weibull":
            k_param, lambda_param = params
            densidad = weibull_min.pdf(x_grid, k_param, loc=0, scale=lambda_param)
        else:
            raise ValueError(f"Distribucion no soportada: {dist_name}")

        # Escala PDF a frecuencias del histograma: n * ancho_bin * f(x).
        y_ajustada = len(datos) * ancho_bin * densidad
        plt.plot(x_grid, y_ajustada, color="crimson", linewidth=2.2, label=f"Ajuste {dist_name}")
        plt.xlabel("Valor")
        plt.ylabel("Frecuencia")

    plt.title(f"Histograma de {nombre_csv} + ajuste {dist_name}")
    plt.grid(axis="y", alpha=0.75)
    plt.legend()
    plt.show()

''' PROCEDIMEINTO 7: EJECUCIÓN DE CODIGO PARA ESTUDIO DE VARIABLES '''
# Nota para grupo: así como está el código podríamos evaluar todas las distribuciones para cada variable
# Con manejo de excepciones podríamos :D
# No lo haré para evitar evaluar distribuciones que claramente no aplican.

'''CANTIDAD PRODUCTOS REPONER (Q) -> Variable continua -> Distribuciones candidatas: Exponencial, Gamma, Normal, LogNormal, Uniforme, Beta, Weibull'''
# procedimiento_4("Cantidad_Productos_Reponer.csv")

# test_chi_cuadrado("Cantidad_Productos_Reponer.csv", "gamma")
# test_kolmogorov_smirnov("Cantidad_Productos_Reponer.csv", "gamma")
# test_chi_cuadrado("Cantidad_Productos_Reponer.csv", "lognormal")
# test_kolmogorov_smirnov("Cantidad_Productos_Reponer.csv", "lognormal")
# test_chi_cuadrado("Cantidad_Productos_Reponer.csv", "beta")
# test_kolmogorov_smirnov("Cantidad_Productos_Reponer.csv", "beta")
# test_chi_cuadrado("Cantidad_Productos_Reponer.csv", "weibull")
# test_kolmogorov_smirnov("Cantidad_Productos_Reponer.csv", "weibull")

# # Cantidad_productos_reponer
# params_weibull = estimar_weibull(cargar_datos("Cantidad_productos_reponer.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Cantidad_productos_reponer.csv", "weibull", params_weibull)



''' UTILIDADES DE CADA PRODUCTOR -> Variable continua -> Distribuciones candidatas: Exponencial, Gamma, Normal, LogNormal, Uniforme, Beta, Weibull'''

''' UTILIDAD PRODUCTOS ALMACEN'''
# procedimiento_4("Utilidades_productos_almacen.csv")

# test_chi_cuadrado("Utilidades_productos_almacen.csv", "uniforme")
# test_kolmogorov_smirnov("Utilidades_productos_almacen.csv", "uniforme")
# #por las dudas que deja el test KS probamos otras distribucioens
# test_chi_cuadrado("Utilidades_productos_almacen.csv", "gamma")
# test_kolmogorov_smirnov("Utilidades_productos_almacen.csv", "gamma")
# test_chi_cuadrado("Utilidades_productos_almacen.csv", "lognormal")
# test_kolmogorov_smirnov("Utilidades_productos_almacen.csv", "lognormal")
# test_chi_cuadrado("Utilidades_productos_almacen.csv", "beta")
# test_kolmogorov_smirnov("Utilidades_productos_almacen.csv", "beta")
# test_chi_cuadrado("Utilidades_productos_almacen.csv", "weibull")
# test_kolmogorov_smirnov("Utilidades_productos_almacen.csv", "weibull")

# # Utilidades_productos_almacen
# params_beta = estimar_beta(cargar_datos("Utilidades_productos_almacen.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Utilidades_productos_almacen.csv", "beta", params_beta)



''' UTILIDAD PRODUCTOS PANADERÍA'''
# procedimiento_4("Utilidades_productos_panaderia.csv")

# test_chi_cuadrado("Utilidades_productos_panaderia.csv", "gamma")
# test_kolmogorov_smirnov("Utilidades_productos_panaderia.csv", "gamma")
# test_chi_cuadrado("Utilidades_productos_panaderia.csv", "lognormal")
# test_kolmogorov_smirnov("Utilidades_productos_panaderia.csv", "lognormal")
# test_chi_cuadrado("Utilidades_productos_panaderia.csv", "beta")
# test_kolmogorov_smirnov("Utilidades_productos_panaderia.csv", "beta")
# test_chi_cuadrado("Utilidades_productos_panaderia.csv", "weibull")
# test_kolmogorov_smirnov("Utilidades_productos_panaderia.csv", "weibull")

# # Utilidades_productos_panaderia
# params_lognormal = estimar_lognormal(cargar_datos("Utilidades_productos_panaderia.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Utilidades_productos_panaderia.csv", "lognormal", params_lognormal)



''' UTILIDAD PRODUCTOS REFRIGERADOS'''
# procedimiento_4("Utilidades_productos_refrigerados.csv")

# test_chi_cuadrado("Utilidades_productos_refrigerados.csv", "gamma")
# test_kolmogorov_smirnov("Utilidades_productos_refrigerados.csv", "gamma")
# test_chi_cuadrado("Utilidades_productos_refrigerados.csv", "lognormal")
# test_kolmogorov_smirnov("Utilidades_productos_refrigerados.csv", "lognormal")
# test_chi_cuadrado("Utilidades_productos_refrigerados.csv", "beta")
# test_kolmogorov_smirnov("Utilidades_productos_refrigerados.csv", "beta")
# test_chi_cuadrado("Utilidades_productos_refrigerados.csv", "weibull")
# test_kolmogorov_smirnov("Utilidades_productos_refrigerados.csv", "weibull")

# # Utilidades_productos_refrigerados
# params_gamma = estimar_gamma(cargar_datos("Utilidades_productos_refrigerados.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Utilidades_productos_refrigerados.csv", "gamma", params_gamma)



''' UTILIDAD PRODUCTOS VERDURERÍA''' #en los archivos dice Veldureria 
# procedimiento_4("Utilidades_productos_veldureria.csv")

# test_chi_cuadrado("Utilidades_productos_veldureria.csv", "gamma")
# test_kolmogorov_smirnov("Utilidades_productos_veldureria.csv", "gamma")
# test_chi_cuadrado("Utilidades_productos_veldureria.csv", "lognormal")
# test_kolmogorov_smirnov("Utilidades_productos_veldureria.csv", "lognormal")
# test_chi_cuadrado("Utilidades_productos_veldureria.csv", "beta")
# test_kolmogorov_smirnov("Utilidades_productos_veldureria.csv", "beta") 
# test_chi_cuadrado("Utilidades_productos_veldureria.csv", "weibull")
# test_kolmogorov_smirnov("Utilidades_productos_veldureria.csv", "weibull")  
 
# # Utilidades_productos_veldureria
# params_gamma = estimar_gamma(cargar_datos("Utilidades_productos_veldureria.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Utilidades_productos_veldureria.csv", "gamma", params_gamma)



''' TIEMPOS DE REPOSICIÓN H_s'''

''' Tiempos_reponer_en_almacen '''
# procedimiento_4("Tiempos_reponer_en_almacen.csv")

# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "exponencial")
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "gamma")
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "lognormal")
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "beta") 
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "uniforme")
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "weibull")  
# test_chi_cuadrado("Tiempos_reponer_en_almacen.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_almacen.csv", "normal")

# # Tiempos_reponer_en_almacen
# params_lognormal = estimar_lognormal(cargar_datos("Tiempos_reponer_en_almacen.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_reponer_en_almacen.csv", "lognormal", params_lognormal)



''' Tiempos_reponer_en_panaderia.csv'''
# procedimiento_4("Tiempos_reponer_en_panaderia.csv")

# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "exponencial")
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "gamma")
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "lognormal")
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "beta") 
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "uniforme")
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "weibull")  
# test_chi_cuadrado("Tiempos_reponer_en_panaderia.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_panaderia.csv", "normal")


# # Tiempos_reponer_en_panaderia
# params_weibull = estimar_weibull(cargar_datos("Tiempos_reponer_en_panaderia.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_reponer_en_panaderia.csv", "weibull", params_weibull)



''' Tiempos_reponer_en_refrigerados.csv'''
# procedimiento_4("Tiempos_reponer_en_refrigerados.csv")

# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "exponencial")
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "gamma")
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "lognormal")
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "beta") 
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "uniforme")
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "weibull")  
# test_chi_cuadrado("Tiempos_reponer_en_refrigerados.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_refrigerados.csv", "normal")

# # Tiempos_reponer_en_refrigerados
# params_weibull = estimar_weibull(cargar_datos("Tiempos_reponer_en_refrigerados.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_reponer_en_refrigerados.csv", "weibull", params_weibull)




''' Tiempos_reponer_en_veldureria.csv'''
# procedimiento_4("Tiempos_reponer_en_veldureria.csv")

# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "exponencial")
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "gamma")
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "lognormal")
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "beta") 
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "uniforme")
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "weibull")  
# test_chi_cuadrado("Tiempos_reponer_en_veldureria.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_reponer_en_veldureria.csv", "normal")

# # Tiempos_reponer_en_veldureria
# params_gamma = estimar_gamma(cargar_datos("Tiempos_reponer_en_veldureria.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_reponer_en_veldureria.csv", "gamma", params_gamma)


''' TIEMPOS PERMANENCIA'''

# ''' Tiempos_permanencia_almacen.csv'''
# procedimiento_4("Tiempos_permanencia_almacen.csv")

# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "exponencial")
# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "gamma")
test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "lognormal")
test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "lognormal")
# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "beta") 
# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "uniforme")
# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "weibull")  
# test_chi_cuadrado("Tiempos_permanencia_almacen.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_permanencia_almacen.csv", "normal")

# # Tiempos_permanencia_almacen
# params_lognormal = estimar_lognormal(cargar_datos("Tiempos_permanencia_almacen.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_permanencia_almacen.csv", "lognormal", params_lognormal)




''' Tiempos_permanencia_panaderia.csv'''
# procedimiento_4("Tiempos_permanencia_panaderia.csv")
    
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "exponencial")
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "gamma")
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "lognormal")
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "beta") 
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "uniforme")
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "weibull")  
# test_chi_cuadrado("Tiempos_permanencia_panaderia.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_permanencia_panaderia.csv", "normal")

# # Tiempos_permanencia_panaderia
# params_gamma = estimar_gamma(cargar_datos("Tiempos_permanencia_panaderia.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_permanencia_panaderia.csv", "gamma", params_gamma)



''' Tiempos_permanencia_refrigerados.csv'''
# procedimiento_4("Tiempos_permanencia_refrigerados.csv")
    
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "exponencial")
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "gamma")
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "lognormal")
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "beta") 
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "uniforme")
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "weibull")  
# test_chi_cuadrado("Tiempos_permanencia_refrigerados.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_permanencia_refrigerados.csv", "normal")

# # Tiempos_permanencia_refrigerados
# params_weibull = estimar_weibull(cargar_datos("Tiempos_permanencia_refrigerados.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_permanencia_refrigerados.csv", "weibull", params_weibull)




''' Tiempos_permanencia_veldureria.csv'''
# procedimiento_4("Tiempos_permanencia_veldureria.csv")
    
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "exponencial")
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "gamma")
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "lognormal")
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "beta") 
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "uniforme")
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "weibull") 
# test_chi_cuadrado("Tiempos_permanencia_veldureria.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_permanencia_veldureria.csv", "normal")

# # Tiempos_permanencia_veldureria
# params_gamma = estimar_gamma(cargar_datos("Tiempos_permanencia_veldureria.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_permanencia_veldureria.csv", "gamma", params_gamma)




''' TIEMPOS PAGO CLIENTES '''

'''Tiempos_pago_cliente_C_normal.csv'''
# procedimiento_4("Tiempos_pago_cliente_C_normal.csv")
    
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "exponencial")
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "gamma")
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "lognormal")
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "beta") 
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "uniforme")
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "weibull") 
# test_chi_cuadrado("Tiempos_pago_cliente_C_normal.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_normal.csv", "normal")

# # Tiempos_pago_cliente_C_normal
# params_weibull = estimar_weibull(cargar_datos("Tiempos_pago_cliente_C_normal.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_pago_cliente_C_normal.csv", "weibull", params_weibull)


'''Tiempos_pago_cliente_C_prioritario.csv'''
# procedimiento_4("Tiempos_pago_cliente_C_prioritario.csv")
    
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "exponencial")
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "gamma")
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "lognormal")
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "beta") 
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "uniforme")
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "weibull") 
# test_chi_cuadrado("Tiempos_pago_cliente_C_prioritario.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_pago_cliente_C_prioritario.csv", "normal")

# # Tiempos_pago_cliente_C_prioritario
# params_weibull = estimar_weibull(cargar_datos("Tiempos_pago_cliente_C_prioritario.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_pago_cliente_C_prioritario.csv", "weibull", params_weibull)


''' TIEMPO ESCANEO CLIENTES'''
#*
'''Tiempos_escaneo_por_producto_C_normal.csv'''
# procedimiento_4("Tiempos_escaneo_por_producto_C_normal.csv")
    
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "exponencial")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "gamma")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "normal")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "lognormal")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "beta") 
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "uniforme")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_normal.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_normal.csv", "weibull") 

# # Tiempos_escaneo_por_producto_C_normal
# params_gamma = estimar_gamma(cargar_datos("Tiempos_escaneo_por_producto_C_normal.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_escaneo_por_producto_C_normal.csv", "gamma", params_gamma)


'''Tiempos_escaneo_por_producto_C_prioritario.csv'''
# procedimiento_4("Tiempos_escaneo_por_producto_C_prioritario.csv")
    
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "exponencial")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "gamma")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "normal")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "lognormal")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "beta") 
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "uniforme")
# test_chi_cuadrado("Tiempos_escaneo_por_producto_C_prioritario.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_escaneo_por_producto_C_prioritario.csv", "weibull")
 
# # Tiempos_escaneo_por_producto_C_prioritario
# params_lognormal = estimar_lognormal(cargar_datos("Tiempos_escaneo_por_producto_C_prioritario.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_escaneo_por_producto_C_prioritario.csv", "lognormal", params_lognormal)


''' TIEMPOS BALANZA POR PRODUCTO'''
# procedimiento_4("Tiempos_balanza_por_producto.csv")
    
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "exponencial")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "exponencial")
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "gamma")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "gamma")
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "normal")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "normal")
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "lognormal")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "lognormal")
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "beta")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "beta") 
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "uniforme")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "uniforme")
# test_chi_cuadrado("Tiempos_balanza_por_producto.csv", "weibull")
# test_kolmogorov_smirnov("Tiempos_balanza_por_producto.csv", "weibull") 

# # Tiempos_balanza_por_producto
# params_lognormal = estimar_lognormal(cargar_datos("Tiempos_balanza_por_producto.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Tiempos_balanza_por_producto.csv", "lognormal", params_lognormal)



''' ITEMS POR SECTOR -> VARIABLES CONTINUAS'''

''' Items_sector_almacen.csv'''
# procedimiento_4("Items_sector_almacen.csv")

# test_chi_cuadrado("Items_sector_almacen.csv", "binomial")
# test_chi_cuadrado("Items_sector_almacen.csv", "geometrica")
# test_chi_cuadrado("Items_sector_almacen.csv", "binomial_negativa")
# test_chi_cuadrado("Items_sector_almacen.csv", "poisson")

# # Items_sector_almacen
# params_binomial_negativa = estimar_binomial_negativa(cargar_datos("Items_sector_almacen.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Items_sector_almacen.csv", "binomial_negativa", params_binomial_negativa)


''' Items_sector_panaderia.csv'''
# procedimiento_4("Items_sector_panaderia.csv")

# test_chi_cuadrado("Items_sector_panaderia.csv", "binomial")
# test_chi_cuadrado("Items_sector_panaderia.csv", "geometrica")
# test_chi_cuadrado("Items_sector_panaderia.csv", "binomial_negativa")
# test_chi_cuadrado("Items_sector_panaderia.csv", "poisson")

# # Items_sector_panaderia
# params_poisson = estimar_poisson(cargar_datos("Items_sector_panaderia.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Items_sector_panaderia.csv", "poisson", params_poisson)


''' Items_sector_refrigerados.csv'''
# procedimiento_4("Items_sector_refrigerados.csv")

# test_chi_cuadrado("Items_sector_refrigerados.csv", "binomial")
# test_chi_cuadrado("Items_sector_refrigerados.csv", "geometrica")
# test_chi_cuadrado("Items_sector_refrigerados.csv", "binomial_negativa")
# test_chi_cuadrado("Items_sector_refrigerados.csv", "poisson")

# # Items_sector_refrigerados
# params_poisson = estimar_poisson(cargar_datos("Items_sector_refrigerados.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Items_sector_refrigerados.csv", "poisson", params_poisson)


''' Items_sector_veldureria.csv'''
# procedimiento_4("Items_sector_veldureria.csv")

# test_chi_cuadrado("Items_sector_veldureria.csv", "binomial")
# test_chi_cuadrado("Items_sector_veldureria.csv", "geometrica")
# test_chi_cuadrado("Items_sector_veldureria.csv", "binomial_negativa")
# test_chi_cuadrado("Items_sector_veldureria.csv", "poisson")

# # Items_sector_veldureria
# params_binomial = estimar_binomial(cargar_datos("Items_sector_veldureria.csv").iloc[:, 0])
# graficar_histograma_y_distribucion_ajustada("Items_sector_veldureria.csv", "binomial", params_binomial)


