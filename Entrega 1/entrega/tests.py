import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2


def aplicar_kruskal_paso_2(tipo_cliente: str, grupos: list, significancia: float):
    """
    Test de Kruskal-Wallis sobre los r días de un mismo tipo de cliente.
 
    H0: todos los días provienen de la misma distribución de tiempos
        de llegada (i.e., se puede modelar con un único proceso diario).
    H1: al menos un día tiene una distribución distinta.
 
    Se rechaza H0 cuando el p-value es menor que el nivel de significancia.
    Este es el Paso 2 del procedimiento del curso.
    """
    # stats.kruskal recibe cada muestra como argumento separado: *grupos desempaca
    stat, p_value = stats.kruskal(*grupos)

    # Imprime los resultados
    print(f"\n" + "-"*50)
    print(f"Cliente tipo: {tipo_cliente}")
    print(f"Estadístico: {stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    if p_value < significancia:
        print("Se rechaza H0: los días NO vienen de la misma distribución")
    else:
        print("No se rechaza H0: los días vienen de la misma distribución")
    print(f"-"*50)
    print("\n")


def mostrar_histograma_comparativo(datos_normal, datos_preferencial,
                                    guardar_en: str = None):
    """
    Superpone los histogramas de las dos subpoblaciones (normal vs preferente)
    como inspección visual complementaria al Test de Kruskal-Wallis.

    Si `guardar_en` es una ruta, guarda la figura en ese archivo
    (formato inferido de la extensión: .pdf, .png, .svg, etc.).
    En caso contrario, la muestra en pantalla.
    """
    plt.figure(figsize=(10, 6))

    plt.hist(datos_normal, bins=20, color='blue', alpha=0.6,
             edgecolor='black', label='Normal')
    plt.hist(datos_preferencial, bins=20, color='red', alpha=0.6,
             edgecolor='black', label='Preferencial')

    plt.title('Histograma comparativo de los tiempos de llegada', fontsize=14)
    plt.xlabel('Minuto del día', fontsize=12)
    plt.ylabel('Frecuencia', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()

    if guardar_en is not None:
        plt.savefig(guardar_en, dpi=200, bbox_inches='tight')
        print(f"\n% Histograma guardado en: {guardar_en}")
        plt.close()
    else:
        plt.show()


def aplicar_kruskal_comparacion_tipo(grupos: list, significancia: float):
    """
    Test de Kruskal-Wallis entre los tiempos de llegada de clientes normales
    y preferenciales (dos muestras agregadas).
 
    H0: ambos tipos de cliente provienen de la misma distribución de tiempos.
    H1: los tipos de cliente tienen distribuciones distintas.
 
    Como son sólo dos muestras, K-W es equivalente al test U de Mann-Whitney.
    Se ESPERA rechazar H0 para justificar modelar cada tipo por separado.
    """
    # Desempaca los N grupos directamente
    stat, p_value = stats.kruskal(*grupos)

    # Imprime los resultados
    print(f"\n" + "-"*50)
    print("Test de distribución de sobre los tiempos de llegada" + 
          " de clientes normales y preferenciales")
    print(f"Estadístico: {stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    if p_value < significancia:
        print("Se rechaza H0: los procesos de llegada son DISTINTOS ✓")
    else:
        print("No se rechaza H0: no hay evidencia de que sean distintos")
    print(f"-"*50)
    print("\n")


def aplicar_test_ks_uniforme(datos, loc, scale, significancia: float = 0.05,
                             tipo_cliente: str = ""):
    """
    Paso 3.1 del procedimiento: K-S contra Uniforme(loc, loc+scale).

    Bajo H0: el proceso es Poisson homogéneo en [loc, loc+scale], lo cual
    equivale a que los tiempos de llegada (condicional al conteo) se
    distribuyan uniforme en ese intervalo.

    En el inciso d) se espera RECHAZAR H0: los datos deben mostrar que
    el proceso NO es homogéneo global.

    Parameters
    ----------
    datos : array-like
        Tiempos de llegada agregados (en minutos desde medianoche).
    loc : float
        Inicio del intervalo uniforme.
    scale : float
        ANCHO del intervalo (no el punto final). scipy interpreta
        uniform(loc, scale) como U[loc, loc+scale].
    significancia : float
    tipo_cliente : str
        Etiqueta para los prints.
    """
    ks_result = stats.kstest(datos, 'uniform', args=(loc, scale))
    D = ks_result.statistic
    p_value = ks_result.pvalue

    print(f"\n{'-'*55}")
    print(f"K-S vs Uniforme[{loc:.0f}, {loc+scale:.0f}]  —  {tipo_cliente}")
    print(f"  n       = {len(datos)}")
    print(f"  D       = {D:.4f}")
    print(f"  p-value = {p_value:.4g}")
    if p_value < significancia:
        print(f"  → Se RECHAZA H0: el proceso NO es Poisson homogéneo ✓")
    else:
        print(f"  → No se rechaza H0")
    print('-'*55)

    return {'D': D, 'p_value': p_value, 'n': len(datos)}

# =========================================================
# INCISO c): TEST CHI-CUADRADO PARA POISSON
# (agrupación directa con regla de Cochran n*p_j >= 5)
# =========================================================
def construir_intervalos_poisson(alpha, n, min_esperado=5):
    """
    Construye intervalos adaptativos para el test chi-cuadrado sobre
    una Poisson discreta.
 
    Motivación
    ----------
    Para una distribución CONTINUA se suelen usar intervalos equiprobables.
    Para una distribución DISCRETA como Poisson eso no funciona bien: los
    percentiles colapsan en los mismos enteros. En su lugar, agrupamos
    valores consecutivos de k (=0, 1, 2, ...) hasta que cada intervalo tenga
    una frecuencia esperada n*p_j >= min_esperado (regla práctica de Cochran
    que asegura la validez asintótica del test).
 
    Parameters
    ----------
    alpha : float
        Tasa estimada de la Poisson (α̂).
    n : int
        Tamaño de muestra (número de observaciones, p. ej. r días).
    min_esperado : int
        Mínimo de n*p_j que debe cumplir cada intervalo.
 
    Returns
    -------
    list[[int, int | inf]]
        Lista de intervalos [a_j, b_j) sobre los enteros.
        El último intervalo siempre termina en infinito para absorber
        la cola derecha.
    """
    # Consideramos todos los k hasta muy por encima del 99.99% de la masa
    k_max = int(stats.poisson.ppf(0.9999, alpha)) + 5

    intervalos = []
    p_actual = 0.0 # probabilidad acumulada del bin en construcción
    inicio = 0     # límite inferior del bin en construcción

    for k in range(k_max + 1):
        p_actual += stats.poisson.pmf(k, alpha)
        # Cuando el bin acumula frecuencia esperada >= min_esperado, se cierra
        if n * p_actual >= min_esperado:
            intervalos.append([inicio, k + 1])
            inicio = k + 1
            p_actual = 0.0

    # Probabilidad restante (cola derecha): lo que quedó sin cerrar + P(X > k_max)
    p_cola = p_actual + (1 - stats.poisson.cdf(k_max, alpha))

    if not intervalos:
        # Caso degenerado: toda la masa cabe en un solo bin
        intervalos.append([0, np.inf])
    elif n * p_cola >= min_esperado:
        # La cola alcanza para ser su propio bin
        intervalos.append([inicio, np.inf])
    else:
        # La cola NO alcanza min_esperado: se fusiona con el último bin
        intervalos[-1][1] = np.inf

    return intervalos


def contar_datos_discreto(datos, intervalos):
    """
    Cuenta la frecuencia observada N_j en cada intervalo [a_j, b_j).
 
    Asume que `datos` son valores enteros (p. ej. conteos diarios).
    El último intervalo puede terminar en np.inf, lo cual se maneja
    naturalmente porque cualquier entero finito cumple x < np.inf.
    """
    N = np.zeros(len(intervalos), dtype=int)
    for x in datos:
        for j, (a, b) in enumerate(intervalos):
            if a <= x < b:
                N[j] += 1
                break # un dato cae en UN SOLO bin
    return N


def calcular_T_poisson(N, intervalos, alpha, verbose=True):
    """
    Estadístico chi-cuadrado de Pearson para una Poisson discreta:
 
        T = sum_j (N_j - n*p_j)^2 / (n*p_j)
 
    donde p_j es la probabilidad REAL del intervalo j bajo Poisson(alpha).
    Para intervalos de enteros [a, b):
        P(a <= X < b) = CDF(b - 1) - CDF(a - 1)
        P(X >= a)     = 1 - CDF(a - 1)
 
    Esta implementación NO asume equiprobabilidad; calcula la p_j exacta,
    lo que es necesario porque los bins son de tamaño distinto tras la
    agrupación adaptativa.
 
    Si verbose=True, imprime una tabla [intervalo, N_j, n*p_j] útil
    para reportar en el informe (y verificar que se cumple la regla de Cochran).
    """
    n = N.sum()
    T = 0.0
    if verbose:
        print(f"{'Intervalo':<14} {'N_j':>5} {'n*p_j':>8}")
    for j, (a, b) in enumerate(intervalos):
        if np.isinf(b):
            # Cola derecha abierta
            p_j = 1 - stats.poisson.cdf(a - 1, alpha)
            etiqueta = f"[{int(a)}, inf)"
        else:
            # Intervalo cerrado-abierto sobre los enteros
            p_j = stats.poisson.cdf(b - 1, alpha) - stats.poisson.cdf(a - 1, alpha)
            etiqueta = f"[{int(a)}, {int(b)})"
        esperada = n * p_j
        if p_j > 0:     # evitar división por cero en casos extremos
            T += (N[j] - esperada) ** 2 / esperada
        if verbose:
            print(f"{etiqueta:<14} {N[j]:>5d} {esperada:>8.2f}")
    return T


# =========================================================
# CHEQUEOS DE ROBUSTEZ — INCISO a) PREFERENCIALES
# =========================================================
def chequeos_robustez_preferencial(grupos_preferente,
                                    significancia: float = 0.05,
                                    umbral_z: float = 2.0,
                                    guardar_fig: str = None):
    """
    Tres chequeos sobre el rechazo marginal de H0 en K-W para preferenciales:
      1. Descriptivo de conteos diarios + outliers por z-score.
      2. Re-aplicación de K-W eliminando outliers.
      3. K-W entre bloques semanales (10 bloques de 7 días).

    Opcionalmente guarda una figura con la serie de conteos diarios
    marcando outliers y la banda ±2σ.
    """
    r = len(grupos_preferente)
    conteos = np.array([len(g) for g in grupos_preferente])
    media, desv = conteos.mean(), conteos.std(ddof=1)
    z = (conteos - media) / desv
    outliers = np.where(np.abs(z) > umbral_z)[0]

    # --- 1. Descriptivo ---
    print("\n" + "="*60)
    print("1. CONTEOS DIARIOS — PREFERENCIALES")
    print("="*60)
    print(f"r       = {r} días")
    print(f"Media   = {media:8.2f} llegadas/día")
    print(f"Desv.   = {desv:8.2f}")
    print(f"Mediana = {np.median(conteos):8.1f}")
    print(f"Mín     = {conteos.min():4d}  (día {conteos.argmin()+1})")
    print(f"Máx     = {conteos.max():4d}  (día {conteos.argmax()+1})")
    print(f"\nDías con |z| > {umbral_z}: {len(outliers)}")
    for i in outliers:
        print(f"  Día {i+1:2d}: {conteos[i]:4d} llegadas  (z = {z[i]:+.2f})")

    # --- 2. K-W sin outliers ---
    print("\n" + "="*60)
    print(f"2. K-W TRAS ELIMINAR OUTLIERS (|z| > {umbral_z})")
    print("="*60)
    if len(outliers) == 0:
        print("Sin outliers por z-score. Re-test no aplica.")
        H_f, p_f = None, None
    else:
        mask = np.abs(z) <= umbral_z
        grupos_filt = [grupos_preferente[i] for i in range(r) if mask[i]]
        H_f, p_f = stats.kruskal(*grupos_filt)
        dec = "Se rechaza H0" if p_f < significancia else "No se rechaza H0"
        print(f"r filtrado = {len(grupos_filt)}")
        print(f"H = {H_f:.4f} | p-value = {p_f:.4f}  →  {dec}")

    # --- 3. Bloques semanales ---
    print("\n" + "="*60)
    print("3. K-W ENTRE BLOQUES SEMANALES")
    print("="*60)
    n_bloques = r // 7
    bloques = [np.concatenate(grupos_preferente[i*7:(i+1)*7])
               for i in range(n_bloques)]
    H_b, p_b = stats.kruskal(*bloques)
    dec = "Se rechaza H0" if p_b < significancia else "No se rechaza H0"
    print(f"Bloques: {n_bloques}  |  días por bloque: 7")
    print(f"H = {H_b:.4f} | df = {n_bloques-1} | p-value = {p_b:.4f}  →  {dec}")

    # --- 4. Figura opcional ---
    if guardar_fig:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        dias = np.arange(1, r+1)
        ax.plot(dias, conteos, 'o-', alpha=0.75, color='steelblue',
                label='Conteo diario')
        ax.axhline(media, color='red', linestyle='--',
                   label=f'Media = {media:.1f}')
        ax.fill_between(dias, media - 2*desv, media + 2*desv,
                        alpha=0.15, color='red', label=r'$\pm 2\sigma$')
        if len(outliers):
            ax.scatter(outliers+1, conteos[outliers], color='red',
                       s=80, zorder=5, label='Outliers (|z|>2)')
        ax.set_title("Conteos diarios de llegadas — clientes preferenciales")
        ax.set_xlabel("Día")
        ax.set_ylabel("N° de llegadas")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(guardar_fig, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"\nFigura guardada en: {guardar_fig}")

    return {
        'conteos': conteos, 'outliers': outliers,
        'H_original': None,  # lo tienes del inciso a) ya corrido
        'H_sin_outliers': H_f, 'p_sin_outliers': p_f,
        'H_bloques': H_b, 'p_bloques': p_b,
    }


def aplicar_chi2_poisson_desde_conteos(conteos, tipo_cliente: str = "",
                                        significancia: float = 0.05,
                                        min_esperado: int = 5,
                                        verbose: bool = True):
    """
    Test χ² de bondad de ajuste a Poisson(α̂) sobre un array de conteos.

    H0: conteos ~ iid Poisson(α), con α desconocido.
    α se estima por MLE como la media muestral.

    Parameters
    ----------
    conteos : array-like
        Observaciones enteras (ej. llegadas por día, llegadas por hora).
    tipo_cliente : str
        Etiqueta para prints.
    significancia : float
    min_esperado : int
        Umbral de Cochran para agrupar bins.
    verbose : bool

    Returns
    -------
    dict con alpha_hat, T, df, p_value, k, intervalos, N, valido.
    """
    conteos = np.asarray(conteos)
    n = len(conteos)
    alpha_hat = conteos.mean()

    if verbose:
        print(f"\n{'='*55}")
        print(f"{tipo_cliente}  |  n = {n}  |  α̂ = {alpha_hat:.4f}")
        print(f"{'='*55}")

    # Caso degenerado: α̂ = 0 o tan chico que no hay bins posibles
    if alpha_hat <= 0:
        if verbose:
            print("α̂ = 0: sin llegadas. Test no aplicable.")
        return {'tipo': tipo_cliente, 'n': n, 'alpha_hat': alpha_hat,
                'T': np.nan, 'df': 0, 'p_value': np.nan,
                'k': 0, 'intervalos': [], 'N': np.array([]),
                'valido': False}

    intervalos = construir_intervalos_poisson(alpha_hat, n,
                                               min_esperado=min_esperado)
    N = contar_datos_discreto(conteos, intervalos)
    assert N.sum() == n, "No se contabilizaron todas las observaciones"

    T = calcular_T_poisson(N, intervalos, alpha_hat, verbose=verbose)
    k = len(intervalos)
    df = k - 1 - 1   # m = 1 parámetro estimado
    valido = df > 0
    p_value = 1 - chi2.cdf(T, df) if valido else np.nan

    if verbose:
        print(f"\nk = {k} | df = {df} | T = {T:.4f} | p-value = "
              f"{'N/A' if not valido else f'{p_value:.4g}'}")
        if not valido:
            print("⚠️  df <= 0: muy pocos bins, test no válido.")
        elif p_value < significancia:
            print(f"Se RECHAZA H0: no se ajusta a Poisson({alpha_hat:.2f})")
        else:
            print(f"No se rechaza H0: conteos ~ Poisson({alpha_hat:.2f})")

    return {'tipo': tipo_cliente, 'n': n, 'alpha_hat': alpha_hat,
            'T': T, 'df': df, 'p_value': p_value,
            'k': k, 'intervalos': intervalos, 'N': N,
            'valido': valido}