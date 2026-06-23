import numpy as np
from scipy import stats


def _formatear_pvalue(p: float) -> str:
    """
    Formatea un p-value para tabla: usa notación científica si es
    muy pequeño, decimal si no. Evita que 1e-20 se muestre como '0.0000'.
    """
    if p < 1e-4:
        return f"$<10^{{-4}}$"
    return f"{p:.4f}"


def reportar_kruskal_dias_latex(muestras_por_tipo: dict,
                                significancia: float = 0.05):
    """
    Aplica Kruskal-Wallis a cada tipo de cliente (inciso a) e imprime
    una tabla LaTeX lista para copiar al informe.

    Parameters
    ----------
    muestras_por_tipo : dict
        Diccionario {nombre_tipo: lista_de_arrays_por_dia}.
        Por ejemplo: {"Normal": grupos_normal, "Preferencial": grupos_preferente}.
    significancia : float
        Nivel alpha para la decisión.
    """
    filas = []
    for tipo, grupos in muestras_por_tipo.items():
        H, p_value = stats.kruskal(*grupos)
        r = len(grupos)
        n_total = sum(len(g) for g in grupos)
        decision = (r"No se rechaza $H_0$" if p_value >= significancia
                    else r"Se rechaza $H_0$")
        filas.append((tipo, r, n_total, H, p_value, decision))

    # --- Salida LaTeX ---
    print("\n% ====== Tabla inciso a) — copiar al informe ======")
    print(r"\begin{table}[h]")
    print(r"    \centering")
    print(r"    \caption{Test de Kruskal-Wallis entre los $r$ días de "
          r"operación, por tipo de cliente. Se contrasta $H_0$: los "
          r"días provienen de la misma distribución de tiempos de llegada.}")
    print(r"    \label{tab:kruskal_dias}")
    print(r"    \begin{tabular}{lcccll}")
    print(r"        \toprule")
    print(r"        Tipo de cliente & $r$ & $n$ total & "
          r"Estadístico $H$ & $p$-value & "
          rf"Decisión ($\alpha={significancia}$) \\")
    print(r"        \midrule")
    for tipo, r, n_total, H, p, dec in filas:
        print(f"        {tipo} & {r} & {n_total} & "
              f"{H:.4f} & {_formatear_pvalue(p)} & {dec} \\\\")
    print(r"        \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")
    print("% ==================================================\n")


def reportar_kruskal_tipos_latex(llegadas_normal, llegadas_preferentes,
                                  significancia: float = 0.05):
    """
    Aplica Kruskal-Wallis entre tipos de cliente (inciso b) e imprime
    una tabla LaTeX lista para copiar al informe.

    Parameters
    ----------
    llegadas_normal, llegadas_preferentes : np.ndarray
        Arrays 1D con los tiempos agregados de cada tipo de cliente.
    significancia : float
        Nivel alpha para la decisión.
    """
    H, p_value = stats.kruskal(llegadas_normal, llegadas_preferentes)
    n_normal = len(llegadas_normal)
    n_pref = len(llegadas_preferentes)
    decision = (r"No se rechaza $H_0$" if p_value >= significancia
                else r"Se rechaza $H_0$")

    print("\n% ====== Tabla inciso b) — copiar al informe ======")
    print(r"\begin{table}[h]")
    print(r"    \centering")
    print(r"    \caption{Test de Kruskal-Wallis entre los tiempos de "
          r"llegada de clientes normales y preferenciales. Se contrasta "
          r"$H_0$: ambos tipos provienen de la misma distribución.}")
    print(r"    \label{tab:kruskal_tipos}")
    print(r"    \begin{tabular}{ccccl}")
    print(r"        \toprule")
    print(r"        $n_\text{normal}$ & $n_\text{pref}$ & "
          r"Estadístico $H$ & $p$-value & "
          rf"Decisión ($\alpha={significancia}$) \\")
    print(r"        \midrule")
    print(f"        {n_normal} & {n_pref} & {H:.4f} & "
          f"{_formatear_pvalue(p_value)} & {decision} \\\\")
    print(r"        \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")
    print("% ==================================================\n")


def reportar_descriptivas_tipos_latex(llegadas_normal, llegadas_preferentes):
    """
    Imprime una tabla LaTeX con estadísticas descriptivas de los tiempos
    de llegada de cada tipo de cliente. Útil para complementar el
    histograma comparativo del inciso b) con evidencia cuantitativa.
    """
    def stats_fila(nombre, datos):
        return (nombre, len(datos), datos.mean(), np.median(datos),
                datos.std(), datos.min(), datos.max())

    filas = [stats_fila("Normal", llegadas_normal),
             stats_fila("Preferencial", llegadas_preferentes)]

    print("\n% ====== Tabla descriptivas inciso b) ======")
    print(r"\begin{table}[h]")
    print(r"    \centering")
    print(r"    \caption{Estadísticas descriptivas de los tiempos de "
          r"llegada (en minutos desde medianoche) por tipo de cliente.}")
    print(r"    \label{tab:descriptivas_tipos}")
    print(r"    \begin{tabular}{lcccccc}")
    print(r"        \toprule")
    print(r"        Tipo & $n$ & Media & Mediana & Desv.\ est. & "
          r"Mín & Máx \\")
    print(r"        \midrule")
    for nombre, n, media, mediana, std, mn, mx in filas:
        print(f"        {nombre} & {n} & {media:.2f} & {mediana:.2f} & "
              f"{std:.2f} & {mn} & {mx} \\\\")
    print(r"        \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")
    print("% ==================================================\n")


def reportar_chi2_poisson_latex(resultados: list, significancia: float = 0.05):
    """
    Imprime una tabla LaTeX con el resumen del test chi-cuadrado de Poisson
    para cada tipo de cliente (inciso c).

    Parameters
    ----------
    resultados : list of dict
        Cada dict debe contener las keys:
        'tipo', 'r', 'alpha_hat', 'k', 'df', 'T', 'pvalue'.
    significancia : float
    """
    print("\n% ====== Tabla resumen inciso c) — copiar al informe ======")
    print(r"\begin{table}[h]")
    print(r"    \centering")
    print(r"    \caption{Test $\chi^2$ de bondad de ajuste a una "
          r"distribución Poisson para los conteos diarios de llegadas. "
          r"Se contrasta $H_0$: los conteos diarios siguen una "
          r"$\text{Poisson}(\hat{\alpha})$. Intervalos construidos "
          r"agrupando valores enteros consecutivos hasta cumplir "
          r"$n \cdot p_j \geq 5$ (regla de Cochran).}")
    print(r"    \label{tab:chi2_poisson}")
    print(r"    \begin{tabular}{lcccccl}")
    print(r"        \toprule")
    print(r"        Tipo & $\hat{\alpha}$ & $k$ & df & $T$ & "
          r"$p$-value & "
          rf"Decisión ($\alpha={significancia}$) \\")
    print(r"        \midrule")
    for res in resultados:
        dec = (r"No se rechaza $H_0$" if res['pvalue'] >= significancia
               else r"Se rechaza $H_0$")
        print(f"        {res['tipo']} & "
              f"{res['alpha_hat']:.4f} & "
              f"{res['k']} & "
              f"{res['df']} & "
              f"{res['T']:.4f} & "
              f"{_formatear_pvalue(res['pvalue'])} & "
              f"{dec} \\\\")
    print(r"        \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")
    print("% ==================================================\n")


def reportar_intervalos_chi2_latex(tipo: str, intervalos, N, alpha_hat, n):
    """
    Imprime una tabla LaTeX con el detalle de los intervalos usados en el
    test chi-cuadrado: [a, b), frecuencia observada N_j, probabilidad p_j,
    frecuencia esperada n*p_j y contribución al estadístico T.
    """
    print(f"\n% ====== Tabla intervalos — tipo {tipo} ======")
    print(r"\begin{table}[h]")
    print(r"    \centering")
    print(rf"    \caption{{Intervalos agrupados para el test $\chi^2$ de "
          rf"Poisson sobre los conteos diarios del tipo "
          rf"\textbf{{{tipo}}} "
          rf"($\hat{{\alpha}} = {alpha_hat:.4f}$, $n = {n}$ días). "
          rf"Se verifica $n \cdot p_j \geq 5$ en todos los intervalos.}}")
    print(rf"    \label{{tab:intervalos_{tipo.lower()}}}")
    print(r"    \begin{tabular}{lccccc}")
    print(r"        \toprule")
    print(r"        Intervalo & $N_j$ & $p_j$ & $n \cdot p_j$ & "
          r"$(N_j - n p_j)^2 / (n p_j)$ \\")
    print(r"        \midrule")

    T_total = 0.0
    for j, (a, b) in enumerate(intervalos):
        if np.isinf(b):
            p_j = 1 - stats.poisson.cdf(a - 1, alpha_hat)
            etiqueta = rf"$[{int(a)}, \infty)$"
        else:
            p_j = (stats.poisson.cdf(b - 1, alpha_hat)
                   - stats.poisson.cdf(a - 1, alpha_hat))
            etiqueta = rf"$[{int(a)}, {int(b)})$"
        esperada = n * p_j
        contrib = (N[j] - esperada) ** 2 / esperada if p_j > 0 else 0.0
        T_total += contrib
        print(f"        {etiqueta} & {N[j]} & {p_j:.4f} & "
              f"{esperada:.2f} & {contrib:.4f} \\\\")
    print(r"        \midrule")
    print(rf"        \multicolumn{{4}}{{r}}{{Total $T$}} & "
          rf"{T_total:.4f} \\")
    print(r"        \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")
    print("% ==================================================\n")
