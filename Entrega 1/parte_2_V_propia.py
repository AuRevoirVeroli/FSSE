import pandas as pd
import numpy as np
from scipy.stats import chi2, kstest
from tests import (aplicar_kruskal_paso_2, chequeos_robustez_preferencial, 
                   mostrar_histograma_comparativo, aplicar_kruskal_comparacion_tipo,
                   aplicar_test_ks_uniforme, construir_intervalos_poisson,
                   contar_datos_discreto, calcular_T_poisson,
                   aplicar_chi2_poisson_desde_conteos)
from P2_latex import (reportar_kruskal_dias_latex, reportar_kruskal_tipos_latex,
                      reportar_descriptivas_tipos_latex, reportar_intervalos_chi2_latex,
                      reportar_chi2_poisson_latex)



"""
Parte 2 de la tarea: Análisis del proceso de llegada de un call center.
 
Contexto
--------
Se tienen tiempos de llegada de clientes (normales y preferentes) durante r días
de operación, dentro de una ventana horaria [HORA_APERTURA, HORA_CIERRE).
Se desea verificar, siguiendo el procedimiento del Capítulo 3 del curso
(Análisis de Input, "Proceso Poisson en r días"), si el proceso de llegada
es un proceso Poisson NO homogéneo con tasa constante por hora, distinto
para cada tipo de cliente.
 
Incisos implementados
---------------------
a) Kruskal-Wallis entre los r días (por tipo de cliente)
   → Paso 2 del procedimiento: ¿todos los días siguen el mismo proceso?
b) Kruskal-Wallis entre tipos de cliente
   → ¿los procesos normal y preferente son diferentes entre sí?
c) Chi-cuadrado sobre el conteo diario de llegadas (por tipo)
   → Paso 1 del procedimiento: ¿los conteos diarios distribuyen Poisson(\lambda)?
d) K-S de los tiempos de llegada contra Uniforme(0, T)
   → Paso 3.1: se espera RECHAZAR para confirmar que NO es homogéneo global.
e) K-S de los tiempos por hora contra Uniforme(h·60, 60)
   → Paso 3.1 aplicado a subintervalos: se espera NO rechazar por hora,
     lo que confirma tasa constante dentro de cada hora.
 
Formato de entrada
------------------
Los archivos CSV en ./DatosInput/ contienen columnas:
    Dia            (entero, identificador del día)
    Minuto_Llegada (entero, minuto del día en que llegó el cliente)
"""

# =========================================================
# CARGA DE DATOS
# =========================================================
def cargar_llegadas(direccion_archivo: str, tipo: str):
    """
    Carga los tiempos de llegada desde un CSV.
 
    Parameters
    ----------
    direccion_archivo : str
        Ruta al archivo CSV con columnas 'Dia' y 'Minuto_Llegada'.
    tipo : str
        - "modular": devuelve una lista de arrays, uno por día (para tests
          que comparan día contra día, como Kruskal-Wallis).
        - "conjunto": devuelve un único array con TODOS los tiempos mezclados
          (para tests sobre la muestra agregada, como K-S).
 
    Returns
    -------
    list[np.ndarray] | np.ndarray
        Estructura que depende del parámetro `tipo`.
    """
    # Leer archivo
    df = pd.read_csv(direccion_archivo)  # columnas: 'Dia', 'Minuto_Llegada'

    if tipo == "modular":
        # Agrupa por día y crea una lista de arrays
        grupos = [grupo["Minuto_Llegada"].values for _, grupo in df.groupby("Dia")]
        
        return grupos
    
    elif tipo == "conjunto":
        return df["Minuto_Llegada"].values
    
# =========================================================
# MAIN: ejecución por inciso
# =========================================================
if __name__ == "__main__":
    # --- Parámetros del problema ---
    HORA_APERTURA = 9
    HORA_CIERRE = 21
    MIN_INICIO = HORA_APERTURA * 60     # 540 (minuto en que abre)
    MIN_FIN = HORA_CIERRE * 60          # 1260 (minuto en que cierra)
    DURACION_DIA_MIN = MIN_FIN - MIN_INICIO   # 720 (duración total del día en min)
    
    # --- Parámetros estadísticos ---
    significancia = 0.05
    
    # --- Rutas de los datos de entrada ---
    tipos = {"normal": "./DatosInput/registro_llegadas_normales.csv",
             "preferencial": "./DatosInput/registro_llegadas_preferentes.csv"}
    
    # --- Selectores de inciso (activar el que se quiera ejecutar) ---
    inciso_a = False
    inciso_b = False
    inciso_c = True
    inciso_d = False
    inciso_e = False

    # --- Selectores de inciso latex (activar el que se quiera ejecutar) ---
    inciso_a_latex = False
    inciso_b_latex = False
    inciso_c_latex = False
    inciso_d_latex = False
    inciso_e_latex = False

    # --- Carga base: lista de arrays, uno por día, para cada tipo de cliente ---
    # Se usa formato "modular" porque todos los incisos necesitan separar por día.
    # Para los incisos que requieren la muestra agregada, se usa np.concatenate.
    grupos_normal = cargar_llegadas(tipos["normal"], "modular")
    grupos_preferente = cargar_llegadas(tipos["preferencial"], "modular")

    # Para este test necesitamos las dos muestras agregadas
    llegadas_normal_agregada = cargar_llegadas(tipos["normal"], "conjunto")
    llegadas_preferentes_agregada = cargar_llegadas(tipos["preferencial"], "conjunto")

    # Validar si es que los tiempos de llegada para todos los clientes de un 
    # mismo tipo provienen de la misma distribución. Paso
    if inciso_a:
        print("\n% ==================================================")
        print("Inicio: Inciso a")
        print("% ==================================================\n")
        # Salida consola (tus prints actuales, para ver en vivo)
        # Imprimir resultados del test sobre los clientes normales
        aplicar_kruskal_paso_2("normal", grupos_normal, significancia)

        # Imprimir resultados del test sobre los clientes preferenciales
        aplicar_kruskal_paso_2("preferencial", grupos_preferente, significancia)

        # Chequeos de robustez sobre el rechazo marginal
        chequeos_robustez_preferencial(
            grupos_preferente,
            significancia=significancia,
            guardar_fig="./figuras/conteos_diarios_preferencial.png"
        )

        if inciso_a_latex:
            # Salida LaTeX para el informe
            reportar_kruskal_dias_latex(
                {"Normal": grupos_normal, "Preferencial": grupos_preferente},
                significancia
            )

        print("\n% ==================================================")
        print("Fin: Inciso a")
        print("% ==================================================\n")

    # Validar si es que los tiempos de llegada de cada tipo de cliente 
    # distribuyen de la misma forma. Paso 
    if inciso_b:
        print("\n% ==================================================")
        print("Inicio: Inciso b")
        print("% ==================================================\n")
        # Inspección visual previa al test
        mostrar_histograma_comparativo(llegadas_normal_agregada, 
                                       llegadas_preferentes_agregada, 
                                       "./figuras/histograma_tipos.png")

        # Test formal
        grupos = [llegadas_normal_agregada, llegadas_preferentes_agregada]
        aplicar_kruskal_comparacion_tipo(grupos, significancia)

        if inciso_b_latex:
            # Salidas LaTeX para el informe
            reportar_kruskal_tipos_latex(
                llegadas_normal_agregada, llegadas_preferentes_agregada, 
                significancia
            )
            reportar_descriptivas_tipos_latex(
                llegadas_normal_agregada, llegadas_preferentes_agregada
            )
        print("\n% ==================================================")
        print("Fin: Inciso b")
        print("% ==================================================\n")
    
    # verificar mediante un test de hipótesis que la cantidad de llamadas recibidas 
    # en un día sigue una distribución de Poisson y estimar la tasa correspondiente.
    if inciso_c:
        print("\n% ==================================================")
        print("Inicio: Inciso c")
        print("% ==================================================\n")
        resultados_chi2 = []   # acumula para la tabla resumen al final
        for tipo, grupos in [("normal", grupos_normal), ("preferencial", grupos_preferente)]:
            r = len(grupos)                                         # número de días
            conteos_diarios = np.array([len(g) for g in grupos])    # n_i por día

            # lambda = MLE de Poisson = media muestral de los conteos diarios
            landa_hat = conteos_diarios.mean()

            print(f"\n{'='*55}")
            print(f"Tipo: {tipo} | r = {r} días | α̂ = {landa_hat:.4f} llegadas/día")
            print(f"{'='*55}")

            # Bins adaptativos con n*p_j >= 5 garantizado
            intervalos = construir_intervalos_poisson(landa_hat, r, min_esperado=5)
            print(f"k = {len(intervalos)} intervalos (tras agrupar colas)\n")

            # Observados
            N = contar_datos_discreto(conteos_diarios, intervalos)
            assert N.sum() == r, "No se contabilizaron todos los días"

            # Estadístico y grados de libertad
            T = calcular_T_poisson(N, intervalos, landa_hat)
            k = len(intervalos)
            m = 1                     # un parámetro estimado (alpha)
            df = k - m - 1            # grados de libertad
            pvalue = 1 - chi2.cdf(T, df)

            print(f"\nT = {T:.4f} | df = {df} | p-value = {pvalue:.4f}")

            # Interpretación — se advierte si df es inválido (muy pocos bins)
            if df <= 0:
                print("⚠️  df <= 0: muy pocos intervalos. El test no es válido.")
                print("    Baja min_esperado o consigue más días de datos.")
            elif pvalue < significancia:
                print(f"[{tipo}] Se RECHAZA H0: los conteos NO distribuyen Poisson")
            else:
                print(f"[{tipo}] No se rechaza H0: conteos ~ Poisson({landa_hat:.2f}) ✓")

            # --- Acumular para reporte LaTeX ---
            resultados_chi2.append({
                'tipo': tipo, 'r': r, 'lambda_hat': landa_hat,
                'k': k, 'df': df, 'T': T, 'pvalue': pvalue
            })

            if inciso_c_latex:
                # --- Tabla detallada de intervalos para este tipo ---
                reportar_intervalos_chi2_latex(tipo, intervalos, N, landa_hat, r)
        if inciso_c_latex:
            # --- Tabla resumen comparativa entre tipos ---
            reportar_chi2_poisson_latex(resultados_chi2, significancia)

        print("\n% ==================================================")
        print("Inicio: Inciso c")
        print("% ==================================================\n")

    # Verificar mediante test de hipótesis que el proceso de llegada para cada tipo de
    # cliente no es un proceso Poisson homogeneo.
    if inciso_d:
        print("\n% ==================================================")
        print("Inicio: Inciso d")
        print("% ==================================================\n")
        # aplicamos el paso 3.1 del curso a cada tipo de cliente
        print("Clientes normales")
        aplicar_test_ks_uniforme(llegadas_normal_agregada, 
                                 MIN_INICIO, DURACION_DIA_MIN, 
                                 significancia, "normal")

        print("Clientes preferenciales")
        aplicar_test_ks_uniforme(llegadas_preferentes_agregada, 
                                 MIN_INICIO, DURACION_DIA_MIN, 
                                 significancia, "preferencial")

        print("% ==================================================")
        print("Fin: Inciso d")
        print("% ==================================================\n")

    # Verificar, mediante un test de hipótesis, que el proceso de llegada por hora para un
    # mismo tipo de cliente si es un proceso Poisson homogéneo. Estimar la tasa correspondiente,
    # donde la tasa se mide como el número de llamadas por hora.
    if inciso_e:
        print("\n% ==================================================")
        print("Inicio: Inciso e")
        print("% ==================================================\n")
        horas = range(HORA_APERTURA, HORA_CIERRE)   # 9..20 → 12 horas

        resultados_por_tipo = {}

        for tipo, grupos in [("normal", grupos_normal),
                            ("preferencial", grupos_preferente)]:
            print(f"\n{'='*70}")
            print(f"Tipo: {tipo}")
            print(f"{'='*70}")

            r = len(grupos)
            todos_tiempos = np.concatenate(grupos)
            filas = []

            for h in horas:
                inicio, fin = h * 60, (h + 1) * 60

                # --- (1) Tiempos dentro de la hora para K-S ---
                tiempos_hora = todos_tiempos[(todos_tiempos >= inicio) &
                                            (todos_tiempos < fin)]
                n_h = len(tiempos_hora)

                # --- (2) Conteos por día en esta hora: para chi-cuadrado y λ̂ ---
                conteos_por_dia = np.array([
                    np.sum((g >= inicio) & (g < fin)) for g in grupos
                ])
                lambda_hat = conteos_por_dia.mean()

                # --- Test K-S: ¿tiempos uniformes dentro de la hora? ---
                if n_h > 0:
                    D, p_ks = kstest(tiempos_hora, 'uniform',
                                     args=(inicio, 60))
                    D_crit = 1.36 / np.sqrt(n_h)   # valor crítico aproximado, α=0.05
                else:
                    D, p_ks, D_crit = np.nan, np.nan, np.nan

                # --- Test χ² Poisson: ¿conteos por hora ~ Poisson(λ̂)? ---
                res_chi2 = aplicar_chi2_poisson_desde_conteos(
                    conteos=conteos_por_dia,
                    tipo_cliente=f"{tipo} hora {h:02d}",
                    significancia=significancia,
                    verbose=False,
                )
                T = res_chi2['T']
                p_chi2 = res_chi2['p_value']
                df = res_chi2['df']
                valido_chi2 = res_chi2['valido']

                filas.append({
                    'hora': h, 'n_h': n_h, 'lambda_hat': lambda_hat,
                    'D': D, 'D_crit': D_crit, 'p_ks': p_ks,
                    'T': T, 'df': df, 'p_chi2': p_chi2,
                })

                # Print resumen en consola
                print(f"\nHora {h:02d}:00 - {h+1:02d}:00   n = {n_h:5d}   "
                    f"λ̂ = {lambda_hat:7.3f} llegadas/hora")
                print(f"  K-S uniforme:  D = {D:.4f} (crít ≈ {D_crit:.4f})   "
                    f"p = {p_ks:.4g}   "
                    f"→ {'rechaza' if p_ks < significancia else 'no rechaza'}")
                print(f"  χ² Poisson:    T = {T:.4f} df = {df}   "
                    f"p = {p_chi2:.4g}   "
                    f"→ {'rechaza' if p_chi2 < significancia else 'no rechaza'}")

            # Check de consistencia: suma de λ̂ por hora vs α̂ global
            suma_lambdas = sum(f['lambda_hat'] for f in filas)
            print(f"\n  Σ λ̂_h = {suma_lambdas:.4f}   "
                f"(debe coincidir con α̂ del inciso c)")

            resultados_por_tipo[tipo] = filas

        print("\n% ==================================================")
        print("Fin: Inciso e")
        print("% ==================================================\n")

