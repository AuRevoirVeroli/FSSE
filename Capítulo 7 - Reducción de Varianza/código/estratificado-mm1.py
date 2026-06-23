import simpy
import numpy as np
import scipy.stats as st
from scipy.stats import uniform


class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes, prob_dia):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes
        self.prob_dia = prob_dia
        self.dia_tipo_1 = 0

    def simular(self, n, seed, tipo = "independiente"):

        self.tiempo_espera_medio = []
        self.dia_tipo_1 = 0

        # Seleccionar dia tipo
        if      tipo != "independiente":    dia_tipo = tipo

        for i in range(n):
            # Iniciar generador de días aleatorios numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            if tipo == "independiente":
                dia_tipo = self.__definir_dia_tipo()
                self.dia_tipo_1 += dia_tipo

            self.tiempos_llegadas = self.rng.exponential(scale=1 / self.tasa_llegada[dia_tipo], size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)
            self.tiempos_espera = np.zeros(self.n_clientes)

            self.__simular_una_replica()


    def __definir_dia_tipo(self):
        u = self.rng.uniform(0, 1)
        acumulado = 0
        for i in range(len(self.prob_dia)):
            acumulado += self.prob_dia[i]
            if u <= acumulado:
                return i

    def __simular_una_replica(self):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        self.tiempo_espera_medio.append(np.mean(self.tiempos_espera))

    def __llegadas_clientes(self):
        for id_cliente in range(self.n_clientes):

            yield self.env.timeout(self.tiempos_llegadas[id_cliente])

            self.env.process(self.__atencion(id_cliente))

    def __atencion(self, id_cliente):

        tiempo_llegada = self.env.now

        with self.servidor.request() as req:
            yield req

            self.tiempos_espera[id_cliente] = self.env.now - tiempo_llegada

            yield self.env.timeout(self.tiempos_atencion[id_cliente])

    def get_estimador(self):
        return np.average(self.tiempo_espera_medio)

    def get_s_cuadrado(self):
        return np.var(self.tiempo_espera_medio, ddof=1)

    def get_dias_tipo_utilizados(self, n):
        return np.array([n - self.dia_tipo_1 , self.dia_tipo_1])


if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada =  np.array( [1, 0.8] )
    tasa_atencion = 10/9
    n_clientes = 5000
    prob_dia = np.array( [0.3, 0.7])
    alpha = 0.05
    replicas = [20, 50, 100, 200]

    ## Crear modelo de simualción
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes, prob_dia)

    ## Estimador Independiente
    print("== Estimador Independiente ==")
    for n in replicas:
        modelo.simular(n=n, seed=2133, tipo="independiente")
        estimador_independiente = modelo.get_estimador()
        var_independiente = modelo.get_s_cuadrado()/n
        ni_independiente = modelo.get_dias_tipo_utilizados(n)

        print("n = ", n , "\tx_barra = ", "{:.3f}".format(estimador_independiente),
            "\t var = ", "{:.4f}".format(var_independiente),
              "\t ni(muestral) = ", ni_independiente
            )

    ## Estimador Estratificado
    print("\n== Estimador Estratificado Proporcional ==")
    for n in replicas:
        estimador = []
        s2 = []
        for i in range(len(prob_dia)):
            ni = int(n*prob_dia[i])
            modelo.simular(n=ni, seed=2133, tipo=i)
            estimador.append( modelo.get_estimador() )
            s2.append( modelo.get_s_cuadrado() )

        estimador = np.array(estimador)
        s2 = np.array(s2)
        estimador_estratificado = np.dot(estimador,prob_dia)
        var_estratificado = np.dot(s2,prob_dia)/n

        print("n = ", n , "\tx_barra = ", "{:.3f}".format(estimador_estratificado),
              "\t var = ", "{:.4f}".format(var_estratificado),
              "\t ni =", n * prob_dia
              )


    ## Estimador Estratificado optimizado
    print("\n== Estimador Estratificado Optimizado ==")
    # Calcular n* ocupando las últimas estimaciones de varianza
    s = np.sqrt(s2)
    sum_ps = np.dot(s,prob_dia)
    print("s2_i(",n,"):", s2)

    for n in replicas:
        n_opt = n*prob_dia*s/sum_ps
        n_opt = np.round(n_opt,0).astype(int)

        estimador = []
        s2 = []

        for i in range(len(prob_dia)):
            modelo.simular(n=n_opt[i], seed=2133, tipo=i)
            estimador.append(modelo.get_estimador())
            s2.append(modelo.get_s_cuadrado())

        estimador = np.array(estimador)
        s2 = np.array(s2)
        estimador_opt = np.dot(estimador, prob_dia)
        var_opt = np.sum(s2*np.power(prob_dia,2)/n_opt)

        print("n = ", n, "\tx_barra = ", "{:.3f}".format(estimador_opt),
              "\t var = ", "{:.4f}".format(var_opt),
              "\tni* =", n_opt
              )