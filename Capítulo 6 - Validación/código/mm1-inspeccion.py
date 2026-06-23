import simpy
import numpy as np
import scipy.stats as st

class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes

    def simular(self, n, seed):

        self.tiempo_espera_medio = []

        for i in range(n):
            # Generar numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            self.tiempos_llegadas = self.rng.exponential(scale = 1/self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)
            self.tiempos_espera = np.zeros(self.n_clientes)

            self.__simular_una_replica()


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

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True):
        x_barra = np.average(self.tiempo_espera_medio)
        s_cuadrado = np.var(self.tiempo_espera_medio, ddof=1)
        n = len(self.tiempo_espera_medio)

        z = st.norm.ppf(1-alpha/2)

        largo_medio = z*np.sqrt(s_cuadrado/n)
        intervalo = [x_barra - largo_medio, x_barra + largo_medio]

        if print_intervalo:
            print("{:.2f}".format(x_barra), "+-", "{:.2f}".format(largo_medio) )

        return intervalo


if __name__ == "__main__":

    # Parámetros generales
    tasa_llegada = 1
    n_clientes = 200
    alpha = 0.05

    # ===========================
    # Modelo simulación
    # ===========================
    tasa_atencion_modelo = 10 / 5

    modelo = MM1(tasa_llegada, tasa_atencion_modelo, n_clientes)
    modelo.simular(n=100, seed=2133)
    print("Tiempo medio de espera (modelo) = ", "{:.3f}".format(modelo.get_estimador()))
    modelo.get_intervalo_de_confianza(alpha=alpha, print_intervalo=True)

    # ===========================
    # Sistema real -- una réplica y muchas réplicas
    # ===========================
    tasa_atencion_sistema = 10/6

    # Una réplica
    sistema = MM1(tasa_llegada, tasa_atencion_sistema, n_clientes)
    sistema.simular(n=1, seed=53)
    print("Tiempo medio de espera (sistema - una) = ", "{:.3f}".format(sistema.get_estimador()))

    # Muchas réplicas
    sistema.simular(n=100, seed=2133)
    print("Tiempo medio de espera (sistema - muchas) = ", "{:.3f}".format(sistema.get_estimador()))
    sistema.get_intervalo_de_confianza(alpha=alpha, print_intervalo=True)