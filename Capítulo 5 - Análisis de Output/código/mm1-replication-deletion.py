import simpy
import numpy as np
import scipy.stats as st

class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes
        self.ell = 0

    def simular(self, n, seed, ell):

        self.tiempos_espera_medio = []
        self.ell = ell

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

        tiempos_espera_medio_replica = np.average(self.tiempos_espera[self.ell:self.n_clientes])
        self.tiempos_espera_medio.append(tiempos_espera_medio_replica)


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
        return np.average(self.tiempos_espera_medio)

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True):
        x_barra = np.average(self.tiempos_espera_medio)
        s_cuadrado = np.var(self.tiempos_espera_medio, ddof=1)
        n = len(self.tiempos_espera_medio)

        z = st.norm.ppf(1 - alpha / 2)

        largo_medio = z * np.sqrt(s_cuadrado / n)
        intervalo = [x_barra - largo_medio, x_barra + largo_medio]

        if print_intervalo:
            print("{:.3f}".format(x_barra), "+-", "{:.3f}".format(largo_medio))
            # print("[", "{:.2f}".format(intervalo[0]) ,",", "{:.2f}".format(intervalo[1]) ,"]")

        return intervalo

if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 1/0.8
    replicas = 1000

    ### Aproximar valor real con una simulación grande

    for eliminar in [0, 100, 500, 1000, 1500, 2000]:
        n_clientes = eliminar + 2000
        modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)
        modelo.simular(n=replicas, seed=0, ell=eliminar)
        modelo.get_intervalo_de_confianza(alpha=0.05, print_intervalo=True)