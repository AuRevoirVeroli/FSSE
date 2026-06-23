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
    n_clientes = 100
    alpha = 0.05

    tasa_atencion_modelo1 = 10 / 8.8
    tasa_atencion_modelo2 = 10 / 9

    modelo_1 = MM1(tasa_llegada, tasa_atencion_modelo1, n_clientes)
    modelo_2 = MM1(tasa_llegada, tasa_atencion_modelo2, n_clientes)

    replicas = 80
    contador_1_mejor = 0
    total_experimentos = 100

    for i in range(total_experimentos):
        modelo_1.simular(n=replicas, seed=0 + 100*i)
        estimador_1 = modelo_1.get_estimador()

        modelo_2.simular(n=replicas, seed=2133 + 100*i)
        estimador_2 = modelo_2.get_estimador()
        print(f"Experimento {i}: Modelo1 = {estimador_1:.3f}, Modelo2 = {estimador_2:.3f}")

        if estimador_1 < estimador_2:
            contador_1_mejor += 1

    print(f"El Modelo 1 sale ganador (menor tiempo de espera) {contador_1_mejor} veces de {total_experimentos}")

