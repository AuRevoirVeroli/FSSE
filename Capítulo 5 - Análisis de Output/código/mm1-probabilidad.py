import simpy
import numpy as np
import scipy.stats as st


class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes

    def simular(self, n, seed):

        self.tiempo_espera_maximo_todos = np.zeros(n)

        for i in range(n):
            # Generar numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            self.tiempos_llegadas = self.rng.exponential(scale = 1/self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)
            self.tiempos_espera_maximo = 0

            self.__simular_una_replica(i)

            print("Replica ", i,": ", self.tiempos_espera_maximo)


    def __simular_una_replica(self, id):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        self.tiempo_espera_maximo_todos[id] = self.tiempos_espera_maximo



    def __llegadas_clientes(self):
        for id_cliente in range(self.n_clientes):

            yield self.env.timeout(self.tiempos_llegadas[id_cliente])

            self.env.process(self.__atencion(id_cliente))

    def __atencion(self, id_cliente):

        tiempo_llegada = self.env.now

        with self.servidor.request() as req:
            yield req

            tiempos_espera = self.env.now - tiempo_llegada
            self.tiempos_espera_maximo = max(tiempos_espera, self.tiempos_espera_maximo)

            yield self.env.timeout(self.tiempos_atencion[id_cliente])

    def get_estimador(self, max_tiempo):
        self. metrica = (self.tiempo_espera_maximo_todos >= max_tiempo).astype(int)
        return np.average(self. metrica)

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True):
        p_estimador = np.average(self. metrica)
        s_cuadrado = p_estimador*(1-p_estimador)
        n = len(self.tiempo_espera_maximo_todos)

        z = st.norm.ppf(1-alpha/2)

        largo_medio = z*np.sqrt(s_cuadrado/n)
        intervalo = [p_estimador - largo_medio, p_estimador + largo_medio]

        if print_intervalo:
            print("\t IC: {:.3f}".format(p_estimador), "+-", "{:.3f}".format(largo_medio) )
            #print("[", "{:.2f}".format(intervalo[0]) ,",", "{:.2f}".format(intervalo[1]) ,"]")

        return intervalo



if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 1/0.9
    n_clientes = 50
    alpha = 0.05
    repeticiones = 1000

    ### Aproximar valor real con una simulación grande
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)
    modelo.simular(n=repeticiones, seed=2133)

    print("=== Probabilidad estimada para el tiempo de espera máximo ===")
    for tiempo_maximo_metrica in [5,7,10]:
        probabilidad_estimada = modelo.get_estimador(tiempo_maximo_metrica)
        print("Mayor a", tiempo_maximo_metrica, ":",  probabilidad_estimada)
        modelo.get_intervalo_de_confianza(alpha=alpha, print_intervalo=True)
