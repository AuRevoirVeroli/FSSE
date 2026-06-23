import simpy
import numpy as np
import matplotlib.pyplot as plt

class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes

    def simular(self, n, seed):

        self.tiempos_espera_todos = []

        for i in range(n):
            # Generar numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            self.tiempos_llegadas = self.rng.exponential(scale = 1/self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)
            self.tiempos_espera = np.zeros(self.n_clientes)

            self.__simular_una_replica(i)


    def __simular_una_replica(self, id_replica):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        if id_replica == 0:
            self.tiempos_espera_todos = self.tiempos_espera
        else:
            self.tiempos_espera_todos = np.vstack((self.tiempos_espera_todos, self.tiempos_espera))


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

    def calcular_medias_rodantes(self, w):

        #Calcular proceso medio
        proceso_medio = np.average(self.tiempos_espera_todos, axis=0)

        #Calcular media rodante
        media_rodante = np.zeros(self.n_clientes - w)

        # Caso 1
        for i in range(1,w+1):
            #print(proceso_medio[0:2*i - 1])
            media_rodante[i-1] = np.average(proceso_medio[0:2*i - 1])

        # Caso 2
        for i in range(w+1,self.n_clientes - w +1):
            #print(proceso_medio[i-w-1:i+w])
            media_rodante[i-1] = np.average(proceso_medio[i-w-1:i+w])
        #print(media_rodante)
        self.__plotear_media_rodantes(media_rodante)

    def __plotear_media_rodantes(self, datos):
        # Crear el gráfico de línea
        plt.plot(datos, marker='o', linestyle='-', color='b')

        # Agregar título y etiquetas
        plt.title("Gráfico Medias Rodantes con w = "+ str(w) )
        plt.xlabel('Índice')
        plt.ylabel('Valor')

        # Mostrar el gráfico
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 1/0.8
    n_clientes = 6000
    replicas = 1000
    w = 1

    ### Aproximar valor real con una simulación grande
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)
    modelo.simular(n=replicas, seed=2133)

    for w in [1, 100, 500, 1000]:
        modelo.calcular_medias_rodantes(w)
