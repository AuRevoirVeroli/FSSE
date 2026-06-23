import simpy
import numpy as np
import scipy.stats as st

class MMC():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes, servidores = 1):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes
        self.num_servidores = servidores

    def simular(self, n, seed, cambiar_orden=False):

        self.tiempo_espera_medio = []

        for i in range(n):
            # Generar numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            if cambiar_orden:
                #Se cambia el orden de cómo se generan las v.a. Esto rompe la sincronización de números aleatorios
                self.tiempos_atencion = self.rng.exponential(scale=1 / self.tasa_atencion, size=self.n_clientes)
                self.tiempos_llegadas = self.rng.exponential(scale=1 / self.tasa_llegada, size=self.n_clientes)
            else:
                self.tiempos_llegadas = self.rng.exponential(scale=1 / self.tasa_llegada, size=self.n_clientes)
                self.tiempos_atencion = self.rng.exponential(scale=1 / self.tasa_atencion, size=self.n_clientes)

            self.tiempos_espera = np.zeros(self.n_clientes)

            self.__simular_una_replica()


    def __simular_una_replica(self):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=self.num_servidores)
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

    def get_datos(self):
        return  np.array(self.tiempo_espera_medio)

def intervalo_t_pareado(X, Y, alpha):
    n = len(X)
    if n != len(Y):
        print("Error los datos tienes que ser del mismo largo")
        return False

    Z= X-Y
    media = np.average(Z)
    varianza = np.var(Z,ddof=1)

    largo = st.norm.ppf(1 - alpha / 2)*np.sqrt(varianza/n) # con Normal(0,1)
    return [media - largo, media + largo]

if __name__ == "__main__":

    # Parámetros generales
    tasa_llegada = 1
    n_clientes = 200
    alpha = 0.05
    tasa_atencion_1 = 10/ 9
    tasa_atencion_2 = 5/ 9
    #tasa_atencion_2 = 4.93/9 # Los sistemas son equivalentes (?)

    for replicas in [100, 500, 1000]:
        print("\n=== Replicas: ", replicas, "===")
        for seed in [0, -1, 2133]:
            # Modelo MM1
            sistema = MMC(tasa_llegada, tasa_atencion_1, n_clientes, servidores=1)
            sistema.simular(n=replicas, seed=0)
            datos_modelo1 = sistema.get_datos()

            # Modelo MM2
            modelo = MMC(tasa_llegada, tasa_atencion_2, n_clientes, servidores=2)

            if seed == -1:
                ##Tratando de ocupar números aleatorios comunes incorrectamente
                modelo.simular(n=replicas, seed=0, cambiar_orden=True)
            else:
                ## Ocupando números aleatorios comunes de forma correcta
                modelo.simular(n=replicas, seed=seed, cambiar_orden=False)

            datos_modelo2 = modelo.get_datos()

            IC_t = intervalo_t_pareado(datos_modelo1, datos_modelo2, alpha)
            largo_medio = (IC_t[1] - IC_t[0])/2

            if seed == 0:
                print("NAC correcto   -- Intervalo:",IC_t, "largo_medio:", largo_medio)
            elif seed == -1:
                print("NAC incorrecto -- Intervalo:", IC_t, "largo_medio:", largo_medio)
            else:
                print("Sim. Ind.      -- Intervalo:",IC_t, "largo_medio:", largo_medio)

