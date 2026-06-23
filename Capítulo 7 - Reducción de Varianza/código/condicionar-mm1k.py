import simpy
import numpy as np
import scipy.stats as st

class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes, capacidad_sistema):

        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes
        self.capacidad_sistema = capacidad_sistema

        self.rng = None
        self.debug = False

        self.tiempos_llegadas  = None
        self.tiempos_atencion = None

        self.tiempos_espera_ultimo = 0
        self.tiempo_espera = None

        self.en_sistema_ultimo = 0
        self.en_sistema = None


    def simular(self, n, seed, debug = False):

        self.debug = debug
        self.tiempo_espera = np.zeros(n)
        self.en_sistema = np.zeros(n)

        for i in range(n):
            # Generar numero aleatorios
            self.rng = np.random.default_rng(seed=seed + i)

            self.tiempos_llegadas = self.rng.exponential(scale = 1/self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)
            self.tiempos_espera_ultimo = 0
            self.en_sistema_ultimo = 0

            self.__simular_una_replica(i)


    def __simular_una_replica(self, id_replica):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        self.tiempo_espera[id_replica] = self.tiempos_espera_ultimo
        self.en_sistema[id_replica] = self.en_sistema_ultimo

    def __llegadas_clientes(self):

        id_cliente = 0

        while id_cliente < self.n_clientes:

            ## Generación de un nuevo cliente
            tiempo_proxima_llegada = self.rng.exponential(scale=1 / self.tasa_llegada, size=1)
            yield self.env.timeout(tiempo_proxima_llegada)

            ## Chequea si puede entrar al recinto
            if len(self.servidor.queue) + self.servidor.count < self.capacidad_sistema:
                self.env.process(self.__atencion(id_cliente))

                if id_cliente + 1 == self.n_clientes:
                    self.en_sistema_ultimo = len(self.servidor.queue) + self.servidor.count

                if self.debug: print(f"[{self.env.now[0]:.2f}] Cliente {id_cliente} pudo entrar al recinto. En sistema = {len(self.servidor.queue) + self.servidor.count}")
                id_cliente += 1
            else:
                if self.debug: print(f"[{self.env.now[0]:.2f}]  Potencial cliente  NO pudo entrar al recinto.")


    def __atencion(self, id_cliente):

        tiempo_llegada = self.env.now

        with self.servidor.request() as req:
            yield req

            if self.debug: print(f"[{self.env.now[0]:.2f}] Cliente {id_cliente} empieza atención. En sistema = {len(self.servidor.queue) + self.servidor.count}")

            #Guardar tiempo de espera del último cliente que nos interesa
            if id_cliente == self.n_clientes - 1:
                self.tiempos_espera_ultimo = (self.env.now - tiempo_llegada)[0]
                if self.debug : print(f"Cliente {id_cliente} espero {self.tiempos_espera_ultimo}")

            yield self.env.timeout(self.tiempos_atencion[id_cliente])

            if self.debug: print(f"[{self.env.now[0]:.2f}] Cliente {id_cliente} termina atención. En sistema = {len(self.servidor.queue) + self.servidor.count}")

    def get_estimador(self):
        return np.average(self.tiempo_espera)

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True, condicionando= False):

        if condicionando:
            x_barra = np.average(self.en_sistema)/self.tasa_atencion
            s_cuadrado = np.var(self.en_sistema/self.tasa_atencion, ddof=1)
            n = len(self.en_sistema)
            nombre_estimador = "Condicionando por entidades en sistema"
        else:
            x_barra = np.average(self.tiempo_espera)
            s_cuadrado = np.var(self.tiempo_espera, ddof=1)
            n = len(self.tiempo_espera)
            nombre_estimador = "Tiempo de Espera"

        z = st.norm.ppf(1-alpha/2)

        largo_medio = z*np.sqrt(s_cuadrado/n)
        intervalo = [x_barra - largo_medio, x_barra + largo_medio]

        if print_intervalo:
            print("\n-- Intervalo de confianza", nombre_estimador,"--")
            print(f"S^2(n): {s_cuadrado:.3f}, Var: {s_cuadrado/n:.3f}")
            print(f"Intervalo: {x_barra:.3f} +- {largo_medio:.3f}" )

        return intervalo


if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 10/9
    n_clientes = 100
    capacidad_sistema = 10
    repeticiones = [100, 500, 1000, 2000]
    alpha = 0.05

    ### Aproximar valor real con una simulación grande
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes, capacidad_sistema)

    for n in repeticiones:
        print(f"\n\n=== n = {n} ===")
        modelo.simular(n=n, seed=2133, debug  = False)
        modelo.get_intervalo_de_confianza(alpha=alpha, print_intervalo=True, condicionando=False)
        modelo.get_intervalo_de_confianza(alpha=alpha, print_intervalo=True, condicionando=True)
