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
            self.simular_nueva_replica(seed+i)

    def simular_nueva_replica(self, nueva_seed):
        self.rng = np.random.default_rng(seed=nueva_seed)

        self.tiempos_llegadas = self.rng.exponential(scale=1 / self.tasa_llegada, size=self.n_clientes)
        self.tiempos_atencion = self.rng.exponential(scale=1 / self.tasa_atencion, size=self.n_clientes)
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

    def get_s_cuadrado(self):
        return np.var(self.tiempo_espera_medio)

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True):
        x_barra = np.average(self.tiempo_espera_medio)
        s_cuadrado = np.var(self.tiempo_espera_medio, ddof=1)
        n = len(self.tiempo_espera_medio)

        z = st.t.ppf(1 - alpha / 2, df=n - 1)

        largo_medio = z*np.sqrt(s_cuadrado/n)
        intervalo = [x_barra - largo_medio, x_barra + largo_medio]

        if print_intervalo:
            print("{:.2f}".format(x_barra), "+-", "{:.2f}".format(largo_medio) )
            #print("[", "{:.2f}".format(intervalo[0]) ,",", "{:.2f}".format(intervalo[1]) ,"]")

        return intervalo

def procedimiento_analitico(modelo, n0, alpha, gamma_ajustado, seed = 0):
    print("\n\n == Procedimiento Analítico ==")

    modelo.simular(n=n0, seed=seed)
    media_n0 = modelo.get_estimador()
    var_n0 = modelo.get_s_cuadrado()

    print("X(n0) = ", media_n0, " S2(n0) = ", var_n0)

    n = n0
    valor = 1000

    while valor > gamma_ajustado:
        t = st.t.ppf(1 - alpha / 2, df=n - 1)
        valor = t * np.sqrt(var_n0 / n) / media_n0

        #print("n = ", n, "t =", t, "valor", valor, "gamma´", gamma_ajustado)
        n = n + 1

    print("n = ", n-1)

    return n-1

def metodo_secuencial(modelo, n0, alpha, gamma_ajustado, seed = 0):

    print("\n\n == Método secuencial ==")
    n = n0

    #Primera simulación
    modelo.simular(n=n, seed=seed)
    intervalo = modelo.get_intervalo_de_confianza(alpha, False)
    estimador = modelo.get_estimador()
    largo_medio = (intervalo[1] - intervalo[0]) / 2
    valor = largo_medio / estimador

    while valor > gamma_ajustado:
        n = n + 1
        modelo.simular_nueva_replica(seed + n)
        intervalo = modelo.get_intervalo_de_confianza(alpha, False)
        estimador = modelo.get_estimador()
        largo_medio = (intervalo[1] - intervalo[0]) / 2

        valor = largo_medio / estimador

        #print("n = ", n, "valor", valor)

    media_n = modelo.get_estimador()
    var_n = modelo.get_s_cuadrado()

    print("X(",n,") = ", media_n, " S2(",n,") = ", var_n)
    print("n = ", n)

    return n

if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 1/0.9
    n_clientes = 25
    alpha = 0.05
    gamma = 0.1
    gamma_ajustado = gamma/(gamma + 1)
    n0 = 10

    seed_experimentos = 2133

    # Modelo simulación MM1
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)

    #Metodo con fórmula
    n = procedimiento_analitico(modelo, n0, alpha, gamma_ajustado, seed = seed_experimentos)
    modelo.simular(n=n, seed=seed_experimentos)
    modelo.get_intervalo_de_confianza(alpha)

    #Metodo secuencial
    n = metodo_secuencial(modelo,n0, alpha, gamma_ajustado, seed = seed_experimentos)
    modelo.get_intervalo_de_confianza(alpha)




