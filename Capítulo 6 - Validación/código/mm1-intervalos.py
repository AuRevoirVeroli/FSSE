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

    def get_varianza(self):
        return np.var(self.tiempo_espera_medio, ddof=1)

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

    largo = st.t.ppf(1 - alpha / 2,df=n -1)*np.sqrt(varianza/n)
    #largo = st.norm.ppf(1 - alpha / 2)*np.sqrt(varianza/n)
    return [media - largo, media + largo]

def intervalo_welch(X, Y, alpha):
    n = len(X)
    m = len(Y)

    mediaX = np.average(X)
    mediaY = np.average(Y)

    varianzaX = np.var(X,ddof=1)
    varianzaY = np.var(Y, ddof=1)

    f = np.power(varianzaX/n + varianzaY/m, 2)/( np.power(varianzaX/n,2)/(n-1) +  np.power(varianzaY/m,2)/(m-1) )

    largo = st.t.ppf(1 - alpha / 2,df=f)*np.sqrt(varianzaX/n + varianzaY/m)
    #largo = st.norm.ppf(1 - alpha / 2)*np.sqrt(varianzaX/n + varianzaY/m) # con Normal(0,1)

    return [ mediaX- mediaY - largo, mediaX- mediaY+ largo  ]


if __name__ == "__main__":

    # Parámetros generales
    tasa_llegada = 1
    n_clientes = 200
    alpha = 0.05
    replicas = 100
    tasa_atencion_sistema = 10 / 6
    tasa_atencion_modelo = 1.68

    # Sistema real
    sistema = MM1(tasa_llegada, tasa_atencion_sistema, n_clientes)
    sistema.simular(n=replicas, seed=0)
    datos_sistema = sistema.get_datos()

    # Modelo simulación
    modelo = MM1(tasa_llegada, tasa_atencion_modelo, n_clientes)
    modelo.simular(n=replicas, seed=2133)
    datos_modelo = modelo.get_datos()

    # Intervalo t pareado
    print("== Intervalo t-paired ==")
    IC_t = intervalo_t_pareado(datos_sistema, datos_modelo, alpha)
    print(IC_t)

    # Intervalor Welch
    print("\n== Intervalo de Welch ==")
    IC_welch = intervalo_welch(datos_sistema, datos_modelo, alpha)
    print(IC_welch)

