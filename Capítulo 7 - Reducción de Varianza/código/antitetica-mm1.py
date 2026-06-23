import simpy
import numpy as np
import scipy.stats as st

class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes

    def simular(self, n, seed, variables_antiteticas = False):

        self.tiempo_espera_medio_par = np.zeros(n)
        self.tiempo_espera_medio_impar = np.zeros(n)

        for i in range(2*n):
            # Generar tiempos aleatorios
            if variables_antiteticas:
                self.__generar_tiempos_antiteticos(seed + i)
            else:
                self.__generar_tiempos_independientes(seed + i)

            # Inicializar array tiempos de espera
            self.tiempos_espera = np.zeros(self.n_clientes)

            # Simular una réplica
            self.__simular_una_replica(i)

        self.tiempo_espera_medio = (self.tiempo_espera_medio_par + self.tiempo_espera_medio_impar)/2

    def __simular_exponencial(self, u_n, tasa):
        return - np.log(u_n) / tasa

    def __generar_tiempos_independientes(self, seed):
        self.rng = np.random.default_rng(seed=seed)

        # Generar Uniformes(0,1)
        u_llegadas = self.rng.random(size=self.n_clientes)
        u_atencion = self.rng.random(size=self.n_clientes)

        # Método transformada inversa para generar tiempos exponenciales
        self.tiempos_llegadas = self.__simular_exponencial(u_llegadas, self.tasa_llegada)
        self.tiempos_atencion = self.__simular_exponencial(u_atencion, self.tasa_atencion)

    def __generar_tiempos_antiteticos(self,seed):

        if seed%2 == 1:
            self.__generar_tiempos_independientes(seed)
        else:
            # Ocupo U(0,1) de réplica anterior
            new_seed = seed -1
            self.rng = np.random.default_rng(seed=new_seed)

            # Generar  1 - U(0,1)
            u_llegadas = 1 - self.rng.random(size=self.n_clientes)
            u_atencion = 1 - self.rng.random(size=self.n_clientes)

            # Método transformada inversa para generar tiempos exponenciales
            self.tiempos_llegadas = self.__simular_exponencial(u_llegadas, self.tasa_llegada)
            self.tiempos_atencion = self.__simular_exponencial(u_atencion, self.tasa_atencion)

    def __simular_una_replica(self, index):

        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        num = int(np.floor(index / 2))
        if index%2 == 0:
            # Guardar para los casos impare
            self.tiempo_espera_medio_impar[num] = np.mean(self.tiempos_espera)
        else :
            # Guardar para los casos pares
            self.tiempo_espera_medio_par[num] = np.mean(self.tiempos_espera)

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
        s_cuadrado = np.var(self.tiempo_espera_medio, ddof=1)
        n = len(self.tiempo_espera_medio)
        return s_cuadrado/n

    def get_intervalo_de_confianza(self, alpha, print_intervalo=True):
        x_barra = np.average(self.tiempo_espera_medio)
        s_cuadrado = np.var(self.tiempo_espera_medio, ddof=1)
        n = len(self.tiempo_espera_medio)

        z = st.norm.ppf(1-alpha/2)

        largo_medio = z*np.sqrt(s_cuadrado/n)
        intervalo = [x_barra - largo_medio, x_barra + largo_medio]

        if print_intervalo:
            print("{:.3f}".format(x_barra), "+-", "{:.3f}".format(largo_medio) )


        return intervalo


if __name__ == "__main__":

    #Parámetros de la simulación
    tasa_llegada = 1
    tasa_atencion = 10/9
    n_clientes = 25
    replicas = [50, 100, 500, 1000, 5000]
    alpha = 0.05
    #replicas = [100]
    variables_antiteticas = True

    ### Crear modelo de simulación
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)

    ### Variables Independientes
    print("\n--- Variables Independientes ---")
    for n in replicas:
        modelo.simular(n=n, seed=1, variables_antiteticas=False)
        estimador = modelo.get_estimador()
        varianza = modelo.get_varianza()
        s2 = varianza*n
        print("n = ", n, "\tEstimador = ", "{:.5f}".format(estimador),"\tS^2(n) = ", "{:.5f}".format(s2), "\tVarianza = ", "{:.5f}".format(varianza))
        #modelo.get_intervalo_de_confianza(alpha, print_intervalo=True)

    ### Variables Antiteticas
    print("\n--- Variables Antitéticas ---")
    for n in replicas:
        modelo.simular(n=n, seed=1, variables_antiteticas=True)
        estimador = modelo.get_estimador()
        varianza = modelo.get_varianza()
        s2 = varianza * n
        print("n = ", n, "\tEstimador = ", "{:.5f}".format(estimador),"\tS^2(n) = ", "{:.5f}".format(s2), "\tVarianza = ", "{:.5f}".format(varianza))
        #modelo.get_intervalo_de_confianza(alpha, print_intervalo=True)