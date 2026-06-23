import simpy
import numpy as np
import scipy.stats as st
from docplex.cp.expression import pretty_print


class MM1():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes

    def simular(self, n, seed, nc):

        #Inicializar var_control y estimador
        self.tiempo_espera_medio = np.zeros(n)

        self.var_control_llegadas = np.zeros(n)
        self.var_control_atenciones = np.zeros(n)

        for i in range(n):
            # Generar tiempos aleatorios
            self.rng = np.random.default_rng(seed=seed+i)

            self.tiempos_llegadas = self.rng.exponential(scale=1 / self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale=1 / self.tasa_atencion, size=self.n_clientes)

            # Crear variable de control
            self.var_control_llegadas[i] = np.mean(self.tiempos_llegadas)
            self.var_control_atenciones[i] = np.mean(self.tiempos_atencion[:-1])

            # Inicializar array tiempos de espera
            self.tiempos_espera = np.zeros(self.n_clientes)

            # Simular una réplica
            self.__simular_una_replica(i)

        #Calcular datos para estimador de control
        self.__calcular_c_optimo(nc)
        self.tiempos_espera_control_llegadas = self.tiempo_espera_medio + self.c_optimo_llegadas * (self.var_control_llegadas - 1/self.tasa_llegada)
        self.tiempos_espera_control_atenciones = self.tiempo_espera_medio + self.c_optimo_atencion * (self.var_control_atenciones - 1/self.tasa_atencion)

        self.tiempos_espera_control_conjunto = self.tiempo_espera_medio \
                                               + self.c_optimo_llegadas * (self.var_control_llegadas - 1 / self.tasa_llegada) \
                                               + self.c_optimo_atencion * (self.var_control_atenciones - 1 / self.tasa_atencion)

    def __simular_una_replica(self, index):

        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=1)
        self.env.process(self.__llegadas_clientes())
        self.env.run()

        self.tiempo_espera_medio[index] = np.mean(self.tiempos_espera)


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

    def __calcular_c_optimo(self, nc):
        # Estimar covarianza y c_optimo llegadas
        self.covarianza_llegadas = np.cov(self.tiempo_espera_medio[:nc], self.var_control_llegadas[:nc])[0][1]
        varianza_llegadas = 1/(np.power(tasa_llegada,2)  * self.n_clientes)
        self.c_optimo_llegadas = -self.covarianza_llegadas / varianza_llegadas

        # Estimar covarianza y c_optimo atención
        self.covarianza_atencion = np.cov(self.tiempo_espera_medio[:nc], self.var_control_atenciones[:nc])[0][1]
        varianza_atencion = 1 / (np.power(tasa_atencion,2) * (self.n_clientes-1) )
        self.c_optimo_atencion= -self.covarianza_atencion / varianza_atencion

        print("Cov_llegadas =", "{:.3f}".format(self.covarianza_llegadas), "\t Cov_atencion =", "{:.3f}".format(self.covarianza_atencion))

    def get_estimador_varianza(self):
        estimador = np.average(self.tiempo_espera_medio)
        s_cuadrado = np.var(self.tiempo_espera_medio, ddof=1)
        n = len(self.tiempo_espera_medio)
        return (estimador, s_cuadrado/n)

    def get_estimador_varianza_control(self, tipo_var_control, nc):

        if tipo_var_control == "llegadas":
            estimador = np.average(self.tiempos_espera_control_llegadas[nc:])
            s_cuadrado = np.var(self.tiempos_espera_control_llegadas[nc:], ddof=1)
            n = len(self.tiempos_espera_control_llegadas[nc:])
        else:
            estimador =  np.average(self.tiempos_espera_control_atenciones[nc:])
            s_cuadrado = np.var(self.tiempos_espera_control_atenciones[nc:], ddof=1)
            n = len(self.tiempos_espera_control_atenciones[nc:])

        return (estimador, s_cuadrado/n)

    def get_estimador_varianza_control_conjunto(self, nc):

        estimador = np.average(self.tiempos_espera_control_conjunto[nc:])
        s_cuadrado = np.var(self.tiempos_espera_control_conjunto[nc:], ddof=1)
        n = len(self.tiempos_espera_control_conjunto[nc:])

        return (estimador, s_cuadrado/n)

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
    alpha = 0.05
    replicas = [1000, 5000, 10000]

    z = st.norm.ppf(1 - alpha / 2)

    ### Crear modelo de simulación
    modelo = MM1(tasa_llegada, tasa_atencion, n_clientes)

    ### Simular y estimar
    print("\n=== Sin dividir la muestra ====")
    for n in replicas:
        print("=== n = ", n, "===")
        modelo.simular(n=n, seed=1, nc=n)
        estimador, varianza = modelo.get_estimador_varianza()
        s2 = varianza*n
        largo_medio = z*varianza
        print("Sin VC (ind): \tEstimador = ", "{:.3f}".format(estimador), "+-" , "{:.3f}".format(largo_medio),"\tS^2(n) = ", "{:.3f}".format(s2), "\tVar = ", "{:.4f}".format(varianza))

        for tipo in ["llegadas", "atencion"]:
            estimador_control, varianza_control = modelo.get_estimador_varianza_control(tipo, 0)
            s2_control = varianza_control * n
            largo_medio = z * varianza_control
            print("VC", tipo, ": \tEstimador = ", "{:.3f}".format(estimador_control), "+-" , "{:.3f}".format(largo_medio),"\tS^2(n) = ", "{:.3f}".format(s2_control), "\tVar = ", "{:.4f}".format(varianza_control))

        estimador_control, varianza_control = modelo.get_estimador_varianza_control_conjunto(0)
        s2_control = varianza_control * n
        largo_medio = z * varianza_control
        print("VC conjunto: \tEstimador = ", "{:.3f}".format(estimador_control), "+-", "{:.3f}".format(largo_medio), "\tS^2(n) = ", "{:.3f}".format(s2_control), "\tVar = ", "{:.4f}".format(varianza_control))


    print("\n=== Dividir la muestra para evitar sesgo ====")

    for n in replicas:
        # Ocupamos 10% de las réplicas para estimar la covarianza
        n1 =int(n/10)

        print("=== n = ", n, "===")
        modelo.simular(n=n, seed=1, nc=n1)
        estimador, varianza = modelo.get_estimador_varianza()
        s2 = varianza*n
        largo_medio = z * varianza
        print("Sin VC (ind): \tEstimador = ", "{:.3f}".format(estimador), "+-" , "{:.3f}".format(largo_medio),"\tS^2(n) = ", "{:.3f}".format(s2), "\tVar = ", "{:.4f}".format(varianza))

        for tipo in ["llegadas", "atencion"]:
            estimador_control, varianza_control = modelo.get_estimador_varianza_control(tipo, n1)
            s2_control = varianza_control * (n- n1)
            largo_medio = z * varianza_control
            print("VC", tipo, ": \tEstimador = ", "{:.3f}".format(estimador_control), "+-" , "{:.3f}".format(largo_medio),"\tS^2(n) = ", "{:.3f}".format(s2_control), "\tVar = ", "{:.4f}".format(varianza_control))

        estimador_control, varianza_control = modelo.get_estimador_varianza_control_conjunto(n1)
        s2_control = varianza_control * (n- n1)
        largo_medio = z * varianza_control
        print("VC conjunto: \tEstimador = ", "{:.3f}".format(estimador_control), "+-", "{:.3f}".format(largo_medio), "\tS^2(n) = ", "{:.3f}".format(s2_control), "\tVar = ", "{:.4f}".format(varianza_control))
