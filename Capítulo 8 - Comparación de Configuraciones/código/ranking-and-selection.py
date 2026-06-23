import simpy
import numpy as np
import scipy.stats as st

class MMC():
    def __init__(self, tasa_llegada, tasa_atencion, n_clientes, servidores = 1):
        self.tasa_llegada = tasa_llegada
        self.tasa_atencion = tasa_atencion
        self.n_clientes = n_clientes
        self.num_servidores = servidores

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

def varianzas_diferencias(datos):

    k = len(datos)
    n = len(datos[0])

    x_bar = np.mean(datos, axis = 1)
    varianzas = np.zeros(int(k*(k-1)/2))
    index = 0
    for i in range(k):
        for l in range(i+1,k):
            varianzas[index] = np.sum( np.power(datos[i] - datos[l] - x_bar[i] + x_bar[l], 2) )/(n-1)
            index += 1

    return varianzas

def intervalos_MCB(x_bar, delta):

    k = len(x_bar)
    IC  = []
    for i in range(k):
        x_bar_sin_i = x_bar.copy()
        x_bar_sin_i[i] = 100000

        minimo = np.min(x_bar_sin_i)

        IC. append([ np.min([0, x_bar[i] - minimo - delta]), np.max([0, x_bar[i] - minimo + delta]) ])

    return IC


if __name__ == "__main__":

    # Parámetros generales
    tasa_llegada = 1
    n_clientes = 200
    tasa_atencion = [10/9, 4.93/9, 5/9, 9.9/27]

    sistemas =  [
        MMC(tasa_llegada, tasa_atencion[0], n_clientes, servidores=1), #Estandar - MM1
        MMC(tasa_llegada, tasa_atencion[1], n_clientes, servidores=2), # MM2
        MMC(tasa_llegada, tasa_atencion[2], n_clientes, servidores=2), # MM2
        MMC(tasa_llegada, tasa_atencion[3], n_clientes, servidores=3)  # MM3
    ]
    nombre_sistema = [f"MM1 mu={tasa_atencion[0]:.2f}",
                      f"MM2 mu={tasa_atencion[1]:.2f}",
                      f"MM2 mu={tasa_atencion[2]:.2f}",
                      f"MM3 mu={tasa_atencion[3]:.2f}" ]
    k = len(sistemas)

    alpha = 0.1
    n0 = 20
    delta = 0.05

    print("\n=== Algoritmo R-S a la Bonferroni con CRN ===\n")

    # Simulamos los sistemas y obtenemos los datos necesarios
    datos_modelos = np.zeros(shape=(k,n0))
    for i in range(k):
        sistemas[i].simular(n=n0, seed=2133)
        datos_modelos[i]  = sistemas[i].get_datos()

    print("Estimaciones preliminares con n0 =", n0)
    print(np.mean(datos_modelos, axis = 1))

    # Estimamos la varianza de las diferencias
    S_cuadrado = varianzas_diferencias(datos_modelos)

    # Calcular número de replicas totales
    t =  st.t.ppf(1 - alpha/(k-1),df=n0 - 1)
    aux = S_cuadrado*t*t/(delta*delta)
    aux = np.max([n0, np.ceil(np.max(aux))])
    n = int(aux)

    print("\nAnálisis arroja que se necesitan", n,"réplicas en total")

    #Simulamos réplicas adicionales
    metricas = np.zeros(k)
    for i in range(k):
        sistemas[i].simular(n=n, seed=2133)
        metricas[i]  = np.mean(sistemas[i].get_datos())

    print("\nMétricas con  n =", n)
    print(metricas)

    #Seleccionamos el mejor sistema
    mejor_sistema = 0
    mejor_valor = metricas[0]

    for i in range(1, k):
        if metricas[i] < mejor_valor:
            mejor_sistema = i
            mejor_valor = metricas[i]

    print("\nEl sistema ", nombre_sistema[mejor_sistema], " es el que entrega un menor tiempo de espera = ", mejor_valor)

    #Creamos los IC comparando con el mejor
    ic = intervalos_MCB(metricas, delta)
    alternativas_similares = []
    print("\nIC comparando con el mejor (MCB)")
    for i in range(k):
        print(f"\t {nombre_sistema[i]} : [{ic[i][0]:.3f} , {ic[i][1]:.3f}]")
        if ic[i][0] < 0:
            alternativas_similares.append(i)

    if len(alternativas_similares) > 1:
        print("\nNo se aprecian diferencias significativas entre los siguientes sistemas:")
        for i in alternativas_similares:
            print(f"\t {nombre_sistema[i]}")