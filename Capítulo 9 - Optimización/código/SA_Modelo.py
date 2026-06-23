import simpy
import numpy as np

class MM1k():
    def __init__(self, empleado_id = 0, n_clientes = 500, capacidad_maxima = 5):

        # self.tasas_empleado = self.__generar_tasa()
        # self.costo_empleado = [self.__generar_sueldo(t) for t in self.tasas_empleado]
        # print(self.tasas_empleado)
        # print(self.costo_empleado)

        self.tasas_empleado = [
            1.34, 1.34, 1.36, 1.37, 1.39, 1.4, 1.41, 1.43, 1.47, 1.47,
            1.5, 1.51, 1.52, 1.53, 1.55, 1.55, 1.55, 1.55, 1.58, 1.59,
            1.59, 1.6, 1.61, 1.62, 1.64, 1.65, 1.66, 1.68, 1.68, 1.7,
            1.71, 1.73, 1.82, 1.83, 1.84, 1.85, 1.88, 1.9, 1.91, 1.93,
            1.95, 1.96, 1.97, 1.97, 2.01, 2.04, 2.09, 2.09, 2.13, 2.2
        ]

        self.costo_empleado = [
            40.99, 40.99, 41.46, 41.69, 42.16, 42.39, 42.62, 43.09, 44.02, 44.02,
            44.71, 44.95, 45.18, 45.41, 45.88, 45.88, 45.88, 45.88, 46.57, 46.81,
            46.81, 47.04, 47.27, 47.51, 47.97, 48.2, 48.44, 48.9, 48.9, 49.37,
            49.6, 50.06, 52.16, 52.39, 52.62, 52.85, 53.55, 54.02, 54.25, 54.71,
            55.18, 55.41, 55.64, 55.64, 56.57, 57.27, 58.44, 58.44, 59.37, 60.99
        ]

        self.tasa_llegada = 1
        self.empleado = empleado_id
        self.tasa_atencion = self.tasas_empleado[empleado_id]

        self.n_clientes = n_clientes
        self.num_servidores = 1
        self.capacidad_maxima = capacidad_maxima
        self.debug = False

        #Variables de estado
        self.clientes_rechazados = 0
        self.utilidad_clientes = 0
        self.costo_total_empleado = 0
        self.costo_total_rechazado = 0

        # Metrica final
        self.utilidad = []
        self.rechazados = []

    def __generar_tasa(self):
        np.random.seed(41)
        tasa =  np.random.uniform(low=1.3, high=2.2, size=50)
        tasa = [round(num, 2) for num in tasa]
        tasa.sort()
        return tasa

    def __generar_sueldo(self, tasa, ruido_std=2):
        np.random.seed(42)
        t_min, t_max = min(self.tasas_empleado), max(self.tasas_empleado)
        t_norm = (tasa - t_min) / (t_max - t_min)
        sueldo_base = 40 + t_norm * 30
        sueldo = np.random.normal(loc=sueldo_base, scale=ruido_std)
        return round(np.clip(sueldo, 40, 70), 2)

    def set_empleado(self, empleado_id):
        self.empleado = empleado_id
        self.tasa_atencion = self.tasas_empleado[empleado_id]

    def get_f_hat(self):
        return np.mean(self.utilidad)

    def simular(self, n, seed, debug = False):

        self.debug = debug
        self.utilidad = np.zeros(n)
        self.rechazados = np.zeros(n)

        # Generar numero aleatorios
        self.rng = np.random.default_rng(seed=seed)

        for i in range(n):
            self.clientes_rechazados = 0
            self.utilidad_clientes = 0
            self.costo_total_empleado = 0
            self.costo_total_rechazado = 0

            self.tiempos_llegadas = self.rng.exponential(scale = 1/self.tasa_llegada, size=self.n_clientes)
            self.tiempos_atencion = self.rng.exponential(scale = 1/self.tasa_atencion, size=self.n_clientes)

            self.__simular_una_replica()

            self.__metricas_replica(i)

            if self.debug:
                print(f"Clientes rechazados : {self.clientes_rechazados}")
                print(f"Costo rechazados : {self.costo_total_rechazado}")
                print(f"Costo empleado: {self.costo_total_empleado}")
                print(f"Utilidad entidades: {self.utilidad_clientes}")
                print(f"Utilidad : {self.utilidad[i]}")


    def __simular_una_replica(self):
        self.env = simpy.Environment()
        self.servidor = simpy.Resource(self.env, capacity=self.num_servidores)
        self.env.process(self.__llegadas_clientes())
        self.env.run()


    def __llegadas_clientes(self):
        for id_cliente in range(self.n_clientes):

            yield self.env.timeout(self.tiempos_llegadas[id_cliente])

            if self.debug:
                print(f"[{self.env.now:.2f}] Entidad {id_cliente} llega a sistema")

            if self.servidor.count + len(self.servidor.queue) >= self.capacidad_maxima:
                self.clientes_rechazados += 1

                if self.debug:
                    print(f"[{self.env.now:.2f}] Entidad {id_cliente} no puede entrar. Es rechazada")

            else:

                if self.debug:
                    print(f"[{self.env.now:.2f}] Entidad {id_cliente} entra al sistema")

                self.env.process(self.__atencion(id_cliente))

    def __atencion(self, id_cliente):

        with self.servidor.request() as req:
            yield req

            if self.debug:
                print(f"[{self.env.now:.2f}] Entidad {id_cliente} inicia atención")

            yield self.env.timeout(self.tiempos_atencion[id_cliente])

            if self.debug:
                print(f"[{self.env.now:.2f}] Entidad {id_cliente} termina atención")

            # Cálculo de la utilidad
            self.utilidad_clientes += self.rng.uniform(1,3)


    def __metricas_replica(self, id_replica):
        self.costo_total_empleado = self.costo_empleado[self.empleado]*6
        self.costo_total_rechazado = self.clientes_rechazados*1.5
        self.utilidad[id_replica] = self.utilidad_clientes - self.costo_total_empleado -  self.costo_total_rechazado
        self.rechazados[id_replica] = self.clientes_rechazados
