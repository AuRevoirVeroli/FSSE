import simpy
import numpy as np
import optuna, optunahub
from optuna.visualization import plot_slice

class MM1k():
    def __init__(self, n_clientes = 500, capacidad_maxima = 5):

        self.tasa_llegada = 1
        self.tasa_atencion = -1     #Se define antes de simular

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

        #Seed por defecto
        self.rng = np.random.default_rng(seed=0)

    def set_tasa_atencion(self, tasa):
        self.tasa_atencion = tasa

    def get_f_hat(self):
        return np.mean(self.utilidad)

    def simular(self, n, seed, debug = False):

        self.debug = debug
        self.utilidad = np.zeros(n)
        self.rechazados = np.zeros(n)

        # Generar numero aleatorios
        if seed >= 0:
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
        self.costo_total_empleado = self.__generar_sueldo()*6
        self.costo_total_rechazado = self.clientes_rechazados*1.5
        self.utilidad[id_replica] = self.utilidad_clientes - self.costo_total_empleado -  self.costo_total_rechazado
        self.rechazados[id_replica] = self.clientes_rechazados

    def __generar_sueldo(self,ruido_std=2):
        t_min, t_max = 1.3, 2.2
        t_norm = (self.tasa_atencion - t_min) / (t_max - t_min)
        sueldo_base = 40 + t_norm * 30
        sueldo = self.rng.normal(loc=sueldo_base, scale=ruido_std)
        return sueldo_base


def f(trial):
    x = trial.suggest_float('x', 1.3, 2.2)
    modelo.set_tasa_atencion(x)
    modelo.simular(n = 500, seed = -1) # seed =-1 --> No se asigna seed específica
    return np.mean(modelo.utilidad)


if __name__ == "__main__":

    modelo = MM1k(n_clientes=500, capacidad_maxima=3)
    max_iteraciones = 30

    # --- Resolver el problema con TPE
    MM1_TPE = optuna.create_study(
        study_name="MM1k-TPE",
        direction = "maximize",
        sampler = optuna.samplers.TPESampler(
            seed = 0,
            n_startup_trials = 3, #número de puntos randoms antes de optimizar
        )
    )
    MM1_TPE.optimize(f, n_trials = max_iteraciones)
    fig = plot_slice(MM1_TPE)
    fig.show()


    # --- Resolver el problema con SMAC

    module = optunahub.load_module("samplers/smac_sampler")
    SMACSampler = module.SMACSampler

    sampler = SMACSampler(
        {
            "x": optuna.distributions.FloatDistribution(1.3, 2.2),
        },
        n_trials=max_iteraciones,
        output_directory="smac3_output",
    )

    MM1_SMAC = optuna.create_study( study_name="MM1k-SMAC",
        direction="maximize", sampler=sampler
    )
    MM1_SMAC.optimize(f, n_trials=max_iteraciones)
    fig = plot_slice(MM1_SMAC)
    fig.show()


    # --- Resultados finales

    print("== Resultados ==")
    print(f"\t Optuna con TPE:\t x* = {MM1_TPE.best_params['x']:.3f}, "
          f"f(x*) = {MM1_TPE.best_value:.3f}")
    print(f"\t Optuna con SMAC:\t x* = {MM1_SMAC.best_params['x']:.3f}, "
          f"f(x*) = {MM1_SMAC.best_value:.3f}")

