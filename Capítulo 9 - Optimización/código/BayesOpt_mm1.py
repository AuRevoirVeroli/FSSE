import simpy
import numpy as np
from bayes_opt import BayesianOptimization, acquisition

import matplotlib.pyplot as plt
from matplotlib import gridspec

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


def f(x):
    modelo.set_tasa_atencion(x)
    modelo.simular(n = 500, seed = 2133) # seed =-1 --> No se asigna seed específica
    return np.mean(modelo.utilidad)


def posterior(optimizer, grid):
    mu, sigma = optimizer._gp.predict(grid, return_std=True)
    return mu, sigma

def plot_gp(optimizer,dominio_variables):
    fig = plt.figure(figsize=(16, 10))
    steps = len(optimizer.space)
    fig.suptitle(
        'Gaussian Process and Utility Function After {} Steps'.format(steps),
        fontsize=30
    )

    x = np.linspace(dominio_variables['x'][0], dominio_variables['x'][1], 10000).reshape(-1, 1)

    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])
    axis = plt.subplot(gs[0])
    acq = plt.subplot(gs[1])

    x_obs = np.array([[res["params"]["x"]] for res in optimizer.res])
    y_obs = np.array([res["target"] for res in optimizer.res])

    optimizer.acquisition_function._fit_gp(optimizer._gp, optimizer._space)
    mu, sigma = posterior(optimizer, x)

    axis.plot(x_obs.flatten(), y_obs, 'D', markersize=8, label=u'Observations', color='r')
    axis.plot(x, mu, '--', color='k', label='Prediction')

    axis.fill(np.concatenate([x, x[::-1]]),
              np.concatenate([mu - 1.9600 * sigma, (mu + 1.9600 * sigma)[::-1]]),
        alpha=.6, fc='c', ec='None', label='95% confidence interval')

    axis.set_xlim((dominio_variables['x'][0], dominio_variables['x'][1]))
    axis.set_ylim((None, None))
    axis.set_ylabel('f(x)', fontdict={'size':20})
    axis.set_xlabel('x', fontdict={'size':20})


    utility_function = acquisition.UpperConfidenceBound(kappa=5)
    utility = -1 * utility_function._get_acq(gp=optimizer._gp)(x)
    x = x.flatten()

    acq.plot(x, utility, label='Utility Function', color='purple')
    acq.plot(x[np.argmax(utility)], np.max(utility), '*', markersize=15,
             label=u'Next Best Guess', markerfacecolor='gold', markeredgecolor='k', markeredgewidth=1)
    acq.set_xlim(dominio_variables['x'][0], dominio_variables['x'][1])
    #acq.set_ylim((0, np.max(utility) + 0.5))
    acq.set_ylabel('Utility', fontdict={'size':20})
    acq.set_xlabel('x', fontdict={'size':20})

    axis.legend(loc=2, bbox_to_anchor=(1.01, 1), borderaxespad=0.)
    acq.legend(loc=2, bbox_to_anchor=(1.01, 1), borderaxespad=0.)

    #plt.savefig(f'mm1_bayesOpt.png')  # Saves to current directory
    plt.show()

if __name__ == "__main__":

    modelo = MM1k(n_clientes=500, capacidad_maxima=3)
    dominio_variables = {'x': (1.3, 2.2)}
    max_iteraciones = 10

    # Resolver el problema
    optimizer = BayesianOptimization(
        f=f,
        pbounds=dominio_variables,
        verbose=2,  # verbose = 1 prints only when a maximum is observed, verbose = 0 is silent
        random_state=1,  # seed del optimizador
        allow_duplicate_points=False,
        acquisition_function=acquisition.ExpectedImprovement(xi=10),
        # xi >=0 pequeño -> explotación, grande -> exploración
    )

    # Visualización de cada iteración
    optimizer.maximize(init_points=2, n_iter=max_iteraciones)
    plot_gp(optimizer, dominio_variables)
    print(optimizer.max)

    # Visualización de cada iteración
    # for i in range(max_iteraciones):
    #     optimizer.maximize(init_points=0, n_iter=1)
    #     plot_gp(optimizer, dominio_variables)


