import numpy as np
from SA_Modelo import MM1k


class SimulatedAnneling():
    def __init__(self, temp = 1, max_iter = 1000, L = 10,  debug = False ):

        # Parámetros de SA
        self.temp = temp
        self.max_iter = max_iter
        self.L = L
        self.debug = debug

        # Diccionarios para las soluciones
        self.A = {}
        self.C = {}

        # Problema
        self.dominio = []
        self.modelo = None
        self.tipo_vecindad = "Global"

        #Soluciones
        self.x_estrella = []
        self.f_hat_x_estrella = []
        self.f_hat_sort = {}

    def set_problema(self, modelo, dominio):
        self.modelo = modelo
        self.dominio = dominio

    def set_vecindario(self, local = False):
        if local:
            self.tipo_vecindad = "Local"
        else:
            self.tipo_vecindad = "Global"

    def optimizar(self, x0, seed = 0):

        #Paso 0: Inicializar
        self.rng = np.random.default_rng(seed=seed)
        self.A = {}
        self.C = {}
        x = x0
        self.seed_sim = 0

        for k in range(self.max_iter):
            if self.debug:
                print(f"== Iteración {k} ")
                print(f"\tx = {x}")

            # Paso 1: Obtener nuevo candidato z
            z = self.obtener_nuevo_vecino(x)

            # Paso 2: Simular x y z. Guardar valores
            f_hat_x, f_hat_z = self.__simular_guardar(x,z)

            # Paso 3: Criterio para aceptar z
            if self.__acepto_nueva_solucion(f_hat_x, f_hat_z):
                x = z

            #Paso 4: Actualizar mejor solución
            self.__actualizar_mejor_solucion()

        self.__ordernar_resultados_finales()

    def obtener_nuevo_vecino(self, x):
        if self.tipo_vecindad == "Global":
            vecindad = self.__vecindario_x_global(x)
        else:
            vecindad = self.__vecindario_x_local(x)
        indice = self.rng.choice(len(vecindad))

        if self.debug:
            print(f"\tVecindad = {vecindad}")
            print(f"\tz = {vecindad[indice]}")

        return vecindad[indice]


    def __vecindario_x_global(self, x):
        # Rertorna el domino menos la posición x
        return self.dominio[:x] + self.dominio[x+1:]

    def __vecindario_x_local(self, x):
        # Rertorna los dos opciones adjacentes para ambos lados: [x-1, x-2, x+1, x+2]
        if x == 0:
            return self.dominio[x+1:x+3]
        elif x == 1:
            return self.dominio[:x] + self.dominio[x+1:x+3]
        elif x == len(self.dominio) -1:
            return  self.dominio[x-2:x]
        elif x == len(self.dominio) -1:
            return  self.dominio[-1] + self.dominio[x-2:x]


        return  self.dominio[x-2:x] + self.dominio[x+1:x+3]

    def __simular_guardar(self, x, z):

        f_hat = {x: 0, z : 0}

        # Simular x y guardar valores
        for sol in [x, z]:
            self.modelo.set_empleado(sol)
            self.modelo.simular(n=self.L, seed=self.seed_sim, debug=False)
            self.seed_sim += 1
            f_hat[sol] = self.modelo.get_f_hat()

            if sol in self.A:
                self.A[sol] += f_hat[sol]*self.L
                self.C[sol] += self.L
            else:
                self.A[sol] = f_hat[sol]*self.L
                self.C[sol] = self.L

        if self.debug:
            print(f"\tf_hat(x)  = {f_hat[x]:.2f} \t f_hat(z) = {f_hat[z]:.2f}")

        return f_hat[x], f_hat[z]

    def __acepto_nueva_solucion(self, f_hat_x, f_hat_z):
        diff = f_hat_x - f_hat_z  # Como estamos MAXIMIZANDO, hacemos la diferencia al reves a lo que vimos en clases (caso MIN)
        diff = np.max([diff, 0])
        g = np.exp(-diff/self.temp)

        u = self.rng.random(1)
        if u < g:
            if self.debug:
                print(f"\tAceptamos nueva solucion")
            return True
        else:
            if self.debug:
                print(f"\tRechazamos nueva solucion")
        return False

    def __actualizar_mejor_solucion(self):
        division = {k: self.A[k] / self.C[k] for k in self.A}
        x_max = max(division, key=division.get)
        self.x_estrella.append(x_max)
        self.f_hat_x_estrella.append(division[x_max])

        if self.debug:
            print(f"\tx* = {x_max:.2f} \t f* = {division[x_max]:.2f}")

    def __ordernar_resultados_finales(self):
        f_hat = {k: self.A[k] / self.C[k] for k in self.A}
        self.f_hat_sort = dict(sorted(f_hat.items(), key=lambda item: item[1], reverse=True))

    def print_resultado(self):
        print("\n\n=== Resultados ordenados por utilidad ===")
        for k in self.f_hat_sort:
            print(f"Empleado {k}\t (tasa = {self.modelo.tasas_empleado[k]:.2f}, "
                  f"$ = {self.modelo.costo_empleado[k]:.1f}): "
                  f"Utilidad = {self.f_hat_sort[k]:.2f} ocupando {self.C[k]} réplicas")

    def get_mejores(self, n):
        lista = [key for i, (key, value) in enumerate(self.f_hat_sort.items()) if i < n]
        return lista


if __name__ == "__main__":

    # Parámetros generales
    mm1k = MM1k(empleado_id = 0, n_clientes = 500, capacidad_maxima = 3)
    sa = SimulatedAnneling(temp = 1, max_iter = 100, L = 20, debug = False)
    sa.set_problema(mm1k, dominio = list(range(50)))

    sa.set_vecindario(local=False)
    sa.optimizar(x0 = 0)
    sa.print_resultado()

    n = 200
    print(f"\n\n=== Evaluación mejores soluciones con CRN {n} réplicas ===")
    for x in sa.get_mejores(5):
        mm1k.set_empleado(x)
        mm1k.simular(n=n, seed=2133, debug=False)
        print(f"Empleado {x} (tasa = {mm1k.tasas_empleado[x]:.2f}, $ = {mm1k.costo_empleado[x]:.1f}). Utilidad = {np.mean(mm1k.utilidad):.2f}")
