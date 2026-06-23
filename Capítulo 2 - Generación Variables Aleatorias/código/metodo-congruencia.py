import numpy as np


class MetodoCongruencia:

    def __init__(self, seed, a, c, m):
        self.seed = seed
        self.a = a
        self.c = c
        self.m = m

        self.x_n = np.array([])
        self.u_n = np.array([])

    def simular(self, n):

        print("Simulando con:  a = ", self.a, " c = ", self.c, " m = ", self.m)
        self.__generar_secuencia_x(n)
        self.__generar_secuencia_u()

    def __generar_secuencia_x(self, n):
        self.x_n = np.array([self.seed])
        repetido = False

        for i in range(n):
            new_x = (self.a * self.x_n[i] + self.c) % self.m

            if new_x == self.seed:
                repetido = True
                print("Se repitió la secuencia x_n en la iteración", i)
                break
            else:
                self.x_n = np.append(self.x_n, [new_x])

        if not repetido:
            print("Se simularon los ", n ," valores pedidos sin  repetir el seed")

    def __generar_secuencia_u(self):
        self.u_n = self.x_n / self.m

    def print_secuencias(self):
        for i in range(self.x_n.shape[0]):
            print("x_", i, ": ", self.x_n[i], "\t u_", i, ": ", self.u_n[i])

    def print_media_varianza(self):
        print("Media de u_n: ", self.u_n.mean())
        print("Varianza de u_n: ", self.u_n.var())



if __name__ == "__main__":

    print("\n --- Simulando una Uniforme(0,1) ---\n")
    print("Media real : ", 0.5)
    print("Varianza real : ", 1/12)

    print("\n-- Ejemplo pequeño --\n")
    seed = 7
    a = 5
    c = 7
    m = 8

    mi_rnd = MetodoCongruencia(seed, a, c, m)
    mi_rnd.simular(100)
    mi_rnd.print_secuencias()
    mi_rnd.print_media_varianza()

    print("\n-- Ejemplo mediano 1 --\n")

    seed = 7
    a = 41
    c = 2
    m = 67

    mi_rnd = MetodoCongruencia(seed, a, c, m)
    mi_rnd.simular(100)
    mi_rnd.print_secuencias()
    mi_rnd.print_media_varianza()

    print("\n-- Ejemplo mediano 2 --\n")

    seed = 7
    a = 42
    c = 5
    m = 67

    mi_rnd = MetodoCongruencia(seed, a, c, m)
    mi_rnd.simular(100)
    mi_rnd.print_secuencias()
    mi_rnd.print_media_varianza()

    print("\n-- Ejemplo grande --\n")

    seed = 7
    a = pow(7,3)
    c = 1
    m = pow(2,32) -1
    n = 100000

    mi_rnd = MetodoCongruencia(seed, a, c, m)
    mi_rnd.simular(n)
    mi_rnd.print_media_varianza()

    print("\n-- Generador de numpy --\n")

    rng = np.random.default_rng(seed=0)
    u_n = rng.random(size=n)

    print("Se simularon ", n, " valores")
    print("Media de u_n: ", u_n.mean())
    print("Varianza de u_n: ", u_n.var())
