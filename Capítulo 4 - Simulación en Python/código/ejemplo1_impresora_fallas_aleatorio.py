import simpy
import numpy as np

class Impresora:
    def __init__(self, env):
        # Setear parámetros
        self.env = env

        # Métricas para analizar
        self.hojas_impresas = 1
        self.numero_fallas = 0
        self.numero_reparaciones = 0

        # Generador v.a.
        self.rng = 0


    def iniciar_simulación(self, tiempo, seed):

        print("\n=== Iniciado Simulación ", seed, "===")

        # Setear seed
        self.rng = np.random.default_rng(seed=seed)

        # Crear el proceso "main" de la simulación
        self.env.process(self.__impresion_reparacion())

        #Iniciar simulación
        self.env.run(until = tiempo)

    def __impresion_reparacion(self):

        # Se crea primer evento de falla
        falla = env.process(self.__falla_impresora())

        while True:
            # Se crea evento para imprimir hoja que considera interrupciones
            imprimir_hoja_nueva = env.process(self.__imprimiendo())

            # Esperamos a que se termine de imprimir la hoja o la impresora falle
            yield imprimir_hoja_nueva | falla

            if falla.triggered:
                # La impresora falló antes de que terminara de imprimir el papel
                # Interrumpimos la impresión
                imprimir_hoja_nueva.interrupt('Se atascó el papel!')

                # Creamos evento de reparación y esperamos a que se termine de reparar
                yield self.env.process(self.__reparacion())

                # Se crea nuevo evento de falla futuro
                falla = env.process(self.__falla_impresora())


    def __falla_impresora(self):
        # Tiempo hasta que falla nuevamente la máquina
        tiempo_falla = self.rng.uniform(low=8, high=12, size = 1)
        yield self.env.timeout(tiempo_falla)

        self.numero_fallas = self.numero_fallas + 1

    def __reparacion(self):
        # Tiempo hasta que se repare la impresora
        tiempo_reparacion= self.rng.uniform(low=3, high=5, size=1)
        yield self.env.timeout(tiempo_reparacion)

        self.numero_reparaciones = self.numero_reparaciones + 1

        print(f"{self.env.now} Impresora reparada ")

    def __imprimiendo(self):
        print(f"{self.env.now} Imprimiendo la hoja {self.hojas_impresas}")

        try:
            tiempo_siguiente_hoja = self.rng.uniform(low=1, high=2, size=1)
            yield self.env.timeout(tiempo_siguiente_hoja)
            print(f"{self.env.now} Se terminó de imprimir la hoja {self.hojas_impresas}")
            self.hojas_impresas = self.hojas_impresas + 1

        except simpy.Interrupt as interrupcion:
            # Se interrumpió la impresión de papel
            print(f"{self.env.now} Hubo un problema de impresión. "
                  f"Mensaje de falla: {interrupcion.cause}")

    def imprimir_métricas(self):
        print('\n\n--- Fin de la simulación ---')
        print('\tTiempo total =  ', self.env.now)
        print('\tTotal de hojas impresas: ', self.hojas_impresas)
        print('\tTotal fallas: ', self.numero_fallas)
        print('\tTotal reparaciones: ', self.numero_reparaciones)




if __name__ == "__main__":

    total_hojas_impresas = 0.0

    for i in range(100):
        env = simpy.Environment()
        impresora = Impresora(env)
        impresora.iniciar_simulación(100, i)
        total_hojas_impresas += impresora.hojas_impresas

    print("\n==== \n Promedio de hojas impresas:", total_hojas_impresas/100)
