import simpy

class Impresora:
    def __init__(self, env):
        # Setear parámetros
        self.env = env

        # Métricas para analizar
        self.hojas_impresas = 1
        self.numero_fallas = 0
        self.numero_reparaciones = 0

        # Metricas tinta
        self.numero_falta_tinta = 0
        self.numero_reposiciones_tinta = 0


    def iniciar_simulación(self, tiempo):
        # Crear el proceso "main" de la simulación
        self.env.process(self.__impresion_reparacion())

        #Iniciar simulación
        self.env.run(until = tiempo)

    def __impresion_reparacion(self):

        # Se crea primer evento de falla y de falta de tinta
        falla = env.process(self.__falla_impresora())
        falta_tinta = env.process(self.__falta_tinta())

        while True:
            # Se crea evento para imprimir hoja que considera interrupciones
            imprimir_hoja_nueva = env.process(self.__imprimiendo())

            # Esperamos a que se termine de imprimir la hoja o la impresora falle o se acabe la tinta
            yield imprimir_hoja_nueva | falla | falta_tinta

            if falla.triggered:
                # La impresora falló antes de que terminara de imprimir el papel
                # Interrumpimos la impresión
                imprimir_hoja_nueva.interrupt('Se atascó el papel!')

                # Creamos evento de reparación y esperamos a que se termine de reparar
                yield self.env.process(self.__reparacion())

                # Se crea nuevo evento de falla futuro
                falla = env.process(self.__falla_impresora())

            elif falta_tinta.triggered:
                # La impresora se quedó sin tinta
                # Interrumpimos la impresión
                imprimir_hoja_nueva.interrupt('Se acabó la tinta!')

                # Creamos evento de reposición de tinta
                yield self.env.process(self.__reponer_tinta())

                # Se crea nuevo evento de falla futuro
                falta_tinta = env.process(self.__falta_tinta())



    def __falla_impresora(self):
        # Tiempo hasta que falla nuevamente la máquina
        yield self.env.timeout(10)

        self.numero_fallas = self.numero_fallas + 1

    def __reparacion(self):
        # Tiempo hasta que se repare la impresora
        yield self.env.timeout(4)

        self.numero_reparaciones = self.numero_reparaciones + 1

        print(f"[{self.env.now:.2f}] Impresora reparada ")

    def __falta_tinta(self):
        # Tiempo hasta que se acabe la tinta
        yield self.env.timeout(33)

        self.numero_falta_tinta += 1

    def __reponer_tinta(self):
        # Tiempo de reposición
        yield self.env.timeout(3)

        self.numero_reposiciones_tinta += 1

        print(f"[{self.env.now:.2f}] Impresora con tinta ")

    def __imprimiendo(self):
        print(f"[{self.env.now:.2f}] Imprimiendo la hoja {self.hojas_impresas}")

        try:
            yield self.env.timeout(1.5)
            print(f"[{self.env.now:.2f}] Se terminó de imprimir la hoja {self.hojas_impresas}")
            self.hojas_impresas = self.hojas_impresas + 1

        except simpy.Interrupt as interrupcion:
            # Se interrumpió la impresión de papel
            print(f"[{self.env.now:.2f}] Hubo un problema de impresión. "
                  f"Mensaje de falla: {interrupcion.cause}")

    def imprimir_métricas(self):
        print('\n\n--- Fin de la simulación ---')
        print('\tTiempo total =  ', self.env.now)
        print('\tTotal de hojas impresas: ', self.hojas_impresas)
        print('\tTotal fallas: ', self.numero_fallas)
        print('\tTotal reparaciones: ', self.numero_reparaciones)
        print('\tTotal falta tinta: ', self.numero_falta_tinta)
        print('\tTotal reposiciones tinta: ', self.numero_reposiciones_tinta)


if __name__ == "__main__":
    env = simpy.Environment()

    impresora = Impresora(env)
    impresora.iniciar_simulación(100)
    impresora.imprimir_métricas()
