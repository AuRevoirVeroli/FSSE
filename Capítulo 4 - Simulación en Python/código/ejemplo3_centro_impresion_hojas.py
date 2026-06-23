import simpy
import numpy as np

class CentroImpresionHojas():
    def __init__(self, env, debug = True):
        # Setear parámetros
        self.env = env
        self.debug = debug

        # Recursos
        self.num_impresoras = 3
        self.impresoras = simpy.Resource(self.env, self.num_impresoras)
        self.contenedor_hojas = simpy.Container(env, init=500, capacity=500)

        # Variable auxiliar
        self.en_reposicion = False

        # Generador v.a.
        self.rng = 0

        # Métricas para analizar
        self.impresiones_finalizadas = 0.0
        self.total_tiempos_espera = 0.0
        self.total_finalizada_espera = 0.0
        self.numero_reposiciones = 0.0


    def iniciar_simulación(self, tiempo, seed):

        print(f"\n=== Iniciado Simulación {seed} ===")

        # Setear seed
        self.rng = np.random.default_rng(seed=seed)

        # Proceso de la simulación
        self.env.process(self.__pedidos_e_impresion())

        # Iniciar simulación
        self.env.run(until = tiempo)


    def __pedidos_e_impresion(self):

        tiempo_nuevo_pedido = 0
        num_pedido = 1

        while True:
            # Esperamos hasta que llegue un nuevo pedido
            yield self.env.timeout(tiempo_nuevo_pedido)

            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tLlega pedido {num_pedido}")

            # El pedido pide una impresora
            self.env.process(self.__pedir_impresora_procesar(num_pedido))

            # Tiempo entre pedidos
            tiempo_nuevo_pedido = self.rng.uniform(low=1, high=3, size = 1)
            num_pedido += 1

    def __pedir_impresora_procesar(self, id_pedido):

        # Contar tiempo de espera
        tiempo_espera = self.env.now

        with self.impresoras.request() as request:
            # Esperar en cola
            yield request

            # Actualizar métricas de espera en cola
            tiempo_espera = self.env.now - tiempo_espera
            self.total_tiempos_espera += tiempo_espera
            self.total_finalizada_espera += 1

            # Pedimos hojas -- ocupamos "yield" porque tenemos que esperar por las hojas
            yield self.env.process(self.__pedir_hojas(id_pedido))

            # Print de que inicio la impresión
            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tPedido {id_pedido} empieza a imprimirse")

            #Esperamos a que termine de imprimise el pedido
            tiempo_impresion = self.rng.uniform(low=3, high=10, size = 1)
            yield self.env.timeout(tiempo_impresion)

            # Fin de la impresión y actualizar métricas
            self.impresiones_finalizadas += 1

            # Revisión de hojas disponibles -- no ocupamos "yield" aquí porque la reposición es un proceso independiente
            self.env.process(self.__revisar_hojas_contenedor())

            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tFinalizó la impresión del pedido {id_pedido}")


    def __pedir_hojas(self, id_pedido):
        # Se calcula cuantas hojas se necesita
        hojas_requeridas = self.rng.integers(low=20, high=50, size = 1)

        if self.debug:
            print(f"[{self.tiempo_actual_simpy():.3f}] \tPedido {id_pedido} necesita {hojas_requeridas} hojas para iniciar impresión. Disponibles = {self.contenedor_hojas.level}")

            if hojas_requeridas >  self.contenedor_hojas.level:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tPedido {id_pedido} queda en espera porque no hay hojas suficientes")


        # Se piden las hojas y se esperan por ellas de ser necesario
        yield self.contenedor_hojas.get(hojas_requeridas)


    def __revisar_hojas_contenedor(self):

        # Revisamoe el nivel del contenedor y si ya se pidieron hojas para reponer
        if (self.contenedor_hojas.level <= 100) and (not self.en_reposicion):

            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tSe ha creado una orden para reponer hojas. Disponibles = {self.contenedor_hojas.level}")

            # Activamos variable que estamos pidiendo hojas
            self.en_reposicion = True
            self.numero_reposiciones += 1

            # Esperamos por reposición:
            tiempo_reposicion = self.rng.uniform(8,10)
            yield self.env.timeout(tiempo_reposicion)

            # Se agregan hojas al contenedor y desactivamos la reposición
            self.contenedor_hojas.put(400)
            self.en_reposicion = False

            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tReposición de hojas finalizada. Disponibles = {self.contenedor_hojas.level}")



    def tiempo_espera_medio(self):
        return self.total_tiempos_espera / self.total_finalizada_espera

    def tiempo_actual_simpy(self):
        now = self.env.now
        if isinstance(now, np.ndarray):
            now = now[0]
        return now


if __name__ == "__main__":
    # Parámetros de la simulación
    duracion = 100
    repeticiones = 500
    debug = False

    #Métrica global
    total_impresiones = 0.0
    tiempos_espera = 0.0
    numero_reposiciones  = 0.0

    for i in range(repeticiones):
        # Creo mi simulador
        env = simpy.Environment()
        centro_impresion = CentroImpresionHojas(env, debug)

        #Iniciar simulación con nueva seed
        centro_impresion.iniciar_simulación(duracion, i)

        #Guardar métrica de interés
        total_impresiones += centro_impresion.impresiones_finalizadas
        tiempos_espera += centro_impresion.tiempo_espera_medio()
        numero_reposiciones += centro_impresion.numero_reposiciones
        print(f"Pedidos finalizados: {centro_impresion.impresiones_finalizadas}")
        print(f"Tiempo de Espera medio: {centro_impresion.tiempo_espera_medio()}")
        print(f"Numero reposiciones: {centro_impresion.numero_reposiciones}")

    print("\n\n=== Metricas Finales ===")
    print(f"En promedio se completaron {total_impresiones/repeticiones} pedidos")
    print(f"Tiempo de espera medio {tiempos_espera/repeticiones}")
    print(f"Numero reposiciones {numero_reposiciones / repeticiones}")