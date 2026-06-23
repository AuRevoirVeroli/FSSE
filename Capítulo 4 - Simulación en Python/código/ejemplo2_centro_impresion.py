import simpy
import numpy as np

class CentroImpresion():
    def __init__(self, env, debug = True):
        # Setear parámetros
        self.env = env
        self.debug = debug

        # Recursos
        self.num_impresoras = 3
        self.impresoras = []

        #Generador v.a.
        self.rng = 0

        # Métricas para analizar
        self.impresiones_finalizadas = 0.0
        self.total_tiempos_espera = 0.0
        self.total_finalizada_espera = 0.0


    def iniciar_simulación(self, tiempo, seed):

        print(f"\n=== Iniciado Simulación {seed} ===")

        # Setear seed
        self.rng = np.random.default_rng(seed=seed)

        # Crear recursos: impresoras
        self.__crear_impresoras()

        # Proceso de la simulación
        self.env.process(self.__pedidos_e_impresion())

        # Iniciar simulación
        self.env.run(until = tiempo)

    def __crear_impresoras(self):
        # Se crean 3 impresoras con colas separadas
        for i in range(self.num_impresoras):
            impresora = simpy.Resource(self.env, 1)
            self.impresoras.append(impresora)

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

        # Elegir una impresora
        id_impresora = self.__elegir_impresora()
        impresora = self.impresoras[id_impresora]
        if self.debug:
            print(f"[{self.tiempo_actual_simpy():.3f}] \tPedido {id_pedido} elige impresora {id_impresora}")

        #Contar tiempo de espera
        tiempo_espera = self.env.now

        # Pedir la impresora
        with impresora.request() as request:
            # Esperar en cola
            yield request

            #Actualizar métricas de espera en cola
            tiempo_espera = self.env.now - tiempo_espera
            self.total_tiempos_espera += tiempo_espera
            self.total_finalizada_espera += 1

            # Imprimir pedio
            if debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tPedido {id_pedido} empieza a imprimirse")

            tiempo_impresion = self.rng.uniform(low=3, high=10, size = 1)
            yield self.env.timeout(tiempo_impresion)

            # Fin de la impresión y actualizar métricas
            self.impresiones_finalizadas += 1

            if self.debug:
                print(f"[{self.tiempo_actual_simpy():.3f}] \tFinalizó la impresión del pedido {id_pedido}")

    def __elegir_impresora(self):

        # Elegir primera impresora desocupada
        for i in range(self.num_impresoras):
            if self.impresoras[i].count == 0:
                if debug:
                    print(f"[{self.tiempo_actual_simpy():.3f}] \tImpresora {i} desocupada")
                return i

        #Elegir impresora con cola más corta
        min_cola = np.inf
        id_impresora = -1
        for i in range(self.num_impresoras):
            if len(self.impresoras[i].queue) < min_cola:
                min_cola = len(self.impresoras[i].queue)
                id_impresora = i

        if debug:
            print(f"[{self.tiempo_actual_simpy():.3f}] \tImpresora {i} con {min_cola} pedidos en cola")

        return id_impresora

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
    debug = True

    #Métrica global
    total_impresiones = 0.0
    tiempos_espera = 0.0

    for i in range(repeticiones):
        # Creo mi simulador
        env = simpy.Environment()
        centro_impresion = CentroImpresion(env, debug)

        #Iniciar simulación con nueva seed
        centro_impresion.iniciar_simulación(duracion, i)

        #Guardar métrica de interés
        total_impresiones += centro_impresion.impresiones_finalizadas
        tiempos_espera += centro_impresion.tiempo_espera_medio()
        print(f"Pedidos finalizados: {centro_impresion.impresiones_finalizadas}")
        print(f"Tiempo de Espera medio: {centro_impresion.tiempo_espera_medio()}")

    print("\n\n=== Métricas Finales ===")
    print(f"En promedio se completaron {total_impresiones/repeticiones} pedidos")
    print(f"Tiempo de espera medio {tiempos_espera/repeticiones}")