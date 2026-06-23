import simpy as s
import numpy as np


class Puerto():

    def __init__(self, env, debug, replica, log_file, sigma, gamma, kappa, psi, rho, eta,
                 tau_call, tau_1, tau_2, delta_1, delta_2, delta_3, contenedores_iniciales):
        
        # setear parametros del puerto
        self.env = env
        self.debug = debug
        self.replica = replica
        self.log_file = log_file
        self.num_estaciones_descarga_camiones = sigma
        self.num_gruas_disponibles = gamma
        self.capacidad_max_camiones = kappa
        self.capacidad_almacenamiento_total = psi
        self.probabilidad_contenedor_refrigerado = rho
        self.periodo_entre_inspecciones = eta
        self.umbral_solicitud_buque = tau_call                  # np.ceil(0.7*psi)
        self.primer_umbral_asignar_gruas = tau_1                # np.ceil(0.8*psi)
        self.segundo_umbral_asignar_gruas = tau_2               # np.ceil(0.95*psi) 
        self.num_gruas_asignadas_al_buque_v1 = delta_1          # np.ceil(0.8*gamma)
        self.num_gruas_asignadas_al_buque_v2 = delta_2          # np.ceil(0.9*gamma)
        self.num_gruas_asignadas_al_buque_v3 = delta_3          # gamma

        # recursos
        self.estaciones_camiones = s.Resource(
            self.env, self.num_estaciones_descarga_camiones
            )
        self.espacio_descarga_trenes = s.Resource(self.env)
        self.gruas = s.PriorityResource(
            self.env, self.num_gruas_disponibles
            )
        self.contenedor_contenedores = s.Container(
            self.env, self.capacidad_almacenamiento_total, contenedores_iniciales
            )

        # variables de la simulación
        self.camiones_en_puerto = 0
        self.buque_activo = False
        self.tiempo_llegada_buque_actual = None

        # métricas para análizar camiones
        self.camiones_que_llegan = 0
        self.camiones_atendidos = 0
        self.camiones_rechazados = 0
        self.camiones_entran_refrigerados = 0
        self.total_tiempos_de_espera_camiones = 0.0
        self.total_espera_finalizada_camiones = 0.0
        self.tiempos_espera_camiones = []

        # métricas para análizar tren y buque
        self.tiempos_de_estadia_buques = []
        self.tiempos_de_llegada_1er_tren = []
        self.tiempos_de_llegada_2do_tren = []
    
    def setear_parametros_distribuciones(self, landa, min_contenedor_camion, 
            max_contenedor_camion, tiempo_min_1er_tren, tiempo_max_1er_tren, 
            tiempo_min_2do_tren, tiempo_max_2do_tren, min_contenedor_tren, 
            max_contenedor_tren, shape_descarga, scale_descarga,
            shape_carga, scale_carga, shape_llegada_buque, scale_llegada_buque, 
            factor_capacidad_min, factor_capacidad_max):
        # parámetros del camión
        self.landa = landa
        self.min_contenedor_camion = min_contenedor_camion
        self.max_contenedor_camion = max_contenedor_camion

        # parámetros de los trenes
        self.tiempo_min_1er_tren = tiempo_min_1er_tren
        self.tiempo_max_1er_tren = tiempo_max_1er_tren
        self.tiempo_min_2do_tren = tiempo_min_2do_tren
        self.tiempo_max_2do_tren = tiempo_max_2do_tren
        self.min_contenedor_tren = min_contenedor_tren
        self.max_contenedor_tren = max_contenedor_tren

        # parámetros de las gruas
        self.shape_descarga = shape_descarga
        self.scale_descarga = scale_descarga
        self.shape_carga = shape_carga
        self.scale_carga = scale_carga

        # parámetros del buque
        self.shape_llegada_buque = shape_llegada_buque
        self.scale_llegada_buque = scale_llegada_buque
        self.factor_capacidad_min = factor_capacidad_min
        self.factor_capacidad_max = factor_capacidad_max

    def iniciar_simulacion(self, tiempo, replica, seed, nombre_log=None):
        """
        Ejecuta la simulación.
        - tiempo:     duración en horas
        - seed:       semilla aleatoria
        - nombre_log: ruta del archivo de log (None = sin archivo)
        """
        # Abrir archivo de log si se pidió
        if nombre_log:
            self.log_file = open(nombre_log, "w", encoding="utf-8")
        else:
            self.log_file = None    

        print(f"\n=== Iniciado Simulación {replica} ===")

        # setear seed
        self.rng = np.random.default_rng(seed=seed)

        # procesos de la simulación
        self.env.process(self.__generar_camiones())
        self.env.process(self.__generar_trenes())
        self.env.process(self.__inspeccionar_inventarios())

        # iniciar simulación
        self.env.run(until = tiempo)

        # Reportar métricas al final
        metricas = self.imprimir_metricas()

        # Cerrar archivo de log
        if self.log_file:
            self.log_file.close()
            self.log_file = None

        return metricas
    
    def iniciar_simulacion_estado_estacionario(self, tiempo, replica, seed, 
                                               nombre_log=None):
        """
        Ejecuta la simulación.
        - tiempo:     duración en horas
        - seed:       semilla aleatoria
        - nombre_log: ruta del archivo de log (None = sin archivo)
        """
        # Abrir archivo de log si se pidió
        if nombre_log:
            self.log_file = open(nombre_log, "w", encoding="utf-8")
        else:
            self.log_file = None    

        print(f"\n=== Iniciado Simulación {replica} ===")

        # setear seed
        self.rng = np.random.default_rng(seed=seed)

        # procesos de la simulación
        self.env.process(self.__generar_camiones())
        self.env.process(self.__generar_trenes())
        self.env.process(self.__inspeccionar_inventarios())

        # iniciar simulación
        self.env.run(until = tiempo)

        # Cerrar archivo de log
        if self.log_file:
            self.log_file.close()
            self.log_file = None

        return self.tiempos_espera_camiones, self.camiones_atendidos

    def __generar_camiones(self):

        num_camion = 1

        while True:
            # tiempo entre llegadas - Exp(100 camiones/hora)
            t_entre_llegadas = self.rng.exponential(1/self.landa)

            # Esperamos hasta que llegue un nuevo camión
            yield self.env.timeout(t_entre_llegadas)

            # cantidad de contenedores del camión: Nc
            contenedores_camion = int(self.rng.integers(self.min_contenedor_camion, self.max_contenedor_camion, size=1, endpoint=True)[0])

            # tipo de camión: R
            tipo_camion = int(self.rng.binomial(
                n=1, 
                p=self.probabilidad_contenedor_refrigerado
                ))
            tipo = "Refrigerado" if tipo_camion == 1 else "Estándar"

            # Imprimir y/o escribir llegada del camión
            self.__log(
                f"{self.momento()}" + 
                f"\tCamion {num_camion} llega al puerto. Tipo:" + 
                f" {tipo}. Contenedores: {contenedores_camion}"
                )
            
            # Contabilizar llegada del camión 
            self.camiones_que_llegan += 1

            # Descarga del camión
            # no ocupamos "yield" aquí porque la reposición es un proceso indep.
            self.env.process(
                self.__camion(num_camion, contenedores_camion, tipo_camion)
                )

            num_camion += 1
            
    def __camion(self, num_camion, contenedores_camion, tipo_camion):
        # si no hay espacio para mas camiones en el puerto, se marcha
        if self.camiones_en_puerto >= self.capacidad_max_camiones:
            # contabilizar camion rechazado
            self.camiones_rechazados += 1

            self.__log(
                f"{self.momento()}" + 
                f"\tCamión {num_camion} abandona el puerto pues no hay" + 
                f" espacio. Ocupación actual de " + 
                f"{self.camiones_en_puerto} camiones"
            )
            
            return
        
        self.__log(
            f"{self.momento()}" + 
            f"\tCamion {num_camion} puede entrar al puerto. " + 
            f"Ocupación actual de {self.camiones_en_puerto} camiones"
        )

        # Contar tiempo de espera y contabilizar camion en puerto
        tiempo_llegada = self.env.now
        self.camiones_en_puerto += 1
        if tipo_camion == 1:
            self.camiones_entran_refrigerados += 1

        self.__log(
            f"{self.momento()}\tCamión {num_camion} se le asignará" +
            f" una estación de descarga.  Estaciones ocupadas = " + 
            f"{self.estaciones_camiones.count}. Largo cola = " + 
            f"{len(self.estaciones_camiones.queue)}"
        )

        # pedir estación de descarga
        with self.estaciones_camiones.request() as req_est:
            # Se espera si es que no hay estación de descarga disponible
            yield req_est

            self.__log(
                f"{self.momento()}\tCamión {num_camion} se le asignó" +
                f" una estación de descarga.  Estaciones ocupadas = " + 
                f"{self.estaciones_camiones.count}. Largo cola = " + 
                f"{len(self.estaciones_camiones.queue)}. " + 
                f"Grúas ocupadas: {self.gruas.count}"
            )

            # pedir grúa dependiendo de la prioridad
            prioridad = 3 if tipo_camion == 1 else 4 # refrigerador=3, normal=4
            with self.gruas.request(priority=prioridad) as req_grua:
                # Se espera si es que no hay grúas disponibles
                yield req_grua

                self.__log(
                    f"{self.momento()}\tCamión {num_camion} se le " + 
                    f"asignó una grúa. Prioridad = {prioridad}. " + 
                    f"Grúas ocupadas: {self.gruas.count}"
                )

                # actualizar métricas de espera en cola
                tiempo_espera = self.env.now - tiempo_llegada
                self.tiempos_espera_camiones.append(tiempo_espera)
                self.total_tiempos_de_espera_camiones += tiempo_espera
                self.total_espera_finalizada_camiones += 1

                self.__log(
                    f"{self.momento()}\tCamión {num_camion} ve si " + 
                    f"hay espacio para poner contenedores. Espacio" + 
                    f" ocupado/reservado: " + 
                    f"{self.contenedor_contenedores.level}." +
                    f" Contenedores: {contenedores_camion}"
                )

                # reservar los espacios para los contenedores de golpe
                yield self.contenedor_contenedores.put(contenedores_camion)

                self.__log(
                    f"{self.momento()}\tCamión " + 
                    f"{num_camion} empieza a descargar"
                )

                # descargar uno a uno los contenedores
                for _ in range(contenedores_camion):
                    tiempo_descarga = self.rng.gamma(shape=self.shape_descarga, scale=self.scale_descarga) / 60
                    yield self.env.timeout(tiempo_descarga)

        self.__log(
            f"{self.momento()}\tCamión {num_camion} termina de " + 
            f"descargarse por la grúa los {contenedores_camion} " + 
            f"contenedores y se va del puerto. " +
            f"Contenedores en puerto = " + 
            f"{self.contenedor_contenedores.level}"
        )

        # actualizamos variables de estado y métricas
        self.camiones_en_puerto -= 1
        self.camiones_atendidos += 1

    def __generar_trenes(self):
        dia = 0
        while True:
            # tiempo de llegada del tren de la mañana - Unif(8, 10)
            t_llegada_tren_mañana = self.rng.uniform(self.tiempo_min_1er_tren, self.tiempo_max_1er_tren, size=1)[0]

            # Guardar tiempo de llegada del tren 1
            self.tiempos_de_llegada_1er_tren.append(t_llegada_tren_mañana)

            # Esperamos hasta que llegue el tren de la mañana
            yield self.env.timeout(dia * 24 + t_llegada_tren_mañana - self.env.now)

            # generar contenedores del tren matutino Nt ~ Uniforme[30, 40] discreta
            contenedores_tren_mañana = int(self.rng.integers(self.min_contenedor_tren, self.max_contenedor_tren, endpoint=True))

            # descarga del tren
            # no ocupamos "yield" aquí porque la reposición es un proceso indep.
            self.env.process(self.__tren(1 + 2*dia, contenedores_tren_mañana))

            # tiempo de llegada del tren de la tarde - Unif(17, 19)
            t_llegada_tren_tarde = self.rng.uniform(self.tiempo_min_2do_tren, self.tiempo_max_2do_tren, size=1)[0]

            # Guardar tiempo de llegada del tren 1
            self.tiempos_de_llegada_2do_tren.append(t_llegada_tren_tarde)

            # Esperamos hasta que llegue el tren de la tarde
            yield self.env.timeout(dia * 24 + t_llegada_tren_tarde - self.env.now)

            # generar contenedores del tren tardío Nt ~ Uniforme[30, 40] discreta
            contenedores_tren_tarde = int(self.rng.integers(self.min_contenedor_tren, self.max_contenedor_tren, endpoint=True))

            # descarga del tren
            # no ocupamos "yield" aquí porque la reposición es un proceso indep.
            self.env.process(self.__tren(2 + 2*dia, contenedores_tren_tarde))

            dia += 1

    def __tren(self, num_tren, contenedores_tren):
        # verificar espacio de descarga de trenes
        if self.espacio_descarga_trenes.count >= 1:
            self.__log(
                f"{self.momento()}\tTren {num_tren} abandona el " + 
                f"puerto pues no hay espacio. Ocupación actual de " + 
                f"{self.espacio_descarga_trenes.count} tren"
            )

            return
        
        self.__log(
            f"{self.momento()}\tTren {num_tren} puede entrar al puerto. " + 
            f"Contenedores: {contenedores_tren}. Ocupación actual de 0 tren."
        )

        self.__log(
            f"{self.momento()}\tTren {num_tren} entró al puerto. " + 
            f"Contenedores: {contenedores_tren}. Ocupación actual de 1 tren."
        )
            
        # tiempo de llegada del tren al puerto
        tiempo_llegada = self.env.now
        prioridad = 2

        # Cada contenedor tiene su propio tipo, el tren puede tener ambos tipos
        tipos = self.rng.binomial(n=1, 
                                  p=self.probabilidad_contenedor_refrigerado, 
                                  size=contenedores_tren)
        
        with self.espacio_descarga_trenes.request() as req_espacio:
            # esperar hasta que haya un espacio disponible, solo hay uno :)
            yield req_espacio

            self.__log(
                f"{self.momento()}\tTren {num_tren} se coloca en la zona de" + 
                f" descarga. Ahora pedirá una grúa. Prioridad: {prioridad}" + 
                f"Espacio ocupado/reservado: " + 
                f"{self.contenedor_contenedores.level}" +
                f"Contenedores: {contenedores_tren}"
            )
            
            with self.gruas.request(priority=prioridad) as req_grua:
                # esperar hasta que se haya asignado una grúa
                yield req_grua

                espacio_ocup_reser = (
                        self.contenedor_contenedores.level + contenedores_tren
                        )

                self.__log(
                    f"{self.momento()}\tTren {num_tren} se asignó una grúa. " + 
                    f"Espacio ocupado/reservado: {espacio_ocup_reser}" +
                    f"Grúas ocupadas: {self.gruas.count}. "
                )
                    
                # reservar los contenedores de golpe
                yield self.contenedor_contenedores.put(contenedores_tren)

                self.__log(
                    f"{self.momento()}\tTren {num_tren} se empieza a descargar"
                )

                # descargar uno a uno los contenedores
                for _ in range(contenedores_tren):
                    tiempo_descarga = self.rng.gamma(shape=self.shape_descarga, scale=self.scale_descarga) / 60
                    yield self.env.timeout(tiempo_descarga)

        self.__log(
            f"{self.momento()}\tTren {num_tren} termina de descargarse por" + 
            f" la grúa los {contenedores_tren} contenedores y se va del " + 
            f"puerto. Contenedores en puerto = " + 
            f"{self.contenedor_contenedores.level}"
        )

    def __inspeccionar_inventarios(self):
        # revisar periodicamente
        while True:
            # Espera hasta que se cumplan 2 horas
            yield self.env.timeout(self.periodo_entre_inspecciones)

            if self.contenedor_contenedores.level >= self.umbral_solicitud_buque:
                if not self.buque_activo:

                    self.__log(
                        f"{self.momento()}\tRevisión de contenedores." +
                        f" Hay {self.contenedor_contenedores.level}" + 
                        f", se debe llamar un buque."
                    )

                    # activamos la flag del buque
                    self.buque_activo = True

                    # tiempo que tarda en llegar el buque al puerto
                    tiempo_llegada_viaje_buque = self.scale_llegada_buque*self.rng.weibull(self.shape_llegada_buque)

                    # esperar a que llegué el buque
                    self.env.process(self.__esperar_y_cargar_buque(tiempo_llegada_viaje_buque))

    def __esperar_y_cargar_buque(self, tiempo_llegada):
        # esperar que llegué el buque
        yield self.env.timeout(tiempo_llegada)
        yield self.env.process(self.__buque())

    def __buque(self):
        # registar el tiempo de llegada
        tiempo_llegada = self.env.now
        self.tiempo_llegada_buque_actual = tiempo_llegada

        # generar Cb contenedores a cargar al buque
        u = self.rng.uniform(self.factor_capacidad_min, self.factor_capacidad_max)
        contenedores_a_cargar = np.floor(
            self.capacidad_almacenamiento_total * u / 100
            )
        
        self.__log(
            f"{self.momento()}\tEl buque ha llegado al puerto. Tiene " +
            f"una capacidad para {contenedores_a_cargar} contenedores."
        )
        
        # asignar cantidad de gruas según cantidad de contenedores
        if self.contenedor_contenedores.level < self.primer_umbral_asignar_gruas:
            num_gruas_carga = self.num_gruas_asignadas_al_buque_v1
        elif self.contenedor_contenedores.level < self.segundo_umbral_asignar_gruas:
            num_gruas_carga = self.num_gruas_asignadas_al_buque_v2
        else:
            num_gruas_carga = self.num_gruas_asignadas_al_buque_v3

        # cantidad de contenedores que debería cargar cada grúa
        contenedores_por_grua = np.full(
            int(num_gruas_carga), 
            int(contenedores_a_cargar) // int(num_gruas_carga)
            )

        # si faltan contenedores por cargar, se reparten los contenedores en grúas
        sobrante = int(contenedores_a_cargar) % int(num_gruas_carga)
        contenedores_por_grua[:sobrante] += 1

        # guardamos los procesos
        procesos = []

        # procesar cada grúa
        for i, cargita in enumerate(contenedores_por_grua):
            procesos.append(self.env.process(self.__grua_carga_buque(i, cargita)))
        
        # esperamos a que todos los eventos terminen de ejecutarse
        yield s.AllOf(self.env, procesos)
        
        # tiempo del buque en el puerto
        tiempo_buque = self.env.now - tiempo_llegada
        self.tiempos_de_estadia_buques.append(tiempo_buque)
        self.buque_activo = False
        self.tiempo_llegada_buque_actual = None

        self.__log(
            f"{self.momento()}\tEl buque se ha cargado por completo " +
            f"en {tiempo_buque} horas. El buque se va del puerto. "
        )

    def __grua_carga_buque(self, num_grua, contenedores_a_cargar):
        # el buque tiene prioridad 1 (máxima)
        prioridad = 1

        # pedir grúa dependiendo de la prioridad
        with self.gruas.request(priority=prioridad) as req_grua:
            # Se espera si es que no hay grúas disponibles
            yield req_grua

            self.__log(
                f"{self.momento()}\tGrúa {num_grua} fue asignada " + 
                f"al buque. Máxima prioridad. " + 
                f"Empieza a cargar contenedores. " +
                f"Grúas ocupadas: {self.gruas.count}. "
            )

            # manejar caso extremo de que ya se haya sacado contenedores
            contenedores_reales = min(
                int(contenedores_a_cargar), 
                int(self.contenedor_contenedores.level)
            )

            # reservar los espacios para los contenedores de golpe
            yield self.contenedor_contenedores.get(contenedores_reales)

            # cargar uno a uno los contenedores
            for _ in range(int(contenedores_reales)):
                tiempo_carga = self.rng.gamma(shape=self.shape_carga, scale=self.scale_carga) / 60
                yield self.env.timeout(tiempo_carga)

            self.__log(
                f"{self.momento()}\tGrúa {num_grua} cargó los " + 
                f"{contenedores_reales} contenedores al buque."
            )

    def momento(self):
        now = self.env.now
        if isinstance(now, np.ndarray):
            now = now[0]
        dia_actual = int(now // 24) + 1
        hora_actual = now % 24
        return f"[Día {dia_actual} hora {hora_actual:.3f}]"

    def __log(self, msg):
        """Escribe en consola y/o archivo de log según configuración."""
        if self.debug:
            print(msg)
        if self.log_file:
            self.log_file.write(msg + "\n")

    def imprimir_metricas(self):
        """Calcula y reporta las 3 métricas de interés."""

        # Si hay un buque que llegó pero no terminó de cargarse,
        # se contabiliza su estadía parcial hasta el corte de simulación
        if self.buque_activo and self.tiempo_llegada_buque_actual is not None:
            estadia_parcial = self.env.now - self.tiempo_llegada_buque_actual
            self.tiempos_de_estadia_buques.append(estadia_parcial)
            self.__log(
                f"[CORTE] Buque aún en puerto al finalizar la simulación. "
                f"Estadía parcial contabilizada: {estadia_parcial:.4f} horas."
            )

        # camiones que no se alcanzaron a descargar
        camiones_en_proceso_al_corte = (
            self.camiones_que_llegan 
            - self.camiones_rechazados 
            - self.camiones_atendidos
        )

        # Métrica 1: Espera media de camiones atendidos (en minutos) 
        if self.total_espera_finalizada_camiones > 0:
            espera_media_min = (
                self.total_tiempos_de_espera_camiones / self.total_espera_finalizada_camiones
            ) * 60  # convertir horas → minutos
        else:
            espera_media_min = 0.0

        # Métrica 2: Tasa de rechazo de camiones 
        total_camiones = self.camiones_atendidos + self.camiones_rechazados
        tasa_rechazo = (
            self.camiones_rechazados / total_camiones 
            if total_camiones > 0 else 0.0
        )

        # Métrica 3: Tiempos de estadía de buques 
        num_buques = len(self.tiempos_de_estadia_buques)
        tiempo_total_buque_en_puerto = np.sum(self.tiempos_de_estadia_buques)

        # Métrica 4: Tiempo medio de llegada de trenes
        tiempo_medio_1er_tren = np.sum(self.tiempos_de_llegada_1er_tren) / len(self.tiempos_de_llegada_1er_tren)
        tiempo_medio_1er_tren = round(tiempo_medio_1er_tren, 3)
        tiempo_medio_2do_tren = np.sum(self.tiempos_de_llegada_2do_tren) / len(self.tiempos_de_llegada_2do_tren)
        tiempo_medio_2do_tren = round(tiempo_medio_2do_tren, 3)

        resumen = (
            f"\n{'='*50}\n"
            f"Resultados de la simulación del puerto replica {self.replica} \n"
            f"{'='*50}\n"
            f"Camiones llegados:                {total_camiones}\n"
            f"Camiones rechazados:              {self.camiones_rechazados}\n"
            f"Camiones atendidos:               {self.camiones_atendidos}\n"
            f"Camiones en proceso al corte:     {camiones_en_proceso_al_corte}\n"  # ← agregar
            f"Camiones atendidos refrigerados:  {self.camiones_entran_refrigerados}\n"
            f"Tiempo Medio Llegada 1er Tren:    {tiempo_medio_1er_tren}\n"
            f"Tiempo Medio Llegada 2do Tren:    {tiempo_medio_2do_tren}\n"
            f"Buques que llegan al puerto:      {num_buques}\n"
            f"\n{'='*50}\n"
            f"Variables de output replica {self.replica} \n"
            f"{'='*50}"
            f"\n[Métrica 1] Espera media camiones atendidos:\n"
            f"  {espera_media_min:.4f} minutos\n"
            f"\n[Métrica 2] Tasa de rechazo de camiones:\n"
            f"  {tasa_rechazo:.4f} ({tasa_rechazo*100:.2f}%)\n"
            f"\n[Métrica 3] Tiempos de estadía de buques ({num_buques} buques):\n"
        )

        for i, t in enumerate(self.tiempos_de_estadia_buques):
            resumen += f"  Buque {i+1}: {t:.4f} horas\n"

        if num_buques != 0:
            resumen += f"Tiempo total buques puerto: {tiempo_total_buque_en_puerto:.4f} horas\n"

        elif num_buques == 0:
            resumen += "  (ningún buque completó su estadía)\n"

        resumen += f"{'='*50}\n"

        self.__log(resumen)

        # retornar métricas para el main (útil para múltiples réplicas)
        return espera_media_min, tasa_rechazo, self.tiempos_de_estadia_buques
