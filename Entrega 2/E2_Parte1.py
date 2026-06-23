import simpy
import numpy as np
import math
import os
import sys
import contextlib
from E2_Clientes import *


""" PROYECTO - Entrega 2 - PARTE 1 - DIEGO BUSTOS LAGOS
COMENTARIOS: Simulación basada en los documentos de clase 
(pdf + script de python).

"""

class Operacion_Supermercado():
    def __init__(self, env, debug = True):
        self.env = env
        self.debug = debug

        # Parámetros
        self.capacidad_maxima = 200 #limitante de entrada de clientes al supermercado
        self.capacidad_almacen = 50
        self.capacidad_verduleria = 30
        self.capacidad_panaderia = 15
        self.capacidad_refrigerados = 20

        self.capacidad_items_almacen = 12000
        self.capacidad_items_verduleria = 1800
        self.capacidad_items_panaderia = 1200
        self.capacidad_items_refrigerados = 3500

        # Stop_event para controlar el fin de la simulación
        self.stop_event = env.event() 

        # Contadores  
        # Ocupaciones actuales
        self.ocupacion_actual = 0
        self.total_clientes_llegaron = 0
        self.clientes_rechazados = 0
        self.ordenes_reposicion = 0

        self.utilidades_generadas = 0 #antes de irse cada cliente se actualizara esta métrica

        self.costos_operativos_diarios = 0

        self.clientes_preferentes_por_hora = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.clientes_normales_por_hora = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

        self.productos_comprados_verduleria = 0
        self.productos_comprados_panaderia = 0
        self.productos_comprados_almacen = 0
        self.productos_comprados_refrigerados = 0

        self.clientes_almacen = 0
        self.clientes_verduleria = 0
        self.clientes_panaderia = 0
        self.clientes_refrigerados = 0
        self.clientes_almacen_express = 0

        self.clientes_autoservicio = 0
        self.clientes_normal = 0
        self.clientes_preferente = 0


        # Variables de tiempo y uso para esperas
        self.espera_secciones = {'Verdulería': 0.0, 'Panadería': 0.0, 'Almacén': 0.0, 'Refrigerados': 0.0} #tiempo total de espera en cada sección
        self.espera_balanzas = {'Verdulería': 0.0, 'Panadería': 0.0}
        self.uso_balanzas = {'Verdulería': 0, 'Panadería': 0} #Notar que no todos los que entran a verdurería o panadería  usan balanza
        self.espera_cajas = {'Autoservicio': 0.0, 'Normal': 0.0, 'Preferente': 0.0}
        self.tiempo_permanencia_clientes = {'normal': 0.0, 'preferente': 0.0}
        self.total_clientes_completados = {'normal': 0, 'preferente': 0}


        #Recursos
        #recursos para cada sección, con capacidad definida
        self.estacion_almacen = simpy.Resource(env, capacity=self.capacidad_almacen) 
        self.estacion_verduleria = simpy.Resource(env, capacity=self.capacidad_verduleria)
        self.estacion_panaderia = simpy.Resource(env, capacity=self.capacidad_panaderia)   
        self.estacion_refrigerados = simpy.Resource(env, capacity=self.capacidad_refrigerados)
        self.balanza_verduleria = simpy.Resource(env, capacity=3) 
        self.balanza_panaderia = simpy.Resource(env, capacity=2)  
        # Reponedores
        self.reponedor = simpy.Resource(env, capacity=2)
        #cajas
        # 4 cajas de autoservicio icon una única fila
        self.caja_autoservicio = simpy.Resource(env, capacity=4)
        # 1 caja preferente (única)
        self.caja_preferente = simpy.PriorityResource(env, capacity=1) 
        # 3 cajas normales independientes
        self.caja_normal = [simpy.PriorityResource(env, capacity=1) for _ in range(3)]
        
        #Recursos Consumibles: Se asume que empiezan llenos al inicio de la simulación
        self.estanque_almacen = simpy.Container(env, init=self.capacidad_items_almacen, capacity=self.capacidad_items_almacen)
        self.estanque_verduleria = simpy.Container(env, init=self.capacidad_items_verduleria, capacity=self.capacidad_items_verduleria)
        self.estanque_panaderia = simpy.Container(env, init=self.capacidad_items_panaderia, capacity=self.capacidad_items_panaderia)
        self.estanque_refrigerados = simpy.Container(env, init=self.capacidad_items_refrigerados, capacity=self.capacidad_items_refrigerados)

        # Para calcular los promedios ponderados por el tiempo en cada estanque
        self.area_productos = {
            self.estanque_almacen: 0.0,
            self.estanque_verduleria: 0.0,
            self.estanque_panaderia: 0.0,
            self.estanque_refrigerados: 0.0
        }
        self.ultimo_tiempo = {
            self.estanque_almacen: 0.0,
            self.estanque_verduleria: 0.0,
            self.estanque_panaderia: 0.0,
            self.estanque_refrigerados: 0.0
        }

        # Interruptores booleanos
        self.solicitud_reabastecimiento = {
            'Almacen': False,
            'Verduleria': False,
            'Panaderia': False,
            'Refrigerados': False,
        }


       


    def iniciar_simulacion(self, seed, tiempo_limite = 719): #cierra antes de las 21:00
        # Guardar seed en la instancia para reportes/depuración
        self.seed = seed
        # Setear seed
        self.rng = np.random.default_rng(seed=seed)
        #Llamar a los procesos de llegada de clientes
        self.env.process(self.__llegada_preferentes())
        self.env.process(self.__llegada_normales())

        #Llamar al proceso de revisión de mercadería (Losprocesos se inspección son independientes) #REVISAR
        self.env.process(self.__revisar_seccion('Almacen'))
        self.env.process(self.__revisar_seccion('Verduleria'))
        self.env.process(self.__revisar_seccion('Panaderia'))
        self.env.process(self.__revisar_seccion('Refrigerados'))

        # Configuración del fin de la simulación
        # Guardar tiempo límite y lanzar monitor que cerrará la entrada a las 21:00
        self.tiempo_limite = tiempo_limite                                                      #REVISAR FIN EN 20:59 0 EN 21:00
 
        # Lanzar monitor de cierre
        self.env.process(self.__cierre_supermercado())
        self.env.process(self.__cierre_inventarios())
        
        # Ejecutar hasta que el monitor dispare stop_event
        self.env.run(until=self.stop_event)

    def __actualizar_area_inventario(self, estanque): #Es como una integral pero sin diferencial
        # Solo sumamos área si aún no han pasado los 720 min (21:00 hrs)
        if self.ultimo_tiempo[estanque] < 720:
            tiempo_actual = min(self.env.now, 720) # Fuerza el límite de cálculo
            dt = tiempo_actual - self.ultimo_tiempo[estanque] # Diferencia de tiempo
            self.area_productos[estanque] += dt * estanque.level 
            self.ultimo_tiempo[estanque] = tiempo_actual

    def __cierre_inventarios(self):
        # Espera exactamente hasta las 21:00 (720 min) y cierra el cálculo
        # Es NECESARIO porque si un estanque no se altera  hasta el final de la simulación, perderíamos esos últimos 30 min en el promedio.
        yield self.env.timeout(720)
        for estanque in self.area_productos.keys():
            self.__actualizar_area_inventario(estanque)

    def __cierre_supermercado(self):
        # Esperar hasta la hora de cierre (tiempo_limite en minutos desde inicio)
        yield self.env.timeout(max(0, self.tiempo_limite - self.env.now))
        
        # Si ya está vacío, terminar inmediatamente
        if self.ocupacion_actual == 0:
            self.__calcular_costos_operativos_diarios()
            if not self.stop_event.triggered:
                self.stop_event.succeed()
            return
        # Si hay clientes, esperar hasta que quede vacío (sondeo cada minuto)
        while self.ocupacion_actual > 0:
            yield self.env.timeout(1)
        self.__calcular_costos_operativos_diarios()
        if not self.stop_event.triggered:
            self.stop_event.succeed()

    def __calcular_costos_operativos_diarios(self):
        # Costo base diario: 14 trabajadores * 27.000
        costo_base = 14 * 27000
        # Calculo minutos abiertos después de las 21:00
        minutos_excedidos = max(0, self.env.now - self.tiempo_limite)
        # Costo extra por 7 trabajadores del turno tarde
        costo_extra = 7 * 150 * minutos_excedidos
        self.costos_operativos_diarios = costo_base + costo_extra

        # if self.debug:
        #     self.__log(f"Costos operativos diarios calculados: {self.costos_operativos_diarios:.2f}.")

    def __llegada_preferentes(self):
        tasas = {
            9: 12, 10: 18, 11: 17, 12: 12, 13: 12, 14: 8,
            15: 9, 16: 12, 17: 13, 18: 11, 19: 10, 20: 4
        }
        yield from self.__llegadas_secuencial("preferente", tasas)

    def __llegada_normales(self):
        tasas = {
            9: 28, 10: 42, 11: 58, 12: 78, 13: 98, 14: 82,
            15: 56, 16: 68, 17: 92, 18: 134, 19: 145, 20: 96
        }
        yield from self.__llegadas_secuencial("normal", tasas)

    def __llegadas_secuencial(self, tipo_cliente, tasas):
        for hora, tasa in tasas.items():
            tiempo_inicio = (hora - 9) * 60
            tiempo_fin = tiempo_inicio + 60

            # Esperar hasta que comience el bloque (solo relevante para el primero)
            if tiempo_inicio > self.env.now:
                yield self.env.timeout(tiempo_inicio - self.env.now)

            # Generar llegadas dentro del bloque horario
            while True:
                tiempo_llegada = self.rng.exponential(60.0 / tasa)

                if self.env.now + tiempo_llegada >= tiempo_fin or self.env.now + tiempo_llegada >= self.tiempo_limite:
                    # Avanzar el tiempo hasta el fin del bloque si el cliente no alcanza a llegar
                    tiempo_restante = tiempo_fin - self.env.now
                    if tiempo_restante > 0 and self.env.now < tiempo_fin:
                        yield self.env.timeout(tiempo_restante)
                    break

                yield self.env.timeout(tiempo_llegada)

                cliente = Clientes(
                    id_cliente=self.total_clientes_llegaron + 1,
                    tiempo_llegada=self.env.now,
                    tipo_cliente=tipo_cliente,
                    rng=self.rng
                )
                self.__gestion_entrada(cliente)
    # cambios 07/06
    # def __llegadas_bloque(self, tipo_cliente, hora, tasa):
    #     tiempo_inicio = (hora - 9) * 60
    #     tiempo_fin = tiempo_inicio + 60
        
    #     # Esperar hasta que comience el bloque horario
    #     if tiempo_inicio > self.env.now:
    #         yield self.env.timeout(tiempo_inicio - self.env.now)
            
    #     while True:
    #         tiempo_llegada = self.rng.exponential(60.0 / tasa)
            
    #         # Si el cliente llega fuera del bloque de 1 hora o post-cierre, detenemos este bloque
    #         if self.env.now + tiempo_llegada >= tiempo_fin or self.env.now + tiempo_llegada >= self.tiempo_limite:
    #             break
                
            

    #         yield self.env.timeout(tiempo_llegada)
            
    #         # Ojo que en log de muestra parten con el cliente 0, en esta modelación se inicia con cliente = 1
    #         cliente = Clientes(id_cliente = self.total_clientes_llegaron + 1, tiempo_llegada = self.env.now, tipo_cliente = tipo_cliente, rng = self.rng)
    #         self.__gestion_entrada(cliente)

    def __gestion_entrada(self, cliente):                               #REVISAR: Se pueden definir nuevas métricas a partir de este punto
        # Este proceso se encarga de gestionar la entrada del cliente al supermercado, actualizando las métricas correspondientes.
        # Actualizamos metricas
        self.total_clientes_llegaron += 1
        if self.debug:
            self.__log(f"Cliente {cliente.id_cliente} llega al supermercado. Tipo: {cliente.tipo_cliente}. Visitará : {', '.join(cliente.secciones_a_visitar)}.")

        # Rellenar contadores por hora ANTES de verificar la capacidad
        # para asegurar que se registre la llegada de todos los clientes
        hora_del_dia = int(self.env.now / 60)
        if 0 <= hora_del_dia < 12:
            if cliente.tipo_cliente == 'preferente':
                self.clientes_preferentes_por_hora[hora_del_dia] += 1
            else: # 'normal'
                self.clientes_normales_por_hora[hora_del_dia] += 1

        # Si el cliente es rechazado por capacidad, no se ejecuta este proceso.
        if self.ocupacion_actual < self.capacidad_maxima:
            # El cliente entra al supermercado
            self.ocupacion_actual += 1
            if self.debug:
                self.__log(f"Cliente {cliente.id_cliente} entra al supermercado. Ocupación actual: {self.ocupacion_actual}.")

            # Rellenar contadores de clientes que visitan cada sección
            if cliente.bool_verduleria:
                self.clientes_verduleria += 1
            if cliente.bool_panaderia:
                self.clientes_panaderia += 1
            if cliente.bool_almacen:
                self.clientes_almacen += 1
            if cliente.bool_refrigerados:
                self.clientes_refrigerados += 1
            if cliente.bool_express:
                self.clientes_almacen_express += 1

            self.env.process(self.__recorrido_cliente_secciones(cliente))

        else:
            # El cliente es rechazado por capacidad
            self.clientes_rechazados += 1
            if self.debug:
                self.__log(f"Cliente {cliente.id_cliente} no puede entrar, capacidad máxima alcanzada. Ocupación actual: {self.ocupacion_actual}.")

    def __recorrido_cliente_secciones(self, cliente):
        # Este proceso se encarga de modelar el recorrido del cliente por las secciones del supermercado, actualizando las métricas correspondientes.
        # Para cada sección que el cliente visite, se simula el tiempo de permanencia y se actualizan las métricas.
        for bool_sec, nombre_sec, estacion_sec, estanque_sec in (
            (cliente.bool_verduleria, 'Verdulería' ,self.estacion_verduleria, self.estanque_verduleria),
            (cliente.bool_panaderia, 'Panadería', self.estacion_panaderia, self.estanque_panaderia),
            (cliente.bool_almacen, 'Almacén', self.estacion_almacen, self.estanque_almacen),
            (cliente.bool_refrigerados, 'Refrigerados', self.estacion_refrigerados, self.estanque_refrigerados),
        ):
            if bool_sec:  # Si el cliente visita esta sección
                #1RO: modelación de entrada o espera en cola
                if self.debug:
                    self.__log(f"Cliente {cliente.id_cliente} se dirige a {nombre_sec}, con ocupación: {estacion_sec.count} y {len(estacion_sec.queue)} clientes en espera.")
                
                tiempo_llegada_seccion = self.env.now
                with estacion_sec.request() as request:
                    yield request  # Esperar a que haya espacio en la sección
                    # Se registra cuánto tiempo esperó
                    self.espera_secciones[nombre_sec] += (self.env.now - tiempo_llegada_seccion)

                    #2DO: modelación de tiempo de permanencia en la sección
                    if self.debug:
                        self.__log(f"Cliente {cliente.id_cliente} entra a {nombre_sec} y empieza a comprar. Quiere comprar {cliente.items_por_sector.get(nombre_sec, 0)} productos.")
                    tiempo_en_seccion = cliente.tiempo_por_seccion.get(nombre_sec, 0)
                    yield self.env.timeout(tiempo_en_seccion) 

                    #3RO: actualizar inventarios y metricas específicas de la sección #OBS: revisando el log de muestra se ve que cuando no hay productos el cliente no espera reposición
                    #Tras tiempo en sección, el cliente extrae los items que desea de la sección
                    if estanque_sec.level < cliente.items_por_sector.get(nombre_sec, 0):
                        cantidad_extraida = estanque_sec.level
                    else:
                        cantidad_extraida = cliente.items_por_sector.get(nombre_sec, 0)
                    if cantidad_extraida > 0:
                        self.__actualizar_area_inventario(estanque_sec)
                        yield estanque_sec.get(cantidad_extraida)  # El cliente extrae los items que desea de la sección
                    cliente.items_en_carrito[nombre_sec] = cantidad_extraida
                    
                    # Registrar los productos comprados por sección
                    if nombre_sec == 'Verdulería':
                        self.productos_comprados_verduleria += cantidad_extraida
                    elif nombre_sec == 'Panadería':
                        self.productos_comprados_panaderia += cantidad_extraida
                    elif nombre_sec == 'Almacén':
                        self.productos_comprados_almacen += cantidad_extraida
                    elif nombre_sec == 'Refrigerados':
                        self.productos_comprados_refrigerados += cantidad_extraida
                        
                    if self.debug:
                        self.__log(f"Cliente {cliente.id_cliente} termina de comprar en {nombre_sec}. Extrae {cantidad_extraida} items. Disponibles: {estanque_sec.level}.")
                    
                    
                    #4TO: Si el cliente fue a Verdulería o Panadería, debe pesar sus productos
                    if nombre_sec in ('Verdulería', 'Panadería')  and cantidad_extraida > 0: #con la 2da condición el cliente evita la balanza
                        balanza_sec = self.balanza_verduleria if nombre_sec == 'Verdulería' else self.balanza_panaderia
                        if self.debug:
                            self.__log(f"Cliente {cliente.id_cliente} se dirige a la balanza de {nombre_sec}. Actualmente {balanza_sec.count} ocupadas.")
                        
                        tiempo_llegada_balanza = self.env.now
                        with balanza_sec.request() as request_balanza:
                            yield request_balanza  # Esperar a que haya una balanza disponible
                            # Se registra cuánto tiempo esperó por la balanza
                            self.espera_balanzas[nombre_sec] += (self.env.now - tiempo_llegada_balanza) 
                            self.uso_balanzas[nombre_sec] += 1
                            if self.debug:
                                self.__log(f"Cliente {cliente.id_cliente} empieza a pesar sus productos en una balanza de {nombre_sec}.")
                            
                            #tiempo en pesando items (segundos transformados en minutos)
                            tiempo_en_balanza = cantidad_extraida * self.rng.triangular(10, 20, 30) / 60  # Tiempo en balanza proporcional a la cantidad de items, con distribución triangular entre 10 y 30 segundos por item, convertido a minutos
                            yield self.env.timeout(tiempo_en_balanza)  # Tiempo que el cliente pasa en la balanza
                            if self.debug:
                                self.__log(f"Cliente {cliente.id_cliente} termina de pesar en la balanza de {nombre_sec}. Tiempo en balanza: {tiempo_en_balanza}.")

        # Caso express: toma items de Almacén sin pasar por estación de sección
        if cliente.bool_express:
            if self.debug:
                self.__log(f"Cliente {cliente.id_cliente} se dirige a Caja (express).")

            tiempo_en_seccion = cliente.tiempo_por_seccion.get('Almacén', 0)
            yield self.env.timeout(tiempo_en_seccion)

            cantidad_extraida = cliente.items_por_sector.get('Almacén', 0)
            if cantidad_extraida > 0:
                self.__actualizar_area_inventario(self.estanque_almacen)
                yield self.estanque_almacen.get(cantidad_extraida)
            cliente.items_en_carrito['Almacén'] = cantidad_extraida
            self.productos_comprados_almacen += cantidad_extraida
            if self.debug:
                self.__log(f"Cliente {cliente.id_cliente} compra en estantería junto a cajas. Sacó {cantidad_extraida} items. Disponibles en almacén: {self.estanque_almacen.level}.")

        #Clientes terminan de llenar el carrito y salen de las secciones, dirigiendose a cajas:
        self.env.process(self.__gestion_cliente_caja(cliente))

    def __gestion_cliente_caja(self, cliente):      
        # 1RO: Estado de fila inicial (Preferente y Normal)
        estado_fila = {
            'Preferente': self.caja_preferente.count + len(self.caja_preferente.queue),
            'Normal': min(caja_n.count + len(caja_n.queue) for caja_n in self.caja_normal),
        }

        # Calcular carga/longitud efectiva de cajas de autoservicio 
        if cliente.tipo_cliente == "normal":           
            estado_fila['Autoservicio'] = (((1 if self.caja_autoservicio.count >= 4 else 0) + len(self.caja_autoservicio.queue)) / 3) if cliente.total_items_en_carrito <= 30 else math.inf  # Si el cliente no es elegible para autoservicio
        else: #cliente.tipo_cliente == "preferente"
            estado_fila['Autoservicio'] = (((1 if self.caja_autoservicio.count >= 4 else 0) + len(self.caja_autoservicio.queue)) / 2) if cliente.total_items_en_carrito <= 30 else math.inf#Notar que también se podía escoger cota = 200

        #2DO: Elección de caja según estado de fila y tipo de cliente
        
        # Selección y desempate para cliente normal: preferir Autoservicio, luego una caja Normal (aleatoria!), por último Preferente.
        # Para clientes preferentes, preferir Preferente, luego Autoservicio, luego Normal.
        min_val = min(estado_fila.values())
        candidatos = [k for k, v in estado_fila.items() if v == min_val] # Cajas candidatas con la menor longitud efectiva (varias en caso de empate)

        elegido = None
        elegido_idx = None # Solo se usa para cajas normales, para desempatar entre ellas. Se asigna un valor aleatorio entre los índices de las cajas normales con la menor longitud efectiva. 
        
        if cliente.tipo_cliente == 'normal':
            if 'Autoservicio' in candidatos: #1ra preferencia
                elegido = 'Autoservicio'

            elif 'Normal' in candidatos: #2da preferencia
                # elegir aleatoriamente una de las cajas normales con la menor longitud
                longitudes_normales = [c.count + len(c.queue) for c in self.caja_normal] #lista de longitudes (no todas tienen la longitud mínima)
                min_norm = min(longitudes_normales)
                idxs = [i for i, l in enumerate(longitudes_normales) if l == min_norm] #índices de las cajas normales que tienen la longitud mínima
                elegido = 'Normal'
                elegido_idx = int(self.rng.choice(idxs))  # seleccion aleatoria entre las cajas normales con la menor longitud
            
            else: #3ra preferencia
                elegido = 'Preferente'

        else: #cliente.tipo_cliente == 'preferente': 
            
            if 'Preferente' in candidatos: #1ra preferencia
                elegido = 'Preferente'

            elif 'Normal' in candidatos: #2da preferencia
                # elegir aleatoriamente una de las cajas normales con la menor longitud
                longitudes_normales = [c.count + len(c.queue) for c in self.caja_normal]
                min_norm = min(longitudes_normales)
                idxs = [i for i, l in enumerate(longitudes_normales) if l == min_norm]
                elegido = 'Normal'
                elegido_idx = int(self.rng.choice(idxs)) 

            else: # 3ra preferencia
                elegido = 'Autoservicio'

        #3RO: Solicitud de recurso y modelación de tiempo de servicio/atención
                
        total_items = cliente.total_items_en_carrito
        # Calcular tiempo de servicio delegando al cliente (usa su RNG)
        tiempo_servicio = cliente.tiempo_de_servicio(total_items)
        # Guardar en el cliente para métricas posteriores
        cliente.tiempo_total_en_caja = tiempo_servicio
        #caja elegida 
        if elegido == 'Autoservicio':
            caja_elegida = self.caja_autoservicio
            self.clientes_autoservicio += 1
        elif elegido == 'Preferente':
            caja_elegida = self.caja_preferente
            self.clientes_preferente += 1
        else: #se eligió una de las cajas normales
            caja_elegida = self.caja_normal[elegido_idx]
            self.clientes_normal += 1

        if self.debug:
            self.__log(f"Cliente {cliente.id_cliente} elige caja {elegido}. Atendidos + Cola: {estado_fila[elegido]}. Productos en carrito: {total_items}.")

        tiempo_llegada_caja = self.env.now
        # Solicitar recurso preservando prioridad cuando corresponda
        if isinstance(caja_elegida, simpy.PriorityResource):
            prioridad = 0 if cliente.tipo_cliente == 'preferente' else 1
            with caja_elegida.request(priority=prioridad) as request:
                yield request  # Esperar a que la caja elegida esté disponible
                # Se registra cuánto tiempo esperó por la atención
                self.espera_cajas[elegido] += (self.env.now - tiempo_llegada_caja)
                if self.debug:
                    self.__log(f"Cliente {cliente.id_cliente} empieza a ser atendido en caja {elegido}.")
                yield self.env.timeout(tiempo_servicio)
        else:
            with caja_elegida.request() as request:
                yield request  # Esperar a que la caja elegida esté disponible
                #Se registra cuánto tiempo esperó por la atención
                self.espera_cajas[elegido] += (self.env.now - tiempo_llegada_caja)
                if self.debug:
                    self.__log(f"Cliente {cliente.id_cliente} empieza a ser atendido en caja {elegido}.")
                yield self.env.timeout(tiempo_servicio)
        
        # Estado de fila actualizado al terminar la atención (Afuera del with para reconocer salida en estado final de fila)
        if elegido == 'Autoservicio':
            divisor = 3 if cliente.tipo_cliente == 'normal' else 2
            estado_fila_actual = (((1 if self.caja_autoservicio.count >= 4 else 0) + len(self.caja_autoservicio.queue)) / divisor) if cliente.total_items_en_carrito <= 30 else math.inf
        #si son 4 estan todas ocupadas y puede haber cola
        else:
            # caja_elegida ya contiene el recurso específico (Preferente o Normal[idx]) que usó el cliente
            estado_fila_actual = caja_elegida.count + len(caja_elegida.queue)
            
        if self.debug:
            self.__log(f"Cliente {cliente.id_cliente} termina su atención en caja {elegido}. Cola + Atención actual: {estado_fila_actual}.")
        
        # 4to: Gestion de utilidades generadas por el cliente, OJO que en enunciado se ocupa G_s pero en realidad es U_s
        utilidad_cliente = cliente.calcular_utilidad_generada()
        self.utilidades_generadas += utilidad_cliente
        if self.debug:
            self.__log(f"Cliente {cliente.id_cliente} genera utilidad {utilidad_cliente:.2f}. Utilidad acumulada: {self.utilidades_generadas:.2f}.")
        

        # FINAL: Cliente termina y sale del supermercado
        self.ocupacion_actual -= 1
        self.tiempo_permanencia_clientes[cliente.tipo_cliente] += (self.env.now - cliente.tiempo_llegada)
        self.total_clientes_completados[cliente.tipo_cliente] += 1
        if self.debug:
            self.__log(f"Cliente {cliente.id_cliente} sale del supermercado. Ocupación actual: {self.ocupacion_actual}.")
        
    def __revisar_seccion(self, nombre_seccion):
        # Para revisar periódicamente el estado de una sección específica y gestionar reabastecimiento
        limite_ultima_revision = 11 * 60 + 30  # 20:30, en minutos desde la apertura
        while True:
            tiempo_entre_revisiones = 30  # Se esperan 30 min para revisar nuevamente cada sección.
            yield self.env.timeout(tiempo_entre_revisiones)

            if self.env.now > limite_ultima_revision:# El tiempo actual ha superado al de la última revisión
                break 

            if self.debug:
                self.__log(f"Revisión periódica de sección {nombre_seccion}")

            # Revisar la sección y crear una orden si ya no hay una activa
            for sec_nombre, sec_estanque, sec_capacidad, sec_estacion in (
                ('Almacen', self.estanque_almacen, self.capacidad_items_almacen, self.estacion_almacen),
                ('Verduleria', self.estanque_verduleria, self.capacidad_items_verduleria, self.estacion_verduleria),
                ('Panaderia', self.estanque_panaderia, self.capacidad_items_panaderia, self.estacion_panaderia),
                ('Refrigerados', self.estanque_refrigerados, self.capacidad_items_refrigerados, self.estacion_refrigerados),
            ):
                if sec_nombre == nombre_seccion:
                    if sec_estanque.level <= 0.7 * sec_capacidad and not self.solicitud_reabastecimiento[sec_nombre]:
                        self.solicitud_reabastecimiento[sec_nombre] = True #Se marca que se va a reponer
                        if self.debug:
                            self.__log(f"Se crea orden de reposición para {nombre_seccion}. Nivel actual: {sec_estanque.level}.")
                        self.ordenes_reposicion += 1
                        nro_orden = self.ordenes_reposicion
                        self.env.process(self.__atender_reposicion(sec_nombre, sec_estanque, sec_capacidad, sec_estacion, nro_orden))
                    break # Se agraga para no seguir iterando.

    def __atender_reposicion(self, nombre_seccion, estanque, capacidad, estacion, nro_orden): #Proceso que modela la atención de las ordenes de reposición

            
            with self.reponedor.request() as request: #Solicitar reponedor
                yield request
                #En este punto el reponedor ya fue asignado!

                #Determinación de cantidad a reponer
                var_Q = self.rng.beta(2, 5) * 0.25 # Proporción a reponer  #REVISAR: Variación con avance de solicitudes
                cantidad_reponer = math.ceil(capacidad * var_Q)
                if self.debug:
                    self.__log(f"Orden {nro_orden} con reponedor asignado. Se dirige a bodega. Repondrá {cantidad_reponer} productos.")
                
                # Simulación de viaje a bodega
                yield self.env.timeout(10)

                # Modelación de requerimiento de espacios para reponer
                espacios_necesarios = 4
                reqs = [estacion.request() for _ in range(espacios_necesarios)]  #REVISAR: Afectación en cola de entrada a sección
                 
                yield simpy.events.AllOf(self.env, reqs) # Esperar hasta obtener los 4 espacios
                if self.debug:
                    self.__log(f"Orden {nro_orden}: Reponedor entra a {nombre_seccion} y empieza a reponer.")

                # Tiempo de reposición: variable H: en minutos
                Hs = {
                    'Almacen': self.rng.lognormal(2.9, 0.3),
                    'Verduleria': self.rng.gamma(3, 5),
                    'Refrigerados': self.rng.weibull(1.5) * 13.3,
                    'Panaderia': self.rng.exponential(1/ (1 / 8) ) ,
                }

                yield self.env.timeout(Hs[nombre_seccion]) #Esperamos que reponga

                cantidad_a_colocar = cantidad_reponer
                # # Incorporación de articulos (Relleno de sección)         #REVISAR en test

                # cantidad_a_colocar = min(cantidad_reponer, capacidad - estanque.level) # porsiacaso, para evitar sobrepasar capacidad
                # if cantidad_a_colocar > 0:
                #     yield estanque.put(cantidad_a_colocar)
                self.__actualizar_area_inventario(estanque) # Actualizamos el área antes de modificar el nivel del estanque
                yield estanque.put(cantidad_reponer) # Dado que Q se forma multiplicando 0.25 * beta, la cantidad a reponer siempre es menor a 0.25*capacidad (cota superior)

                if self.debug:
                    self.__log(f"Orden {nro_orden}: reponedor colocó {cantidad_a_colocar} items en {nombre_seccion}.")

                #Liberar espacios
                for r in reqs:
                    estacion.release(r)

                # Desmarcar interruptor
                self.solicitud_reabastecimiento[nombre_seccion] = False
                if self.debug:
                    self.__log(f"Reabastecimiento completado en {nombre_seccion}. Nivel actual: {estanque.level}.")
    
    def primer_set_estadísticas(self): 
        print("\n--- SET I DE ESTADÍSTICAS ---")
        print(f'\nClientes normales por hora : {self.clientes_normales_por_hora} = {sum(self.clientes_normales_por_hora)}')
        print(f'Clientes preferenciales por hora : {self.clientes_preferentes_por_hora} = {sum(self.clientes_preferentes_por_hora)}')
        
        print(f'\nProductos comprados en Verdulería : {self.productos_comprados_verduleria}')
        print(f'Productos comprados en Panadería : {self.productos_comprados_panaderia}')
        print(f'Productos comprados en Almacén : {self.productos_comprados_almacen}')
        print(f'Productos comprados en Refrigerados : {self.productos_comprados_refrigerados}')
        
        print(f'\nClientes que fueron a Verdurería : {self.clientes_verduleria}')
        print(f'Clientes que fueron a Panadería : {self.clientes_panaderia}')
        print(f'Clientes que fueron a Almacén : {self.clientes_almacen}')
        print(f'Clientes que fueron a Refrigerados : {self.clientes_refrigerados}')
        print(f'Clientes que fueron a Cajas Directamente (Almacén express) : {self.clientes_almacen_express}')
        print(f'Clientes que fueron a Almacén (se cuentan los express) : {self.clientes_almacen + self.clientes_almacen_express}')

        print(f'\nClientes que ocuparon caja Autoservicio : {self.clientes_autoservicio}')
        print(f'Clientes que ocuparon caja Normal : {self.clientes_normal}')
        print(f'Clientes que ocuparon caja Preferente : {self.clientes_preferente}')

    def segundo_set_estadísticas(self): 
        print("\n--- SET II DE ESTADÍSTICAS ---")
        print((f'\nUtilidad = Ventas del día - Costos Operativos del día : {self.utilidades_generadas:.2f} - {self.costos_operativos_diarios:.2f} = {self.utilidades_generadas - self.costos_operativos_diarios:.2f}'))
    
        print(f'\nPromedio productos Verdurería : {self.area_productos[self.estanque_verduleria] / 720:.2f}')
        print(f'Promedio productos Panadería : {self.area_productos[self.estanque_panaderia] / 720:.2f}')
        print(f'Promedio productos Almacén : {self.area_productos[self.estanque_almacen] / 720:.2f}')
        print(f'Promedio productos Refrigerados : {self.area_productos[self.estanque_refrigerados] / 720:.2f}')

        def prom(tiempo, clientes):
            return tiempo / clientes if clientes > 0 else 0.0

        print(f'\nTiempo espera promedio (min) en Verdulería : {prom(self.espera_secciones["Verdulería"], self.clientes_verduleria):.2f}')
        print(f'Tiempo espera promedio (min) en Panadería : {prom(self.espera_secciones["Panadería"], self.clientes_panaderia):.2f}')
        print(f'Tiempo espera promedio (min) en Almacén : {prom(self.espera_secciones["Almacén"], self.clientes_almacen):.2f}')
        print(f'Tiempo espera promedio (min) en Refrigerados : {prom(self.espera_secciones["Refrigerados"], self.clientes_refrigerados):.2f}')
        
        print(f'\nTiempo espera promedio (min) en balanza de Verdulería : {prom(self.espera_balanzas["Verdulería"], self.uso_balanzas["Verdulería"]):.2f}')
        print(f'Tiempo espera promedio (min) en balanza de Panadería : {prom(self.espera_balanzas["Panadería"], self.uso_balanzas["Panadería"]):.2f}')
        
        print(f'\nTiempo espera promedio (min) en caja Autoservicio : {prom(self.espera_cajas["Autoservicio"], self.clientes_autoservicio):.2f}')
        print(f'Tiempo espera promedio (min) en caja Normal : {prom(self.espera_cajas["Normal"], self.clientes_normal):.2f}')
        print(f'Tiempo espera promedio (min) en caja Preferencial : {prom(self.espera_cajas["Preferente"], self.clientes_preferente):.2f}')
        
        print(f'Tiempo permanencia (min) clientes Normal : {prom(self.tiempo_permanencia_clientes["normal"], self.total_clientes_completados["normal"]):.2f}')
        print(f'Tiempo permanencia (min) clientes Preferente : {prom(self.tiempo_permanencia_clientes["preferente"], self.total_clientes_completados["preferente"]):.2f}')

    def __formatear_tiempo(self):
        # Mostrar solo HH:MM:SS empezando a las 09:00.
        total_seconds = int(self.env.now * 60)
        hour = 9 + (total_seconds // 3600)
        minute = (total_seconds % 3600) // 60
        second = total_seconds % 60
        return f"[{hour:02d}:{minute:02d}:{second:02d}]"

    def __log(self, mensaje):
        print(f"{self.__formatear_tiempo()}  {mensaje}")

          
class Tee: #Necesario para creación de archivo log
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()
