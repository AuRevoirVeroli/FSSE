def tiempo_llegada_cliente(tipo_cliente, tiempo, rng):
    # Tasas por bloque [t, t+1): (preferente, normal)
    tasas_por_hora = {
        9: (12, 28),
        10: (18, 42),
        11: (17, 58),
        12: (12, 78),
        13: (12, 98),
        14: (8, 82),
        15: (9, 56),
        16: (12, 68),
        17: (13, 92),
        18: (11, 134),
        19: (10, 145),
        20: (4, 96),
    }

    # La simulación parte en 09:00, 
    # (minutos desde el inicio) a hora .
    hora = 9 + float(tiempo) / 60.0

    bloque = int(hora)
    if bloque < 9 or bloque > 20:
        return 0

    if tipo_cliente in ("preferente", "p", "preferencial"):
        return rng.exponential(60 / tasas_por_hora[bloque][0])
    if tipo_cliente in ("normal", "n"):
        return rng.exponential(60 / tasas_por_hora[bloque][1])


class Clientes():
    def __init__(self, id_cliente, tiempo_llegada, tipo_cliente, rng):
        self.id_cliente = id_cliente
        self.tiempo_llegada = tiempo_llegada
        self.tipo_cliente = tipo_cliente
        self.rng = rng
        # ¿A qué sección se dirigirá el cliente?
        self.bool_almacen = rng.random() <= 0.95
        self.bool_verduleria = rng.random() <= 0.75
        self.bool_panaderia = rng.random() <= 0.60
        self.bool_refrigerados = rng.random() <= 0.70

        self.bool_express = False  # Se determinará luego según las secciones a visitar
        self.secciones_a_visitar = self.determinar_secciones()
        #¿Cuántos items comprará el cliente en cada sección?
        self.items_por_sector = self.determinar_items_por_sector()
        #¿Cuántos items se llevaron efectivamente?
        self.items_en_carrito = {sector: 0 for sector in self.items_por_sector}
        # Utilidad unitaria generada por sección (U_s)
        self.u_s = self.determinar_u_s()
        # Tiempo del cliente por sección:
        self.tiempo_por_seccion = self.determinar_tiempo_por_seccion()
        #Tiempo total en caja (inicializado a 0, se actualizará al calcular el tiempo de servicio)
        self.tiempo_total_en_caja = 0.0
        # Utilidad total generada por el cliente
        self.utilidad_generada = 0.0

    def contar_total_items_en_carrito(self):
        return sum(self.items_en_carrito.values())

    @property
    def total_items_en_carrito(self):
        return self.contar_total_items_en_carrito()


    def determinar_secciones(self):
        if not any([
            self.bool_verduleria,
            self.bool_panaderia,
            self.bool_almacen,
            self.bool_refrigerados,
        ]):
            self.bool_express = True
            return ("", "", "Almacén (Express)", "")

        return (
            "Verdulería" if self.bool_verduleria else "",
            "Panadería" if self.bool_panaderia else "",
            "Almacén" if self.bool_almacen else "",
            "Refrigerados" if self.bool_refrigerados else ""
        )

    def determinar_items_por_sector(self):
        items = {}
        if self.bool_verduleria:
            items["Verdulería"] = self.rng.binomial(10, 0.4)
        if self.bool_panaderia:
            items["Panadería"] = self.rng.poisson(2) + 1
        if self.bool_almacen or self.bool_express:
            if not self.bool_express:
                items["Almacén"] = self.rng.negative_binomial(4, 0.25)
            else:
                items["Almacén"] = 1
        if self.bool_refrigerados:
            items["Refrigerados"] = self.rng.poisson(5) + 1
        return items

    def determinar_tiempo_por_seccion(self):
        tiempo = {}
        if self.bool_verduleria:
            tiempo["Verdulería"] = self.rng.gamma(4,3)  
        if self.bool_panaderia:
            tiempo["Panadería"] = self.rng.triangular(3, 5, 10)
        if self.bool_almacen:
            tiempo["Almacén"] = self.rng.lognormal(mean=2.6, sigma=0.5)  
        if self.bool_refrigerados:
            tiempo["Refrigerados"] = self.rng.weibull(2) * 10
        return tiempo

    def determinar_u_s(self):
        u_s = {}
        if self.bool_verduleria:
            u_s["Verdulería"] = self.rng.triangular(50, 350, 1800)
        if self.bool_panaderia:
            u_s["Panadería"] = self.rng.lognormal(mean=6.0191, sigma=0.4245)
        if self.bool_almacen:
            u_s["Almacén"] = self.rng.uniform(150, 650)
        if self.bool_refrigerados:
            u_s["Refrigerados"] = self.rng.gamma(5, 180)
        return u_s

    def calcular_utilidad_generada(self):
        utilidad = 0.0
        for seccion, cantidad in self.items_en_carrito.items():
            utilidad += cantidad * self.u_s.get(seccion, 0)
        self.utilidad_generada = utilidad
        return utilidad

    def tiempo_de_servicio(self, total_items): # en minutos
        if self.tipo_cliente == 'normal':
            var_y = self.rng.exponential(1/ (1/60)) / 60
            var_w = self.rng.gamma(4, 2) / 60
        else:  # preferente
            var_y = self.rng.weibull(1.2) * 190 / 60
            var_w = self.rng.lognormal(2.2, 0.5) / 60
        return var_y + var_w * total_items



