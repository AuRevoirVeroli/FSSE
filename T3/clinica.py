import simpy
import numpy as np
from scipy import stats

# Duración de la jornada (horas)
DURACION = 10

# Tasa promedio de llegada de pacientes por hora
TASA_LLEGADA = 18  

# Máxima cantidad de pacientes permitidos en la clínica
CAPACIDAD_CLINICA = 10

# Cantidad de servidores en cada módulo
NUMERO_MEDICOS_Q = 4
NUMERO_TECNICOS_E = 3

# Probabilidades de tipo de paciente
PROBABILIDAD_Q = 0.40
PROBABILIDAD_E = 0.25   
PROBABILIDAD_QE = 0.35  

# Costos diarios
COSTO_PROFESIONAL = 55000
COSTO_PACIENTE_RECHAZADO = 5000

# Hora de inicio de la clínica
HORA_APERTURA = 8


class MediRapido:

    def __init__(self):

        # Variables de estado de la réplica
        self.pacientes_llegan = 0
        self.pacientes_rechazados = 0
        self.pacientes_atendidos = 0

        self.atenciones_q = 0
        self.atenciones_e = 0

        self.suma_tiempos_permanencia = 0

        self.ingresos_q = 0
        self.ingresos_e = 0

        # Variables para guardar métricas finales
        self.tiempos_permanencia_medio = []
        self.utilidad = []

   
    def simular(self, num_replicas, seed=0, activar_log=True):

        # Permite activar o desactivar logs
        self.activar_log = activar_log

        # Arreglos para guardar resultados de cada réplica
        self.tiempos_permanencia_medio = np.zeros(num_replicas)
        self.utilidad = np.zeros(num_replicas)

        # Ejecutar múltiples réplicas
        for id_replica in range(num_replicas):
            self.simular_replica_adicional(id_replica, seed_inicial=seed)

    def simular_replica_adicional(self, id_replica, seed_inicial=0):

        # Generador aleatorio
        self.rng = np.random.default_rng(seed=seed_inicial + id_replica)

        # Crear entorno de simulación
        self.env = simpy.Environment()

        # Definir recursos
        self.__definir_recursos()

        # Reiniciar variables de estado
        self.__resetear_variables_estados_replica()

        # Iniciar proceso de llegadas
        self.env.process(self.__llegada_pacientes())

        # Ejecutar simulación
        self.env.run()

        # Guardar métricas finales
        self.__guardar_metricas_finales(id_replica)

        # Mostrar resultados si el log está activo
        if self.activar_log:
            self.imprimir_resultados(id_replica)

    def __definir_recursos(self):

        # Recurso para médicos
        self.medicos_q = simpy.Resource(
            self.env,
            capacity=NUMERO_MEDICOS_Q
        )

        # Recurso para técnicos
        self.tecnicos_e = simpy.Resource(
            self.env,
            capacity=NUMERO_TECNICOS_E
        )

    def __resetear_variables_estados_replica(self):

        self.pacientes_llegan = 0
        self.pacientes_rechazados = 0
        self.pacientes_atendidos = 0

        self.atenciones_q = 0
        self.atenciones_e = 0

        self.suma_tiempos_permanencia = 0

        self.ingresos_q = 0
        self.ingresos_e = 0

    def __llegada_pacientes(self):

        while True:

            # Tiempo entre llegadas ~ Exponencial
            tiempo_proxima_llegada = self.rng.exponential(
                1 / TASA_LLEGADA
            )

            # Si la próxima llegada ocurre después del cierre
            if self.env.now + tiempo_proxima_llegada > DURACION:

                # Avanzar hasta las 18:00
                yield self.env.timeout(DURACION - self.env.now)

                break

            # Avanzar el reloj
            yield self.env.timeout(tiempo_proxima_llegada)

            # Crear identificador del paciente
            paciente_id = self.pacientes_llegan
            self.pacientes_llegan += 1

            # Pacientes actualmente dentro del sistema
            pacientes_actuales = (
                self.medicos_q.count
                + len(self.medicos_q.queue)
                + self.tecnicos_e.count
                + len(self.tecnicos_e.queue)
            )

            # Log de llegada
            if self.activar_log:
                print(
                    self.__print_tiempo_actual(),
                    "Paciente",
                    paciente_id,
                    ": Llega a la clínica. Pacientes actuales =",
                    pacientes_actuales
                )

            # Verificar capacidad máxima
            if pacientes_actuales >= CAPACIDAD_CLINICA:

                self.pacientes_rechazados += 1

                # Log de rechazo
                if self.activar_log:
                    print(
                        self.__print_tiempo_actual(),
                        "Paciente",
                        paciente_id,
                        ": Clínica llena, se rechaza el paciente."
                    )

            else:
                # Crear proceso de atención del paciente
                self.env.process(
                    self.__atender_paciente(paciente_id)
                )

        # Mensaje de cierre de llegadas
        if self.activar_log:
            print(
                self.__print_tiempo_actual(),
                "No llegarán más pacientes hoy."
            )

    def __atender_paciente(self, paciente_id):

        # Guardar hora de llegada
        llegada = self.env.now

        # Definir tipo de paciente
        tipo_paciente = self.__tipo_paciente()

        # Log de ingreso
        if self.activar_log:
            print(
                self.__print_tiempo_actual(),
                "Paciente",
                paciente_id,
                ": Entra a la clínica. Tipo =",
                tipo_paciente
            )

        # Paciente solo consulta
        if tipo_paciente == "Q":
            yield self.env.process(
                self.__atender_en_q(paciente_id)
            )

        # Paciente solo exámenes
        elif tipo_paciente == "E":
            yield self.env.process(
                self.__atender_en_e(paciente_id)
            )

        # Paciente pasa por ambos módulos
        elif tipo_paciente == "QE":
            yield self.env.process(
                self.__atender_en_q(paciente_id)
            )

            yield self.env.process(
                self.__atender_en_e(paciente_id)
            )

        # Calcular tiempo total dentro del sistema
        tiempo_permanencia = (
            self.env.now - llegada
        ) * 60

        self.suma_tiempos_permanencia += tiempo_permanencia
        self.pacientes_atendidos += 1

        # Log de salida
        if self.activar_log:
            print(
                self.__print_tiempo_actual(),
                "Paciente",
                paciente_id,
                ": Sale de la clínica. Tiempo permanencia =",
                round(tiempo_permanencia, 2),
                "min"
            )

    def __atender_en_q(self, paciente_id):

        # Log cola Q
        if self.activar_log:
            print(
                self.__print_tiempo_actual(),
                "Paciente",
                paciente_id,
                ": Entra a la cola del Módulo Q."
            )

        # Solicitar médico
        with self.medicos_q.request() as medico_req:

            yield medico_req

            # Log asignación
            if self.activar_log:
                print(
                    self.__print_tiempo_actual(),
                    "Paciente",
                    paciente_id,
                    ": Se le asignó médico en Q."
                )

            # Tiempo de consulta
            tiempo_atencion = self.__tiempo_atencion_q()

            # Esperar atención
            yield self.env.timeout(tiempo_atencion)

            # Actualizar métricas
            self.atenciones_q += 1
            self.ingresos_q += self.__copago_q()

            # Log fin atención
            if self.activar_log:
                print(
                    self.__print_tiempo_actual(),
                    "Paciente",
                    paciente_id,
                    ": Termina consulta médica Q."
                )

    def __atender_en_e(self, paciente_id):

        # Log cola E
        if self.activar_log:
            print(
                self.__print_tiempo_actual(),
                "Paciente",
                paciente_id,
                ": Entra a la cola del Módulo E."
            )

        # Solicitar técnico
        with self.tecnicos_e.request() as tecnico_req:

            yield tecnico_req

            # Log asignación
            if self.activar_log:
                print(
                    self.__print_tiempo_actual(),
                    "Paciente",
                    paciente_id,
                    ": Se le asignó técnico en E."
                )

            # Tiempo de examen
            tiempo_atencion = self.__tiempo_atencion_e()

            # Esperar atención
            yield self.env.timeout(tiempo_atencion)

            # Actualizar métricas
            self.atenciones_e += 1
            self.ingresos_e += self.__copago_e()

            # Log fin atención
            if self.activar_log:
                print(
                    self.__print_tiempo_actual(),
                    "Paciente",
                    paciente_id,
                    ": Termina examen/procedimiento E."
                )

    def __tipo_paciente(self):

        # Elegir tipo aleatoriamente
        return self.rng.choice(
            ["Q", "E", "QE"],
            p=[
                PROBABILIDAD_Q,
                PROBABILIDAD_E,
                PROBABILIDAD_QE
            ]
        )

    def __copago_q(self):
        return self.rng.uniform(4000, 7000)

    def __copago_e(self):
        return self.rng.uniform(5000, 9000)

    def __tiempo_atencion_q(self):

        # Distribución LogNormal
        tiempo_min = self.rng.lognormal(mean=2.8, sigma=0.4)

        # Convertir minutos -> horas
        return tiempo_min / 60
    
    def __tiempo_atencion_e(self):

        # Distribución triangular (left=mín, mode=más probable, right=máx)
        tiempo_min = self.rng.triangular(left=15, mode=25, right=45)

        # Convertir minutos -> horas
        return tiempo_min / 60

    def __guardar_metricas_finales(self, id_replica):

        # Tiempo promedio de permanencia
        if self.pacientes_atendidos > 0:

            self.tiempos_permanencia_medio[id_replica] = (
                self.suma_tiempos_permanencia
                / self.pacientes_atendidos
            )

        else:
            self.tiempos_permanencia_medio[id_replica] = 0

        # Costos de personal
        costo_personal = (
            NUMERO_MEDICOS_Q
            + NUMERO_TECNICOS_E
        ) * COSTO_PROFESIONAL

        # Costos por rechazo
        costo_rechazos = (
            self.pacientes_rechazados
            * COSTO_PACIENTE_RECHAZADO
        )

        # Utilidad final
        self.utilidad[id_replica] = (
            self.ingresos_q
            + self.ingresos_e
            - costo_personal
            - costo_rechazos
        )

    def imprimir_resultados(self, id_replica):

        print(
            "\n === Resultados de la simulación de la clínica réplica",
            id_replica,
            "===\n"
        )

        print(f"Pacientes llegaron: {self.pacientes_llegan}")
        print(f"Pacientes atendidos: {self.pacientes_atendidos}")
        print(f"Pacientes rechazados: {self.pacientes_rechazados}")

        print()

        print(f"Atenciones en Q: {self.atenciones_q}")
        print(f"Atenciones en E: {self.atenciones_e}")

        print()

        print(f"Ingresos Q: ${self.ingresos_q:.2f}")   
        print(f"Ingresos E: ${self.ingresos_e:.2f}")   

        print()

        print(
            f"Tiempo promedio de permanencia (minutos): "
            f"{self.tiempos_permanencia_medio[id_replica]:.2f}"
        )

        print(
            f"Utilidad diaria: "
            f"${self.utilidad[id_replica]:.2f}"
        )

        print()

    def __print_tiempo_actual(self):

        # Convertir tiempo de simulación a reloj real
        minutos_totales = int(
            round(
                (HORA_APERTURA + self.env.now) * 60
            )
        )

        hora = minutos_totales // 60
        minuto = minutos_totales % 60

        return f"[{hora:02d}:{minuto:02d}]"


if __name__ == "__main__":

    # Crear simulador
    clinica = MediRapido()

    # Ejecutar una réplica con logs
    clinica.simular(
        num_replicas=1,
        seed=0,
        activar_log=True
    )

    # Número de réplicas independientes
    n = 100

    print(
        f"\n === Resultados con {n} réplicas independientes ===\n"
    )

    # Ejecutar múltiples réplicas sin logs
    clinica.simular(
        num_replicas=n,
        seed=0,
        activar_log=False
    )

    # Mostrar promedios finales
    print(
        f"Tiempo medio permanencia: "
        f"{np.mean(clinica.tiempos_permanencia_medio):.4f}"
    )

    print(
        f"Utilidad media: "
        f"{np.mean(clinica.utilidad):.4f}"
    )