import simpy
import numpy as np
import math
import os
import sys
import contextlib
from E2_Clientes import *
from E2_Parte1 import *

if __name__ == "__main__":
    # Parámetros de la simulación
    #Duración total de la simulación en horas (5 días) 
    env = simpy.Environment()  
    #Detalle del proceso de simulación
    debug = True   #CAMBIAR A FALSE PARA SIMULAR SIN DETALLES

    supermercado_estocastico = Operacion_Supermercado(env, debug=debug)
    #log de la 1ra simulación 
    log_path = os.path.join(os.path.dirname(__file__), "log_simulacion_propia.txt") 
    
    with open(log_path, "w", encoding="utf-8") as log_file: #para escribir el log de la 1ra simulación en un archivo de texto y seguir imprimiendo en consola 
            with contextlib.redirect_stdout(Tee(sys.stdout, log_file)): 
                #Simulación 
                seed = 7
                supermercado_estocastico.iniciar_simulacion(seed)            #AQUÍ SE PUEDE CAMBIAR EL SEED
                print(f"=== Registro Simulación del Supermercado Estocástico con seed {seed} ===")
                supermercado_estocastico.primer_set_estadísticas()
                supermercado_estocastico.segundo_set_estadísticas()
                

