import numpy as np
import matplotlib.pyplot as plt

# 1. Definimos los parámetros
mu = 2
sigma = 0.3
beta = 1

# 2. Creamos la función matemática
def f(x, mu, sigma, beta):
    # Parte Lognormal (pesada con 0.3)
    termino_lognormal = 0.3 * (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu)**2) / (2 * sigma**2))
    
    # Parte Gamma / Erlang con k=2 (pesada con 0.7)
    termino_gamma = 0.7 * (beta**2) * x * np.exp(-beta * x)
    
    # La densidad de mezcla es la suma
    return termino_lognormal + termino_gamma

# 3. Generamos los valores del eje x
# Usamos linspace para crear 1000 puntos desde 0.01 hasta 15
# (Empezamos desde 0.01 y no desde 0 para evitar errores con log(0) o divisiones por 0)
x = np.linspace(0.01, 15, 1000)

# 4. Evaluamos la función f(x)
y = f(x, mu, sigma, beta)

# 5. Graficamos
plt.figure(figsize=(8, 5))
plt.plot(x, y, label='Densidad f(x)', color='purple', linewidth=2)

# Añadimos detalles estéticos
plt.title('Función de Densidad Mezcla (Lognormal + Gamma)')
plt.xlabel('x')
plt.ylabel('Densidad f(x)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

# Mostrar la gráfica (Si lo ejecutas en tu computadora usa .show() en vez de .savefig())
plt.show()