import simpy

def sacar_libros(env, librero):
    while True:
        libro = yield librero.get()
        print('Libro sacado en tiempo', env.now, ":", libro)
        yield env.timeout(1)

env = simpy.Environment()
librero = simpy.Store(env) #capacidad infinita
librero.items = ["PiedraFilosofal", "PrisioneroDeAzkaban", "CalizDeFuego"]
env.process(sacar_libros(env, librero))
env.run()