import simpy

def sacar_libros(env, librero):
    yield env.timeout(1)
    libro = yield librero.get(lambda libro: libro == "PrisioneroDeAzkaban")
    print('Libro sacado en tiempo', env.now, ":", libro)

env = simpy.Environment()
librero = simpy.FilterStore(env)
librero.items = ["PiedraFilosofal", "PrisioneroDeAzkaban", "CalizDeFuego"]
env.process(sacar_libros(env, librero))
env.run()