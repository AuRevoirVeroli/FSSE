import simpy

def llenar_librero(env, librero):
    yield librero.put(simpy.PriorityItem(1, "CalizDeFuego"))
    yield librero.put(simpy.PriorityItem(0, "PiedraFilosofal"))
    yield librero.put(simpy.PriorityItem(0, "PrisioneroDeAzkaban"))

def sacar_libros(env, librero):
    while True:
        yield env.timeout(1)
        libro = yield librero.get()
        print('Libro sacado en tiempo', env.now, ":", libro)

env = simpy.Environment()
librero = simpy.PriorityStore(env)
env.process(llenar_librero(env, librero))
env.process(sacar_libros(env, librero))
env.run()