import numpy as np
import optuna
import optunahub


def func_optuna(trial):
    x = trial.suggest_float('x', -2, 10)
    return np.exp(-(x - 2) ** 2) + np.exp(-(x - 6) ** 2 / 10) + 1 / (x ** 2 + 1)


if __name__ == "__main__":

    n_iteraciones = 30

    # Grid Search
    espacio_busqueda = {"x": [-2, 0, 2, 4, 6, 8, 10]}
    problema_grid = optuna.create_study(
        study_name="Busqueda_por_grilla",
        direction="maximize",
        sampler=optuna.samplers.GridSampler(espacio_busqueda)
    )
    problema_grid.optimize(func_optuna)

    # Random Search
    problema_random = optuna.create_study(
        study_name="Busqueda_random",
        direction="maximize",
        sampler=optuna.samplers.RandomSampler(seed = 0)
    )
    problema_random.optimize(func_optuna, n_trials = n_iteraciones)

    # Optimización bayesiana posteriori Regresión Proceso Gausiano
    problema_RPG = optuna.create_study(
        study_name="OB-RGP",
        direction="maximize",
        sampler=optuna.samplers.GPSampler()
    )
    problema_RPG.optimize(func_optuna, n_trials = n_iteraciones)

    # TPE: Optimización bayesiana con Posteriori KDE
    problema_TPE = optuna.create_study(
        study_name="OB-TPE",
        direction = "maximize",
        sampler = optuna.samplers.TPESampler(
            seed = 0,
            n_startup_trials = 3, #número de puntos randoms antes de optimizar
            n_ei_candidates = 10,  # candidatos muestreados de p(x|D^(l)) para maximizar alfa
            gamma = lambda x: min(int(np.ceil(0.25 * np.sqrt(x))), 25),  # cuantil gamma
        )
    )
    problema_TPE.optimize(func_optuna, n_trials = n_iteraciones)

    module = optunahub.load_module("samplers/smac_sampler")
    SMACSampler = module.SMACSampler

    sampler = SMACSampler(
        {
            "x": optuna.distributions.FloatDistribution(-2, 10),
        },
        n_trials=n_iteraciones,
        output_directory="smac3_output",
    )
    problema_SMAC = optuna.create_study(sampler=sampler, direction="maximize")
    problema_SMAC.optimize(func_optuna, n_trials=n_iteraciones)
    print(problema_SMAC.best_trial.params)

    print("== Resultados ==")
    print(f"\t Busqueda Grilla:\t x* = {problema_grid.best_params['x']:.3f}, "
          f"f(x*) = {problema_grid.best_value:.3f}")
    print(f"\t Busqueda Random:\t x* = {problema_random.best_params['x']:.3f}, "
          f"f(x*) = {problema_random.best_value:.3f}")
    print(f"\t Optuna con RPG:\t x* = {problema_RPG.best_params['x']:.3f}, "
          f"f(x*) = {problema_RPG.best_value:.3f}")
    print(f"\t Optuna con TPE:\t x* = {problema_TPE.best_params['x']:.3f}, "
          f"f(x*) = {problema_TPE.best_value:.3f}")
    print(f"\t Optuna con SMAC:\t x* = {problema_SMAC.best_params['x']:.3f}, "
          f"f(x*) = {problema_SMAC.best_value:.3f}")
