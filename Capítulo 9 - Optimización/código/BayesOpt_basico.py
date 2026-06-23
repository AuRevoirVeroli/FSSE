import numpy as np
from bayes_opt import BayesianOptimization, acquisition

import matplotlib.pyplot as plt
from matplotlib import gridspec

def f(x):
    return np.exp(-(x - 2)**2) + np.exp(-(x - 6)**2/10) + 1/ (x**2 + 1)

def posterior(optimizer, grid):
    mu, sigma = optimizer._gp.predict(grid, return_std=True)
    return mu, sigma

def plot_gp(optimizer,dominio_variables):
    fig = plt.figure(figsize=(16, 10))
    steps = len(optimizer.space)
    fig.suptitle(
        'Gaussian Process and Utility Function After {} Steps'.format(steps),
        fontsize=30
    )

    x = np.linspace(dominio_variables['x'][0], dominio_variables['x'][1], 10000).reshape(-1, 1)
    y = f(x)

    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])
    axis = plt.subplot(gs[0])
    acq = plt.subplot(gs[1])

    x_obs = np.array([[res["params"]["x"]] for res in optimizer.res])
    y_obs = np.array([res["target"] for res in optimizer.res])

    optimizer.acquisition_function._fit_gp(optimizer._gp, optimizer._space)
    mu, sigma = posterior(optimizer, x)

    axis.plot(x, y, linewidth=3, label='f(x)')
    axis.plot(x_obs.flatten(), y_obs, 'D', markersize=8, label=u'Obs.', color='r')
    axis.plot(x, mu, '--', color='k', label='mu_n(x)')

    axis.fill(np.concatenate([x, x[::-1]]),
              np.concatenate([mu - 1.9600 * sigma, (mu + 1.9600 * sigma)[::-1]]),
        alpha=.6, fc='c', ec='None', label='95% IC')

    axis.set_xlim((dominio_variables['x'][0], dominio_variables['x'][1]))
    axis.set_ylim((None, None))
    axis.set_ylabel('f(x)', fontdict={'size':15})
    axis.set_xlabel('x', fontdict={'size':15})


    utility_function = acquisition.UpperConfidenceBound(kappa=5)
    utility = -1 * utility_function._get_acq(gp=optimizer._gp)(x)
    x = x.flatten()

    acq.plot(x, utility, label='Utility Function', color='purple')
    acq.plot(x[np.argmax(utility)], np.max(utility), '*', markersize=15,
             label=u'Next Best Guess', markerfacecolor='gold', markeredgecolor='k', markeredgewidth=1)
    acq.set_xlim(dominio_variables['x'][0], dominio_variables['x'][1])
    #acq.set_ylim((0, np.max(utility) + 0.5))
    acq.set_ylabel('Utility', fontdict={'size':15})
    acq.set_xlabel('x', fontdict={'size':15})

    axis.legend(loc=2, bbox_to_anchor=(1.01, 1), borderaxespad=0.)
    acq.legend(loc=2, bbox_to_anchor=(1.01, 1), borderaxespad=0.)

    plt.savefig(f'my_plot_{len(y_obs)}.png')  # Saves to current directory
    plt.show()

if __name__ == "__main__":

    dominio_variables = {'x': (-2, 10)}

    # --- Solve your problem
    optimizer = BayesianOptimization(
        f=f,
        pbounds=dominio_variables,
        verbose=2,  #cuanto imprimir (2 = cada iteración, 1 = solo óptimo, 0 = nada)
        random_state=1, # seed del optimizador
        allow_duplicate_points = False,
        acquisition_function=acquisition.ExpectedImprovement(xi= 0.1), # xi >=0 pequeño -> explotación, grande -> exploración
    )

    # Visualización de cada iteración
    optimizer.maximize(init_points=5, n_iter=0)
    plot_gp(optimizer, dominio_variables)

    # Visualización de cada iteración
    for i in range(10):
        optimizer.maximize(init_points=0, n_iter=1)
        plot_gp(optimizer, dominio_variables)

    print(optimizer.max)




