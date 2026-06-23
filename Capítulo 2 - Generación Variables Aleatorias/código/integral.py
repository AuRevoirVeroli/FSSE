import numpy as np

def estimar_theta(n):
    rng = np.random.default_rng(seed=0)
    u_n = rng.random(size=n)

    h_n = 16*np.power(u_n,2) -12*u_n + 2
    g_n = np.exp(h_n)
    theta = 4*np.mean(g_n)
    return theta


if __name__ == "__main__":

    for k in range(1,9):
        n = pow(10,k)
        theta = estimar_theta(n)
        theta = float("{:.3f}".format(theta))
        print("Con n = ", n, " theta = ",theta)
