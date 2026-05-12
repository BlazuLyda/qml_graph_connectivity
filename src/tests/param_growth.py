import numpy as np
import matplotlib.pyplot as plt
import math

plot_file = "eqs_vs_params.png"

q = 5
n = 2**(2 * q)

ks = list(range(1, 11))

params = []
eqs = []

for k in ks:
    params.append(k * n)
    eqs.append(math.comb(n + k - 1, k))


plt.semilogy(ks, params, label="free params")
plt.semilogy(ks, eqs, label="equations")
plt.legend()
plt.savefig(plot_file)
