import numpy as np

# 1, 2, 3 -> 1, 3, 2 permutation matrix
P = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [0, 1, 0]
])

# 1 <-> 2 <-> 3 adjacency matrix
A = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])

# Permuted adjacency matrix
A_perm = P @ A @ P.T
print("Original adjacency matrix:")
print(A)
print("Permuted adjacency matrix:")
print(A_perm)
    
