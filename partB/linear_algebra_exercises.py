import numpy as np

print("=== Task 1: Matrix Operations ===")

A = np.array([[2, 1, 3],
              [1, 4, 1],
              [3, 1, 2]])
print(f"Matrix A:\n{A}")

det_A = np.linalg.det(A)
print(f"Determinant of A: {det_A:.4f}")

A_inv = np.linalg.inv(A)
print(f"Inverse of A:\n{A_inv}")

eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

identity_check = np.allclose(A @ A_inv, np.eye(3))
print(f"A @ A_inv equals identity matrix: {identity_check}")

print("\n" + "="*50 + "\n")

print("=== Task 2: Linear System Solution ===")

A_sys = np.array([[2, 3],
                  [4, 1]])
b = np.array([8, 10])

print(f"System matrix A:\n{A_sys}")
print(f"Right-hand side vector b: {b}")

solution = np.linalg.solve(A_sys, b)
print(f"Solution (x, y): {solution}")

verification = A_sys @ solution
print(f"Verification A @ x: {verification}")
print(f"Matches b: {np.allclose(verification, b)}")

print("\n" + "="*50 + "\n")

print("=== Task 3: SVD Research ===")

print("np.linalg.svd() is Singular Value Decomposition, a fundamental matrix factorization technique.")
print("In machine learning, SVD is widely used for dimensionality reduction by capturing the most important")
print("patterns in data through singular values. It's essential in recommendation systems for collaborative")
print("filtering, where it helps identify latent features between users and items, and in PCA for feature extraction.")
