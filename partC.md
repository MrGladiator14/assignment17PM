# Q1 (Conceptual): Performance Problem and Vectorization

**Performance Problem:**
The code uses nested Python loops to iterate through each element, which is extremely slow for large arrays. The append() operation in Python lists also has overhead, and the final reshape operation creates another copy.

**Vectorized Solution:**

```python
result = (data ** 2 + 2 * data + 1)
```

or more simply:

```python
result = (data + 1) ** 2
```

**Speedup Estimate:**
For a 1000x1000 matrix (1M elements):

- Original code: ~1M Python loop iterations + append operations
- Vectorized: Single NumPy operation using optimized C code

Expected speedup: **100-1000x** faster. NumPy operations are implemented in C and use SIMD instructions, while Python loops have interpreter overhead for each iteration.

---

## Q2 (Coding): K Nearest Neighbors Function

```python
def k_nearest(data: np.ndarray, point: np.ndarray, k: int) -> np.ndarray:
    """Return indices of k closest points to 'point' in 'data'.
    data: (n, 2) array, point: (2,) array, k: int
    Must use vectorized distance calculation + argsort."""
    distances = np.sum((data - point) ** 2, axis=1)
    return np.argsort(distances)[:k]
```

**Explanation:**

1. `data - point`: Broadcast subtraction to get differences for all points
2. `** 2`: Square the differences
3. `np.sum(..., axis=1)`: Sum along axis 1 to get squared Euclidean distances
4. `np.argsort(distances)[:k]`: Get indices of k smallest distances

---

## Q3 (Debug): Column Normalization Bugs

**Bugs Identified:**

1. **Bug 1 (Line A):** `data.mean(axis=1)` - Wrong axis. `axis=1` computes row means, but we need column means.

   - **Fix:** `data.mean(axis=0)`
2. **Bug 2 (Line B):** `data.std(axis=1)` - Wrong axis. Same issue as means, computing row std instead of column std.

   - **Fix:** `data.std(axis=0)`
3. **Bug 3 (Line C):** Broadcasting issue. `data - means` fails because `means` has shape `(5,)` and `data` has shape `(100, 5)`. NumPy broadcasts correctly, but the intent is unclear and could cause confusion.

   - **Fix:** Ensure proper broadcasting or reshape means/stds explicitly.

**Corrected Version:**

```python
data = np.random.randn(100, 5)
means = data.mean(axis=0)     # Column means: shape (5,)
stds = data.std(axis=0)       # Column stds: shape (5,)
normalized = (data - means) / stds  # Proper broadcasting
```

**Alternative Explicit Version:**

```python
data = np.random.randn(100, 5)
means = data.mean(axis=0, keepdims=True)     # Shape (1, 5)
stds = data.std(axis=0, keepdims=True)       # Shape (1, 5)
normalized = (data - means) / stds           # Clear broadcasting
```

The `keepdims=True` makes the broadcasting intention explicit and avoids potential confusion.
