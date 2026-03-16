# **Evaluation:**

- **IQR per column**: Correctly computes using `np.nanpercentile(arr, 25, axis=0)` and `axis=0` for column-wise operations
- **Replacement handling**: Properly uses copy (`result = arr.copy()`) to avoid in-place modification, preserving original data
- **Vectorization**: Fully vectorized - uses NumPy broadcasting and boolean masking, no explicit Python loops over columns
- **Testing effectiveness**: Works correctly - output shows outliers 100 and -50 properly replaced with column medians (6.5 and 4.5 respectively), NaN values preserved

The implementation is robust, handling edge cases like NaN values and maintaining performance through vectorized operations. The median imputation strategy is appropriate for outlier replacement.
