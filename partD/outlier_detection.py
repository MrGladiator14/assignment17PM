import numpy as np

def detect_and_impute_outliers_iqr(arr):
    """
    Detect and impute outliers using the Interquartile Range (IQR) method.
    
    Parameters:
    arr (np.ndarray): 2D NumPy array
    
    Returns:
    np.ndarray: Array with outliers imputed with column medians
    """
    # Make a copy to avoid modifying the original array
    result = arr.copy()
    
    # Calculate Q1 (25th percentile) and Q3 (75th percentile) for each column
    # Use nanpercentile to handle NaN values gracefully
    Q1 = np.nanpercentile(arr, 25, axis=0)
    Q3 = np.nanpercentile(arr, 75, axis=0)
    
    # Compute IQR
    IQR = Q3 - Q1
    
    # Define outlier bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Calculate column medians for imputation
    column_medians = np.nanmedian(arr, axis=0)
    
    # Create boolean mask for outliers (values outside bounds)
    outlier_mask = (arr < lower_bound) | (arr > upper_bound)
    
    # Handle NaN values in the mask (don't consider NaN as outliers)
    outlier_mask = outlier_mask & ~np.isnan(arr)
    
    # Impute outliers with column medians
    result[outlier_mask] = np.take(column_medians, np.where(outlier_mask)[1])
    
    return result

if __name__ == "__main__":
    print("=== High-Performance Outlier Detection and Imputation ===")
    
    # Usage example with sample 2D array
    print("Creating sample 2D array with outliers...")
    sample_data = np.array([
        [1, 2, 3, 4],
        [2, 3, 100, 5],  # 100 is an outlier in column 3
        [3, 4, 5, 6],
        [4, 5, 6, 7],
        [5, -50, 7, 8],  # -50 is an outlier in column 2
        [6, 7, 8, 9]
    ], dtype=float)
    
    print(f"Original array:\n{sample_data}")
    print(f"Array shape: {sample_data.shape}")
    
    # Detect and impute outliers
    imputed_data = detect_and_impute_outliers_iqr(sample_data)
    
    print(f"\nArray after outlier imputation:\n{imputed_data}")
    
    # Verify the function handles NaN values
    print("\nTesting with NaN values...")
    data_with_nan = sample_data.copy()
    data_with_nan[2, 1] = np.nan  # Add NaN value
    print(f"Array with NaN:\n{data_with_nan}")
    
    imputed_with_nan = detect_and_impute_outliers_iqr(data_with_nan)
    print(f"Imputed array (NaN preserved):\n{imputed_with_nan}")
    
    print("\nFunction successfully handles:")
    print("- Vectorized operations (no explicit Python loops)")
    print("- NaN values gracefully")
    print("- Column-wise outlier detection and imputation")
    print("- High performance using NumPy operations")
