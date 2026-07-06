import numpy as np
import math

def calculate_mean(data):
    """
    Calculate the arithmetic mean of a dataset.
    Formula: Mean = sum(x) / N
    """
    arr = np.asarray(data)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot calculate the mean of an empty dataset.")
    return np.sum(arr) / n

def calculate_variance(data, ddof=0):
    """
    Calculate the variance of a dataset.
    ddof=0: Population Variance (divides by N)
    ddof=1: Sample Variance (divides by N - 1)
    """
    arr = np.asarray(data)
    n = arr.size
    if n <= ddof:
        raise ValueError(f"Dataset too small. Must be larger than degrees of freedom (ddof={ddof}).")
    mean = calculate_mean(arr)
    squared_diffs = (arr - mean) ** 2
    sum_squared_diffs = np.sum(squared_diffs)
    return sum_squared_diffs / (n - ddof)

def calculate_std_dev(data, ddof=0):
    """
    Calculate the standard deviation of a dataset (square root of variance).
    """
    variance = calculate_variance(data, ddof=ddof)
    return np.sqrt(variance)

def calculate_sem(data):
    """
    Calculate the Standard Error of the Mean (SEM).
    Formula: SEM = s / sqrt(N)
    """
    arr = np.asarray(data)
    n = arr.size
    if n < 2:
        raise ValueError("SEM requires at least 2 data points.")
    std_dev = calculate_std_dev(arr, ddof=1)
    return std_dev / np.sqrt(n)

# --- Distribution Helper Functions for From-Scratch Stats ---

def normal_cdf(z):
    """
    Standard Normal Cumulative Distribution Function using math.erf.
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def t_pdf(x, df):
    """
    Student's t-distribution Probability Density Function (PDF).
    """
    coef = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    return coef * (1 + (x ** 2) / df) ** (-(df + 1) / 2)

def trapezoidal_integrate(f, a, b, n_steps=1000, **kwargs):
    """
    Performs basic trapezoidal integration of function f from a to b.
    """
    x = np.linspace(a, b, n_steps)
    y = f(x, **kwargs)
    dx = x[1] - x[0]
    return dx * (np.sum(y) - 0.5 * (y[0] + y[-1]))

def t_cdf(t, df):
    """
    Student's t-distribution Cumulative Distribution Function (CDF).
    Uses numerical integration for df <= 300, and falls back to 
    Normal distribution CDF for df > 300 to prevent math.gamma overflow.
    """
    if df > 300:
        return normal_cdf(t)
    if t < -20:
        return 0.0
    if t > 20:
        return 1.0
    # Integrate from -20 to t
    return trapezoidal_integrate(t_pdf, -20.0, t, n_steps=1000, df=df)

def t_ppf(q, df):
    """
    Student's t-distribution Percent Point Function (Inverse CDF) using binary search.
    Used to calculate critical t-values for confidence intervals.
    """
    if q <= 0.0 or q >= 1.0:
        raise ValueError("q must be between 0 and 1 exclusive.")
    
    # Binary search bounds
    low, high = -1000.0, 1000.0
    for _ in range(100):  # 100 iterations achieves sub-machine precision
        mid = (low + high) / 2.0
        val = t_cdf(mid, df)
        if val < q:
            low = mid
        else:
            high = mid
    return mid

# --- Statistical Inference Functions ---

def calculate_confidence_interval(data, confidence=0.95):
    """
    Calculate the confidence interval for the mean.
    Formula: CI = Mean +/- t_critical * SEM
    """
    arr = np.asarray(data)
    n = arr.size
    if n < 2:
        raise ValueError("Confidence interval requires at least 2 data points.")
        
    mean = calculate_mean(arr)
    sem = calculate_sem(arr)
    df = n - 1
    
    # Calculate tail probability for a two-tailed interval
    q = (1.0 + confidence) / 2.0
    t_crit = t_ppf(q, df)
    
    margin_of_error = t_crit * sem
    return mean - margin_of_error, mean + margin_of_error

def t_test_1sample(data, pop_mean):
    """
    Perform a 1-sample Student's t-test.
    Compares the sample mean to a hypothesized population mean.
    """
    arr = np.asarray(data)
    n = arr.size
    if n < 2:
        raise ValueError("t-test requires at least 2 data points.")
        
    mean = calculate_mean(arr)
    sem = calculate_sem(arr)
    if sem == 0:
        raise ValueError("Standard error is zero; cannot compute t-statistic (all values are identical).")
        
    t_stat = (mean - pop_mean) / sem
    df = n - 1
    
    # Two-tailed p-value calculation
    p_value = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
    return t_stat, p_value

def t_test_2sample_ind(data1, data2, equal_var=True):
    """
    Perform a 2-sample independent t-test.
    Compares means of two independent groups.
    equal_var=True: Student's t-test (equal variance assumed)
    equal_var=False: Welch's t-test (unequal variance assumed)
    """
    arr1 = np.asarray(data1)
    arr2 = np.asarray(data2)
    n1 = arr1.size
    n2 = arr2.size
    
    if n1 < 2 or n2 < 2:
        raise ValueError("Both datasets must contain at least 2 data points.")
        
    mean1 = calculate_mean(arr1)
    mean2 = calculate_mean(arr2)
    
    var1 = calculate_variance(arr1, ddof=1)
    var2 = calculate_variance(arr2, ddof=1)
    
    if equal_var:
        # Standard Student's t-test
        df = n1 + n2 - 2
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / df
        if pooled_var == 0:
            raise ValueError("Pooled variance is zero; cannot compute t-statistic.")
        sem = np.sqrt(pooled_var * (1.0 / n1 + 1.0 / n2))
        t_stat = (mean1 - mean2) / sem
    else:
        # Welch's t-test (unequal variances)
        se1_sq = var1 / n1
        se2_sq = var2 / n2
        sum_se_sq = se1_sq + se2_sq
        if sum_se_sq == 0:
            raise ValueError("Variance sum is zero; cannot compute t-statistic.")
        sem = np.sqrt(sum_se_sq)
        t_stat = (mean1 - mean2) / sem
        
        # Welch-Satterthwaite equation for degrees of freedom
        numerator = sum_se_sq ** 2
        denominator = (se1_sq ** 2) / (n1 - 1) + (se2_sq ** 2) / (n2 - 1)
        df = numerator / denominator
        
    # Two-tailed p-value
    p_value = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
    return t_stat, p_value