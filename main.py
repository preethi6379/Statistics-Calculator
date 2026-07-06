import numpy as np
from stats_calculator.core import (
    calculate_mean,
    calculate_variance,
    calculate_std_dev,
    calculate_sem,
    calculate_confidence_interval,
    t_test_1sample,
    t_test_2sample_ind
)

# Sample datasets
control_group = [24, 28, 32, 26, 30, 22, 29, 31]
treatment_group = [28, 34, 38, 32, 36, 30, 35, 37]

print("=========================================")
print("     STATISTICS CALCULATOR (NumPy)      ")
print("=========================================\n")

# 1. Descriptive Statistics
print("--- 1. Descriptive Statistics (Control Group) ---")
print(f"Dataset:            {control_group}")
print(f"Mean (mean):        {calculate_mean(control_group):.4f}")
print(f"Population Var:     {calculate_variance(control_group, ddof=0):.4f}")
print(f"Sample Var:         {calculate_variance(control_group, ddof=1):.4f}")
print(f"Population Std:     {calculate_std_dev(control_group, ddof=0):.4f}")
print(f"Sample Std:         {calculate_std_dev(control_group, ddof=1):.4f}")
print(f"Standard Error:     {calculate_sem(control_group):.4f}\n")

# 2. Confidence Intervals
print("--- 2. Confidence Intervals (Control Group) ---")
for conf in [0.90, 0.95, 0.99]:
    lower, upper = calculate_confidence_interval(control_group, confidence=conf)
    print(f"{int(conf*100)}% Confidence Interval: [{lower:.4f}, {upper:.4f}]")
print()

# 3. 1-Sample t-Test
null_mean = 25.0
print(f"--- 3. One-Sample t-Test (Control vs hypothesized mean = {null_mean}) ---")
t_stat, p_val = t_test_1sample(control_group, pop_mean=null_mean)
print(f"t-statistic:        {t_stat:.4f}")
print(f"p-value (two-tailed):{p_val:.6f}")
print(f"Significant (alpha=0.05)?: {'YES' if p_val < 0.05 else 'NO'}\n")

# 4. 2-Sample Independent t-Test
print("--- 4. Two-Sample Independent t-Test (Control vs Treatment) ---")
print(f"Control Mean:       {calculate_mean(control_group):.4f}")
print(f"Treatment Mean:     {calculate_mean(treatment_group):.4f}")

print("\n[Assuming Equal Variances (Student's t-test)]")
t_eq, p_eq = t_test_2sample_ind(control_group, treatment_group, equal_var=True)
print(f"t-statistic:        {t_eq:.4f}")
print(f"p-value (two-tailed):{p_eq:.6f}")
print(f"Significant (alpha=0.05)?: {'YES' if p_eq < 0.05 else 'NO'}")

print("\n[Assuming Unequal Variances (Welch's t-test)]")
t_welch, p_welch = t_test_2sample_ind(control_group, treatment_group, equal_var=False)
print(f"t-statistic:        {t_welch:.4f}")
print(f"p-value (two-tailed):{p_welch:.6f}")
print(f"Significant (alpha=0.05)?: {'YES' if p_welch < 0.05 else 'NO'}")
print("\n=========================================")