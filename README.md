# Statistics Calculator from Scratch (NumPy)

A comprehensive Python package for calculating descriptive statistics and performing hypothesis testing (confidence intervals, 1-sample, and 2-sample independent t-tests) from scratch using **NumPy**. 

No high-level stats library (like SciPy) is used; all mathematical formulas and probability distributions are implemented from first principles.

---

## 📋 Features

- **Descriptive Statistics**: Mean, population/sample variance, population/sample standard deviation, and Standard Error of the Mean (SEM).
- **Inference Distributions from Scratch**:
  - Standard Normal CDF (using the error function `erf`).
  - Student's t-distribution PDF and CDF (computed via custom trapezoidal numerical integration).
  - Student's t-distribution Percent Point Function (PPF / Inverse CDF) via binary search to find critical values.
- **Hypothesis Testing**:
  - Confidence Intervals for the mean at arbitrary confidence levels (e.g., 90%, 95%, 99%).
  - One-sample t-test (comparing sample mean to a hypothesized value).
  - Two-sample independent t-test (equal variance assumed - Student's t-test).
  - Two-sample independent t-test (unequal variance assumed - Welch's t-test with Welch-Satterthwaite degrees of freedom).

---

## 🧮 Mathematical Formulas Implemented

### 1. Descriptive Statistics

* **Arithmetic Mean (\(\mu\))**:
  $$\mu = \frac{\sum_{i=1}^N x_i}{N}$$

* **Variance (\(\sigma^2\) or \(s^2\))**:
  - **Population Variance (\(\text{ddof}=0\))**:
    $$\sigma^2 = \frac{\sum_{i=1}^N (x_i - \mu)^2}{N}$$
  - **Sample Variance (\(\text{ddof}=1\))**:
    $$s^2 = \frac{\sum_{i=1}^N (x_i - \mu)^2}{N - 1}$$

* **Standard Deviation (\(\sigma\) or \(s\))**:
  $$s = \sqrt{\text{Variance}}$$

* **Standard Error of the Mean (SEM)**:
  $$\text{SEM} = \frac{s}{\sqrt{N}}$$

---

### 2. Distributions & Critical Values

* **Standard Normal CDF (\(\Phi(z)\))**:
  Implemented using Python's standard error function `math.erf`:
  $$\Phi(z) = \frac{1}{2} \left[1 + \text{erf}\left(\frac{z}{\sqrt{2}}\right)\right]$$

* **Student's t-Distribution PDF (\(f(t; \nu)\))**:
  $$f(t; \nu) = \frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,\Gamma\left(\frac{\nu}{2}\right)} \left(1 + \frac{t^2}{\nu}\right)^{-\frac{\nu+1}{2}}$$
  Where \(\nu\) is the degrees of freedom and \(\Gamma\) is the Gamma function.

* **Student's t-Distribution CDF (\(F(t; \nu)\))**:
  Calculated using trapezoidal numerical integration from a lower bound of \(-20\) (effectively \(-\infty\) for practical bounds) to the target \(t\)-statistic:
  $$F(t; \nu) = \int_{-20}^{t} f(x; \nu) \, dx$$
  *Note: For \(\nu > 300\), the distribution converges to normal, so the calculator automatically falls back to \(\Phi(t)\) to avoid Gamma function overflow.*

* **Critical t-values via Quantile Function / PPF**:
  Finds \(t_{\text{crit}}\) such that \(F(t_{\text{crit}}; \nu) = q\) using binary search in the interval \([-1000, 1000]\).

---

### 3. Inferential Tests

* **Confidence Interval (CI)**:
  $$\text{CI} = \mu \pm t_{\text{crit}} \times \text{SEM}$$
  Where \(t_{\text{crit}}\) is calculated using the custom inverse CDF for the tail probability \(q = \frac{1 + \text{confidence}}{2}\).

* **One-Sample t-Test**:
  - **t-statistic**:
    $$t = \frac{\mu - \mu_0}{\text{SEM}}$$
  - **Degrees of freedom**: \(\nu = N - 1\)
  - **Two-tailed p-value**: \(p = 2 \times (1 - F(|t|; \nu))\)

* **Two-Sample Independent t-Test (Equal Variance)**:
  - **t-statistic**:
    $$t = \frac{\mu_1 - \mu_2}{s_p \sqrt{\frac{1}{N_1} + \frac{1}{N_2}}}$$
    Where \(s_p^2\) is the pooled sample variance:
    $$s_p^2 = \frac{(N_1 - 1)s_1^2 + (N_2 - 1)s_2^2}{N_1 + N_2 - 2}$$
  - **Degrees of freedom**: \(\nu = N_1 + N_2 - 2\)
  - **Two-tailed p-value**: \(p = 2 \times (1 - F(|t|; \nu))\)

* **Two-Sample Independent t-Test (Welch's - Unequal Variance)**:
  - **t-statistic**:
    $$t = \frac{\mu_1 - \mu_2}{\sqrt{\frac{s_1^2}{N_1} + \frac{s_2^2}{N_2}}}$$
  - **Degrees of freedom (Welch-Satterthwaite equation)**:
    $$\nu = \frac{\left(\frac{s_1^2}{N_1} + \frac{s_2^2}{N_2}\right)^2}{\frac{(s_1^2 / N_1)^2}{N_1 - 1} + \frac{(s_2^2 / N_2)^2}{N_2 - 1}}$$
  - **Two-tailed p-value**: \(p = 2 \times (1 - F(|t|; \nu))\)

---

## 🚀 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/preethi6379/Statistics-Calculator.git
   cd Statistics-Calculator
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the demo**:
   ```bash
   python main.py
   ```

4. **Run tests**:
   ```bash
   python -m unittest discover -s tests
   ```

---

## 🛠️ Usage Example

```python
from stats_calculator.core import calculate_confidence_interval, t_test_2sample_ind

# Group datasets
group_a = [10, 12, 23, 23, 16, 23, 21, 16]
group_b = [14, 15, 20, 25, 18, 22, 24, 19]

# Calculate 95% Confidence Interval for Group A
lower, upper = calculate_confidence_interval(group_a, confidence=0.95)
print(f"Group A Mean 95% CI: [{lower:.4f}, {upper:.4f}]")

# Run Welch's t-test (unequal variances)
t_stat, p_val = t_test_2sample_ind(group_a, group_b, equal_var=False)
print(f"Welch's t-statistic: {t_stat:.4f}, p-value: {p_val:.4f}")
```
