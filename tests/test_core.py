import unittest
import numpy as np
from stats_calculator.core import (
    calculate_mean,
    calculate_variance,
    calculate_std_dev,
    calculate_sem,
    calculate_confidence_interval,
    t_test_1sample,
    t_test_2sample_ind,
    t_cdf,
    t_ppf
)

class TestStatsCalculator(unittest.TestCase):
    
    def setUp(self):
        self.data1 = [10, 12, 23, 23, 16, 23, 21, 16]
        self.data2 = [14, 15, 20, 25, 18, 22, 24, 19]
        self.pop_mean = 15.0
        
    def test_mean(self):
        np_mean = np.mean(self.data1)
        my_mean = calculate_mean(self.data1)
        self.assertAlmostEqual(my_mean, np_mean, places=6)
        
    def test_variance(self):
        # Population Variance
        np_var_pop = np.var(self.data1, ddof=0)
        my_var_pop = calculate_variance(self.data1, ddof=0)
        self.assertAlmostEqual(my_var_pop, np_var_pop, places=6)
        
        # Sample Variance
        np_var_sam = np.var(self.data1, ddof=1)
        my_var_sam = calculate_variance(self.data1, ddof=1)
        self.assertAlmostEqual(my_var_sam, np_var_sam, places=6)

    def test_std_dev(self):
        # Population Std Dev
        np_std_pop = np.std(self.data1, ddof=0)
        my_std_pop = calculate_std_dev(self.data1, ddof=0)
        self.assertAlmostEqual(my_std_pop, np_std_pop, places=6)
        
        # Sample Std Dev
        np_std_sam = np.std(self.data1, ddof=1)
        my_std_sam = calculate_std_dev(self.data1, ddof=1)
        self.assertAlmostEqual(my_std_sam, np_std_sam, places=6)

    def test_sem(self):
        # SEM = s / sqrt(N)
        s = np.std(self.data1, ddof=1)
        n = len(self.data1)
        expected_sem = s / np.sqrt(n)
        my_sem = calculate_sem(self.data1)
        self.assertAlmostEqual(my_sem, expected_sem, places=6)

    def test_t_distribution(self):
        # Test symmetric CDF properties
        self.assertAlmostEqual(t_cdf(0.0, df=10), 0.5, places=4)
        # Check standard critical value for df=7 (t=2.365 is approx 97.5% CDF)
        self.assertAlmostEqual(t_cdf(2.365, df=7), 0.9750, places=3)
        # Test ppf
        self.assertAlmostEqual(t_ppf(0.975, df=7), 2.3646, places=3)

    def test_confidence_interval(self):
        # For data1: mean = 18.0, df=7. t_crit for 95% CI is 2.3646.
        # SEM = 5.2372 / sqrt(8) = 1.8516. Margin of error = 2.3646 * 1.8516 = 4.3783
        # CI = [13.6217, 22.3783]
        lower, upper = calculate_confidence_interval(self.data1, confidence=0.95)
        self.assertAlmostEqual(lower, 13.6217, places=3)
        self.assertAlmostEqual(upper, 22.3783, places=3)

    def test_t_test_1sample(self):
        # Test comparing data1 to hypothesized population mean of 15.0
        # t = (18.0 - 15.0) / 1.8516 = 1.6202
        # df = 7
        t_stat, p_val = t_test_1sample(self.data1, self.pop_mean)
        self.assertAlmostEqual(t_stat, 1.6202, places=3)
        # p-value should be ~ 0.1492 (calculated using scipy.stats.ttest_1samp)
        self.assertAlmostEqual(p_val, 0.1492, places=3)

    def test_t_test_2sample_ind(self):
        # Test independent two-sample t-test with equal variances
        t_stat, p_val = t_test_2sample_ind(self.data1, self.data2, equal_var=True)
        # Expected results:
        # mean1 = 18.0, mean2 = 19.625
        # t-statistic = -0.6999
        # df = 14, p-value = 0.4955
        self.assertAlmostEqual(t_stat, -0.6999, places=3)
        self.assertAlmostEqual(p_val, 0.4955, places=3)

        # Test Welch's t-test (unequal variances)
        t_stat_w, p_val_w = t_test_2sample_ind(self.data1, self.data2, equal_var=False)
        # Expected Welch:
        # t-statistic = -0.6999
        # df = ~13.04, p-value = 0.4963
        self.assertAlmostEqual(t_stat_w, -0.6999, places=3)
        self.assertAlmostEqual(p_val_w, 0.4963, places=3)

if __name__ == '__main__':
    unittest.main()
