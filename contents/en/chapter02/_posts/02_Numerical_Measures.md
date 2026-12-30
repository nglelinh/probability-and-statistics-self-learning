---
layout: post
title: 02-02-00 Numerical Measures
chapter: "02"
order: 2
lang: en
categories:
- chapter02
lesson_type: required
---

Visual inspection alone rarely suffices to compare distributions. **Numerical measures** compress a dataset into three core dimensions: **center (location)**, **spread (dispersion)**, and **shape (skewness & kurtosis)**.

## 1. Measures of Center

- **Sample Mean:** $$\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$$ (sensitive to outliers; 0% breakdown point).
- **Median:** Middle value of the sorted sample (robust; 50% breakdown point).
- **Mode:** Most frequent value (the only valid center summary for nominal data).

## 2. Measures of Spread

- **Sample Variance (Bessel-corrected):** $$s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$$.
- **Sample Standard Deviation:** $$s = \sqrt{s^2}$$.
- **Interquartile Range (IQR):** $$\mathrm{IQR} = Q_3 - Q_1$$ (robust; 25% breakdown point).
- **Range:** $$\max(x) - \min(x)$$.

### NumPy vs. pandas `ddof` Gotcha

- `numpy.var()` and `numpy.std()` default to `ddof=0` (dividing by $$n$$, population formula).
- `pandas.Series.var()` and `.std()` default to `ddof=1` (dividing by $$n-1$$, unbiased sample variance).
- Always pass `ddof=1` explicitly in NumPy when computing sample variance or standard deviation.

```python
import numpy as np

data = np.array([10, 12, 14, 15, 19])
sample_var = np.var(data, ddof=1)
sample_std = np.std(data, ddof=1)
print(f"s^2 = {sample_var:.4f}, s = {sample_std:.4f}")
```

## 3. Shape Measures

- **Skewness:** Measures asymmetry (right-skewed data typically satisfies $$\text{mean} > \text{median}$$).
- **Excess Kurtosis:** Measures tail heaviness relative to a Gaussian distribution (normal has excess kurtosis $0$).
