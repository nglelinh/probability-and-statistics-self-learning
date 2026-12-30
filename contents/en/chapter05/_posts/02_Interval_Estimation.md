---
layout: post
title: 05-02-00 Interval Estimation and Confidence Intervals
chapter: "05"
order: 2
lang: en
categories:
- chapter05
lesson_type: required
---

A point estimate without uncertainty hides sample size. A **confidence interval (CI)** attaches a principled range of plausible parameter values to the estimate.

## 1. Frequentist Meaning of 95% Confidence

In the frequentist view, the true parameter $$\mu$$ is **fixed** while the interval $$[L(X), U(X)]$$ is **random**. A 95% CI procedure means that across repeated independent samples, roughly 95% of constructed intervals contain $$\mu$$—it does **not** assign a 95% probability to $$\mu$$ for a single realized interval.

## 2. Known vs. Unknown Population Variance

- **Known $$\sigma$$ ($$z$$-interval):** $$\bar{x} \pm z_{\alpha/2}\,\frac{\sigma}{\sqrt{n}}$$.
- **Unknown $$\sigma$$ ($$t$$-interval, normal population or large $$n$$):**
  $$\bar{x} \pm t_{\alpha/2,\,n-1}\,\frac{s}{\sqrt{n}}, \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2}.$$

Using $$z = 1.96$$ with sample $$s$$ at $$n = 30$$ under-covers the true mean (roughly **94.27%** instead of 95%); using $$t_{0.975, 29} \approx 2.0452$$ restores nominal 95% coverage.

## 3. Nonparametric Bootstrap

For complex statistics (medians, correlations, AUC) lacking a simple analytical pivot, resample $$n$$ points **with replacement** $$B$$ times (e.g., $$B \ge 2000$$) to estimate the sampling distribution and construct percentile or BCa confidence intervals.
