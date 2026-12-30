---
layout: post
title: 06-01-00 Hypothesis Testing
chapter: "06"
order: 1
lang: en
categories:
- chapter06
lesson_type: required
---

Hypothesis testing provides a formal procedure to distinguish genuine signal from random sampling variation under a default null model $$H_0$$.

## 1. Exact Definition of the p-value

The **p-value** is the probability of observing a test statistic at least as extreme as the observed value **assuming $$H_0$$ is true**:
$$p = P(T \text{ as or more extreme than } t_{\text{obs}} \mid H_0).$$

Common misconceptions (false):
- The p-value is **not** $$P(H_0 \text{ is true} \mid \text{data})$$.
- $$1 - p$$ is **not** $$P(H_1 \text{ is true} \mid \text{data})$$.
- $$p < 0.05$$ does **not** imply practical importance (always report effect size and CI).

## 2. Type I Error, Type II Error, and Power

- **Type I error ($$\alpha$$):** Rejecting $$H_0$$ when $$H_0$$ is true (false positive). Fixed by the analyst before testing.
- **Type II error ($$\beta$$):** Failing to reject $$H_0$$ when $$H_1$$ is true (false negative). **Power** $$= 1 - \beta$$.
- Increasing sample size $$n$$ holds $$\alpha$$ fixed while **decreasing $$\beta$$** (raising power).

## 3. Core Tests & Multiple Testing

- **One-sample $$t$$-test:** $$t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}} \sim t_{n-1}$$ under $$H_0$$ (normal population or large $$n$$).
- **Two-sample Welch's $$t$$-test:** Prefer `scipy.stats.ttest_ind(a, b, equal_var=False)` when equal group variances cannot be guaranteed.
- **Multiple testing:** Running $$m = 20$$ independent null tests at $$\alpha = 0.05$$ inflates the family-wise false-positive probability to $$1 - 0.95^{20} \approx 64.15\%$$. Control FWER (Bonferroni) or FDR (Benjamini–Hochberg).
