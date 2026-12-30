---
layout: post
title: 06-02-00 Inference for Linear Models
chapter: "06"
order: 2
lang: en
categories:
- chapter06
lesson_type: required
---

Fitting a regression line gives point estimates $$\hat{\beta}_j$$, but scientific and business decisions require quantifying uncertainty around each coefficient and checking joint significance.

## 1. Individual Coefficient $$t$$-tests

Under classical normal linear regression assumptions ($$\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$$) with $$n$$ observations and $$p$$ predictors (plus intercept):
$$t_j = \frac{\hat{\beta}_j - \beta_{j,0}}{\mathrm{SE}(\hat{\beta}_j)} \sim t_{n-p-1}.$$

## 2. Overall $$F$$-test

Tests $$H_0: \beta_1 = \beta_2 = \cdots = \beta_p = 0$$ jointly against the alternative that at least one slope is nonzero:
$$F = \frac{(\mathrm{TSS} - \mathrm{RSS}) / p}{\mathrm{RSS} / (n - p - 1)} \sim F_{p,\,n-p-1}.$$

## 3. Confidence Intervals vs. Prediction Intervals

- **Confidence interval** for the conditional mean $$\mathbb{E}[Y \mid x_0]$$ captures estimation uncertainty in $$\hat{\beta}$$.
- **Prediction interval** for a new individual observation $$Y_0$$ is strictly wider because it adds irreducible noise $$\sigma^2$$ inside the square root.
