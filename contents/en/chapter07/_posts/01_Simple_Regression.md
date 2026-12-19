---
layout: post
title: 07-01-00 Correlation and Simple Linear Regression
chapter: "07"
order: 1
lang: en
categories:
- chapter07
lesson_type: required
---

Simple linear regression models the expected value of a continuous response $$Y$$ as a linear function of a single predictor $$X$$:
$$Y = \beta_0 + \beta_1 X + \varepsilon.$$

## 1. Ordinary Least Squares (OLS) Estimates

Minimizing $$\mathrm{RSS} = \sum_{i=1}^n (y_i - \beta_0 - \beta_1 x_i)^2$$ yields:
$$\hat{\beta}_1 = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2} = r_{XY}\frac{s_Y}{s_X}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1\bar{x}.$$

## 2. Coefficient of Determination ($$R^2$$)

With $$\mathrm{TSS} = \sum (y_i - \bar{y})^2$$ and $$\mathrm{RSS} = \sum (y_i - \hat{y}_i)^2$$:
$$R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}} = r_{XY}^2 \in [0, 1].$$

Correlation and linear regression measure **association**, not causation; beware confounding variables and extrapolation beyond the observed range of $$X$$.
