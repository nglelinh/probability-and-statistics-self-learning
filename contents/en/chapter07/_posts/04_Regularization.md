---
layout: post
title: 07-04-00 Regularization — Ridge, Lasso, and Elastic Net
chapter: "07"
order: 4
lang: en
categories:
- chapter07
lesson_type: required
---

When predictors are numerous or strongly correlated, OLS exhibits high variance. **Regularization** trades a small amount of bias for a large reduction in variance by penalizing coefficient magnitude (the intercept $$\beta_0$$ is left unpenalized).

## 1. Objectives

- **Ridge ($$L_2$$):** $$\sum_{i=1}^n (y_i - \beta_0 - \mathbf{x}_i^T\boldsymbol{\beta})^2 + \lambda \sum_{j=1}^p \beta_j^2$$. Closed form (centered data): $$\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}^T\mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$.
- **Lasso ($$L_1$$):** $$\sum_{i=1}^n (y_i - \beta_0 - \mathbf{x}_i^T\boldsymbol{\beta})^2 + \lambda \sum_{j=1}^p \vert\beta_j\vert$$. Induces sparsity (exact zeros) via soft-thresholding.
- **Elastic Net:** Combines both $$L_1$$ and $$L_2$$ penalties to handle grouped correlated features.

## 2. Critical `scikit-learn` Scaling Gotcha

1. Always standardize predictors (`StandardScaler`) inside a CV pipeline before applying Ridge/Lasso.
2. `Ridge(alpha=λ)` minimizes $$\mathrm{RSS} + \alpha\|\boldsymbol{\beta}\|_2^2$$, whereas `Lasso(alpha=α)` minimizes $$\frac{1}{2n}\mathrm{RSS} + \alpha\|\boldsymbol{\beta}\|_1$$. To compare equal penalty weights on RSS, set `lasso_alpha = lambda_param / (2 * n_samples)`.
