---
layout: post
title: 07-05-00 Logistic Regression and Linear Classification
chapter: "07"
order: 5
lang: en
categories:
- chapter07
lesson_type: required
---

Logistic regression models binary class probabilities $$p(\mathbf{x}) = P(Y = 1 \mid \mathbf{x}) \in (0, 1)$$ by passing a linear predictor through the **sigmoid** function.

## 1. Sigmoid & Log-Odds

$$p(\mathbf{x}) = \sigma(\mathbf{x}^T\boldsymbol{\beta}) = \frac{1}{1 + e^{-\mathbf{x}^T\boldsymbol{\beta}}}, \qquad \log\frac{p(\mathbf{x})}{1 - p(\mathbf{x})} = \mathbf{x}^T\boldsymbol{\beta}.$$

Each unit increase in $$x_j$$ shifts the **log-odds** by $$\beta_j$$ and multiplies the **odds** by $$e^{\beta_j}$$.

## 2. Maximum Likelihood (Binary Cross-Entropy)

$$\ell(\boldsymbol{\beta}) = \sum_{i=1}^n \left[y_i \log p_i + (1 - y_i)\log(1 - p_i)\right].$$

Because the negative log-likelihood is convex, gradient descent or Newton/L-BFGS finds the global optimum (unless data are linearly separable without regularization, in which case weights diverge). In `scikit-learn`, `C = 1 / λ` controls inverse regularization strength.
