---
layout: post
title: 07-02-00 Multiple Linear Regression and OLS
chapter: "07"
order: 2
lang: en
categories:
- chapter07
lesson_type: required
---

In matrix form with design matrix $$\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$$ (including a leading column of ones), the linear model is:
$$\mathbf{Y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}.$$

## 1. Normal Equations & Orthogonal Projection

Setting the gradient of $$\|\mathbf{Y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$ to zero yields the normal equations:
$$\mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^T\mathbf{Y} \implies \hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{Y}$$
when $$\mathbf{X}$$ has full column rank. Geometrically, $$\hat{\mathbf{Y}} = \mathbf{H}\mathbf{Y}$$ is the orthogonal projection of $$\mathbf{Y}$$ onto $$\mathrm{Col}(\mathbf{X})$$, so $$\mathbf{X}^T\mathbf{e} = \mathbf{0}$$.

## 2. Gauss–Markov Theorem

If $$\mathbb{E}[\boldsymbol{\varepsilon} \mid \mathbf{X}] = \mathbf{0}$$ and $$\mathrm{Cov}(\boldsymbol{\varepsilon} \mid \mathbf{X}) = \sigma^2 \mathbf{I}$$ (homoscedastic, uncorrelated errors—normality is **not** required), OLS is **BLUE** (*Best Linear Unbiased Estimator*).

## 3. Numerical Stability

In practice, never invert $$\mathbf{X}^T\mathbf{X}$$ directly because it squares the condition number. Libraries such as NumPy and scikit-learn solve OLS via **QR** or **SVD** decompositions.
