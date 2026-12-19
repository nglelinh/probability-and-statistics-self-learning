---
layout: post
title: 07-06-00 Regularization Deep Dive — Geometry and Spectral Shift
chapter: "07"
order: 6
lang: en
categories:
- chapter07
lesson_type: optional
---

This extension examines *why* Ridge stabilizes ill-conditioned design matrices and *why* Lasso produces exact zeros.

## 1. SVD Spectral Shift in Ridge

If $$\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$$ with singular values $$d_j$$, OLS divides by $$d_j$$, blowing up tiny noise directions. Ridge replaces each factor $$1/d_j$$ with:
$$\frac{d_j}{d_j^2 + \lambda},$$
shrinking low-variance directions aggressively while preserving dominant signal directions.

## 2. Subgradient Geometry of Lasso

The $$L_1$$ norm is non-differentiable at $$\beta_j = 0$$, where its subdifferential is the interval $[-1, 1]$. For orthogonal standardized predictors, optimality yields the **soft-thresholding** operator:
$$\hat{\beta}_j^{\text{Lasso}} = \mathrm{sign}(\hat{\beta}_j^{\text{OLS}})\max\left(|\hat{\beta}_j^{\text{OLS}}| - \lambda,\, 0\right).$$
