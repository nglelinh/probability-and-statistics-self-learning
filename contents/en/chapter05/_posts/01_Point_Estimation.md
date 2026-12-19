---
layout: post
title: 05-01-00 Point Estimation
chapter: "05"
order: 1
lang: en
categories:
- chapter05
lesson_type: required
---

Point estimation constructs a function $$\hat{\theta} = g(X_1, \ldots, X_n)$$ (an **estimator**) whose realized value (an **estimate**) approximates an unknown population parameter $$\theta$$.

## 1. Quality Criteria

- **Unbiasedness:** $$\mathbb{E}[\hat{\theta}] = \theta$$. Example: $$S^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X})^2$$ is unbiased for $$\sigma^2$$, whereas dividing by $$n$$ has bias $$-\sigma^2/n$$.
- **Consistency:** $$\hat{\theta}_n \xrightarrow{P} \theta$$ as $$n \to \infty$$.
- **Bias–Variance Decomposition (for parameter MSE):**
  $$\mathrm{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2] = \mathrm{Bias}(\hat{\theta})^2 + \mathrm{Var}(\hat{\theta}).$$

## 2. Maximum Likelihood Estimation (MLE)

Given i.i.d. observations with density/mass $$f(x_i \mid \theta)$$, maximize the log-likelihood:
$$\ell(\theta) = \sum_{i=1}^n \log f(x_i \mid \theta), \qquad \hat{\theta}_{\text{MLE}} = \arg\max_\theta \ell(\theta).$$

Classic examples:
- Bernoulli($$p$$): $$\hat{p}_{\text{MLE}} = \bar{x}$$.
- Poisson($$\lambda$$): $$\hat{\lambda}_{\text{MLE}} = \bar{x}$$.
- Exponential(rate $$\lambda$$): $$\hat{\lambda}_{\text{MLE}} = 1/\bar{x}$$.
- Uniform$$(0, \theta)$$: $$\hat{\theta}_{\text{MLE}} = \max_i x_i$$ (consistent, yet **biased** downward: $$\mathbb{E}[\hat{\theta}_{\text{MLE}}] = \frac{n}{n+1}\theta$$).

## 3. Method of Moments (MoM)

Equate population moments $$\mathbb{E}[X^k]$$ to sample moments $$m_k = \frac{1}{n}\sum X_i^k$$ (for variance, the exact MoM estimator divides by $$n$$, i.e., `data.var(ddof=0)`).
