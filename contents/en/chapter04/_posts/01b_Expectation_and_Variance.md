---
layout: post
title: 04-02-00 Expectation and Variance
chapter: "04"
order: 2
lang: en
categories:
- chapter04
lesson_type: required
---

**Expectation** summarizes the center of a probability distribution; **variance** measures its squared dispersion; **covariance** and **correlation** capture linear dependence between variables.

## 1. Expectation and Linearity

- Discrete: $$\mathbb{E}[X] = \sum_x x\,p(x)$$ (provided $$\sum_x \vert x\vert\,p(x) < \infty$$).
- Continuous: $$\mathbb{E}[X] = \int_{-\infty}^{\infty} x\,f(x)\,dx$$ (provided $$\int \vert x\vert\,f(x)\,dx < \infty$$).
- **Linearity (always holds, even without independence):**
  $$\mathbb{E}[aX + bY + c] = a\mathbb{E}[X] + b\mathbb{E}[Y] + c.$$

## 2. Variance

$$\mathrm{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2.$$
- **Scaling & shift:** $$\mathrm{Var}(aX + b) = a^2\mathrm{Var}(X)$$.
- **Sum of two variables:**
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\mathrm{Cov}(X, Y).$$
  The identity $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y)$$ holds when $$\mathrm{Cov}(X, Y) = 0$$ (in particular, when $$X$$ and $$Y$$ are independent).

## 3. Covariance and Pearson Correlation

$$\mathrm{Cov}(X, Y) = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y], \qquad \rho_{XY} = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1].$$

Zero correlation implies no *linear* dependence, **not** independence (e.g., $$X \sim \mathcal{N}(0,1)$$ and $$Y = X^2$$ satisfy $$\mathrm{Cov}(X, Y) = 0$$ while being strictly dependent).
