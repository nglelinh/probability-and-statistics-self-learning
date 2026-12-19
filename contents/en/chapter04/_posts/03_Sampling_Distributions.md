---
layout: post
title: 04-04-00 Sampling Distributions and the CLT
chapter: "04"
order: 4
lang: en
categories:
- chapter04
lesson_type: required
---

Before a dataset is collected, every sample statistic (mean, variance, regression slope) is itself a random variable. Its probability distribution across repeated samples is called its **sampling distribution**.

## 1. Standard Error of the Mean

For an i.i.d. sample $$X_1, \ldots, X_n$$ with mean $$\mu$$ and finite variance $$\sigma^2$$:
$$\mathbb{E}[\bar{X}] = \mu, \qquad \mathrm{Var}(\bar{X}) = \frac{\sigma^2}{n}, \qquad \mathrm{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}.$$

Precision scales as $$1/\sqrt{n}$$: cutting the standard error in half requires **4×** as many observations.

## 2. Central Limit Theorem (CLT)

If $$X_1, \ldots, X_n$$ are i.i.d. with mean $$\mu$$ and finite positive variance $$\sigma^2$$, then as $$n \to \infty$$:
$$\frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1).$$

When $$\sigma$$ is unknown and replaced by the sample standard deviation $$s$$ (with `ddof=1`), the exact pivot for normal data follows a Student-$$t$$ distribution with $$n - 1$$ degrees of freedom.
