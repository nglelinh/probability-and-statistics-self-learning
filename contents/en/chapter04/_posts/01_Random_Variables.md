---
layout: post
title: 04-01-00 Random Variables
chapter: "04"
order: 1
lang: en
categories:
- chapter04
lesson_type: required
---

A **random variable** $$X: \Omega \to \mathbb{R}$$ maps outcomes in an abstract sample space to real numbers so we can apply calculus, algebra, and optimization to uncertainty.

## 1. Discrete Random Variables & PMF

A discrete random variable takes finitely or countably many values. Its **probability mass function (PMF)** $$p(x) = P(X = x)$$ satisfies:
1. $$p(x) \ge 0$$ for all $$x$$.
2. $$\sum_x p(x) = 1$$.

## 2. Continuous Random Variables & PDF

A continuous random variable is described by a **probability density function (PDF)** $$f(x)$$ satisfying:
1. $$f(x) \ge 0$$ for all $$x$$.
2. $$\int_{-\infty}^{\infty} f(x)\,dx = 1$$.
3. $$P(a \le X \le b) = \int_a^b f(x)\,dx$$.

Note that $$f(x)$$ is a **density**, not a probability: it can exceed $1$, and for any single point $$x_0$$, $$P(X = x_0) = 0$$.

## 3. Cumulative Distribution Function (CDF)

Defined uniformly for both discrete and continuous variables:
$$F(x) = P(X \le x).$$
Every CDF is non-decreasing, right-continuous, with $$\lim_{x \to -\infty} F(x) = 0$$ and $$\lim_{x \to +\infty} F(x) = 1$$.
