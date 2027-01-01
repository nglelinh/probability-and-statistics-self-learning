---
layout: post
title: 04-03-00 Key Probability Distributions
chapter: "04"
order: 3
lang: en
categories:
- chapter04
lesson_type: required
---

Standard parametric distributions model recurring random mechanisms across engineering, science, and machine learning.

## 1. Discrete Distributions

| Distribution | Support | Mean | Variance | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli($$p$$)** | $$\{0, 1\}$$ | $$p$$ | $$p(1-p)$$ | Single binary trial |
| **Binomial($$n, p$$)** | $$\{0, \ldots, n\}$$ | $$np$$ | $$np(1-p)$$ | Successes in $$n$$ i.i.d. trials |
| **Poisson($$\lambda$$)** | $$\{0, 1, 2, \ldots\}$$ | $$\lambda$$ | $$\lambda$$ | Event counts in fixed interval |

## 2. Continuous Distributions

### Short Video: Maxwell–Boltzmann Distribution Experiment (Beads & Motor)

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#050508;" src="{{ site.baseurl }}/public/videos/reels/maxwell-boltzmann-distribution.mp4"></video>
</div>

A 19-second physical experiment (source: [gao.lab](https://www.facebook.com/reel/1194890502957912)): bouncing beads colliding and trading energy like gas molecules naturally settle into the right-skewed **Maxwell–Boltzmann** continuous distribution (paired with speed-density curves at 200 K, 300 K, 500 K, and 2000 K), because vastly more microstates correspond to intermediate speeds than extreme ones.



| Distribution | Support | Mean | Variance | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| **Uniform($$a, b$$)** | $$[a, b]$$ | $$\frac{a+b}{2}$$ | $$\frac{(b-a)^2}{12}$$ | Equal density on an interval |
| **Exponential($$\lambda$$)** | $$[0, \infty)$$ | $$1/\lambda$$ | $$1/\lambda^2$$ | Memoryless waiting times |
| **Normal($$\mu, \sigma^2$$)** | $$(-\infty, \infty)$$ | $$\mu$$ | $$\sigma^2$$ | CLT limits, additive noise |
| **Student-$$t$$($$\nu$$)** | $$(-\infty, \infty)$$ | $0$ ($$\nu>1$$) | $$\frac{\nu}{\nu-2}$$ ($$\nu>2$$) | Inference with unknown $$\sigma$$ |
| **$$\chi^2(k)$$** | $$[0, \infty)$$ | $$k$$ | $$2k$$ | Sum of $$k$$ squared standard normals |

Note: In `scipy.stats.expon`, the `scale` parameter is $$1/\lambda$$ (the mean), **not** the rate $$\lambda$$.
