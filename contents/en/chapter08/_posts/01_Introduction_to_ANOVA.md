---
layout: post
title: 08-01-00 Introduction to ANOVA
chapter: "08"
order: 1
lang: en
categories:
- chapter08
lesson_type: required
---

Comparing $$k \ge 3$$ group means with repeated pairwise $$t$$-tests inflates the family-wise Type I error rate. **Analysis of Variance (ANOVA)** tests all group means simultaneously with a single omnibus hypothesis:
$$H_0: \mu_1 = \mu_2 = \cdots = \mu_k, \qquad H_a: \text{at least one pair } \mu_i \neq \mu_j.$$

## Sum-of-Squares Decomposition

For $$k$$ groups with group sizes $$n_i$$, total sample size $$N = \sum n_i$$, group means $$\bar{x}_i$$, and grand mean $$\bar{x}$$:
$$\mathrm{SS}_{\text{Total}} = \mathrm{SS}_{\text{Between}} + \mathrm{SS}_{\text{Within}},$$
where:
- $$\mathrm{SS}_{\text{Between}} = \sum_{i=1}^k n_i(\bar{x}_i - \bar{x})^2$$ captures signal between groups ($$df_1 = k - 1$$).
- $$\mathrm{SS}_{\text{Within}} = \sum_{i=1}^k \sum_{j=1}^{n_i} (x_{ij} - \bar{x}_i)^2$$ captures noise within groups ($$df_2 = N - k$$).

## Core Assumptions

1. Independence of observations across and within groups.
2. Approximate normality of residuals within each group.
3. Homoscedasticity (equal variances $$\sigma_1^2 = \cdots = \sigma_k^2$$); if violated, use Welch's ANOVA.
