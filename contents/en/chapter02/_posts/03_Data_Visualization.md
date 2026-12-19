---
layout: post
title: 02-03-00 Data Visualization
chapter: "02"
order: 3
lang: en
categories:
- chapter02
lesson_type: required
---

**Anscombe's Quartet** demonstrates why summary statistics can never replace plots: four datasets can share identical means, variances, correlations, and regression lines while looking completely different visually. This lesson matches chart types to variable types and highlights common visual distortions.

## 1. Choosing the Right Chart

| Goal | Variable Type | Recommended Plot |
| :--- | :--- | :--- |
| Distribution of one variable | Numerical | Histogram, KDE, boxplot, ECDF |
| Category counts | Categorical | Bar chart (sorted) |
| Relationship between two variables | Num × Num | Scatter plot (with alpha/trend) |
| Distribution across groups | Cat × Num | Side-by-side boxplot / violin plot |
| Trend over time | Time × Num | Line chart |

## 2. Reading Boxplots Correctly

- Box spans $$[Q_1, Q_3]$$ with a line at the median $$Q_2$$.
- Tukey whiskers extend to the most extreme observations within $$[Q_1 - 1.5\,\mathrm{IQR},\, Q_3 + 1.5\,\mathrm{IQR}]$$.
- Points beyond the whiskers are flagged as **potential outliers**—never delete them automatically without inspecting measurement error or domain context.

## 3. Avoiding Misleading Visuals

1. Truncating bar-chart y-axes (bars encode length from zero).
2. Using uneven histogram bin widths with raw counts instead of density.
3. Ignoring Simpson's paradox or hidden subgroups in pooled scatter plots.
