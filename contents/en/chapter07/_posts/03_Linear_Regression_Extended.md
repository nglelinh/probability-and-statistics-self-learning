---
layout: post
title: 07-03-00 Regression Diagnostics and Extended Models
chapter: "07"
order: 3
lang: en
categories:
- chapter07
lesson_type: required
---

A high $$R^2$$ does not guarantee a valid linear model. Diagnostic checks verify whether linearity, independence, homoscedasticity, normality, and low multicollinearity hold.

## 1. Adjusted $$R^2$$ and RSE

Because adding any predictor never decreases $$R^2$$, compare models using:
$$R^2_{\text{adj}} = 1 - \frac{\mathrm{RSS}/(n - p - 1)}{\mathrm{TSS}/(n - 1)}, \qquad \mathrm{RSE} = \sqrt{\frac{\mathrm{RSS}}{n - p - 1}}.$$

## 2. Residual Diagnostics

- **Residuals vs. Fitted:** Detects nonlinearity (curved patterns) and heteroscedasticity (funnel shapes).
- **Normal Q–Q Plot:** Checks whether residuals follow a Gaussian distribution (needed for exact finite-sample $$t$$/$$F$$ inference).
- **Scale–Location Plot:** Uses $$\sqrt{\vert r_i\vert}$$ where exact internally studentized residuals divide by $$s\sqrt{1 - h_{ii}}$$ (dividing by `residuals.std(ddof=1)` alone is an approximation ignoring leverage $$h_{ii}$$).
- **VIF (Variance Inflation Factor):** Flags severe multicollinearity when $$\mathrm{VIF}_j = \frac{1}{1 - R_j^2} > 5$$–$10$.
