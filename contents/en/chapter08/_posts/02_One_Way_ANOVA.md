---
layout: post
title: 08-02-00 One-Way ANOVA and Tukey's HSD
chapter: "08"
order: 2
lang: en
categories:
- chapter08
lesson_type: required
---

Standardizing sums of squares by their degrees of freedom gives the **mean squares** and the right-tailed $$F$$-statistic:
$$\mathrm{MS}_{\text{Between}} = \frac{\mathrm{SS}_{\text{Between}}}{k - 1}, \qquad \mathrm{MS}_{\text{Within}} = \frac{\mathrm{SS}_{\text{Within}}}{N - k}, \qquad F = \frac{\mathrm{MS}_{\text{Between}}}{\mathrm{MS}_{\text{Within}}}.$$

Under $$H_0$$ and ANOVA assumptions, $$F \sim F_{k-1,\,N-k}$$.

## 1. Worked Example Verification

With $$k = 3$$ groups ($$n = 3$$ each, $$N = 9$$), $$\mathrm{SS}_{\text{Between}} = 54$$, $$\mathrm{SS}_{\text{Within}} = 24$$:
- $$\mathrm{MS}_{\text{Between}} = 54/2 = 27.0$$, $$\mathrm{MS}_{\text{Within}} = 24/6 = 4.0$$.
- $$F = 27.0 / 4.0 = 6.75 > F_{0.05;\,2,6} \approx 5.1433$$ ($$p \approx 0.0291 < 0.05$$) $$\implies$$ reject $$H_0$$.
- Effect size: $$\eta^2 = 54/78 \approx 0.6923$$.

## 2. Post-hoc Testing: Tukey's HSD

Only after a significant omnibus $$F$$-test, run Tukey's Honestly Significant Difference test to pinpoint differing pairs while controlling the family-wise error rate at $$\alpha$$:
$$\mathrm{HSD} = q_{\alpha;\,k,\,N-k}\sqrt{\frac{\mathrm{MS}_{\text{Within}}}{n}}.$$

In the worked example, $$q_{0.05;\,3,6} \approx 4.3392$$, so $$\mathrm{HSD} \approx 5.0105$$. Only $$\vert\bar{x}_C - \bar{x}_A\vert = 6.0 > 5.0105$$ is statistically significant.

Note: When simulating independent groups in Python, pass **distinct** `random_state` seeds (or draw from a single generator) so groups are genuinely independent.
