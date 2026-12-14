---
layout: post
title: introduction
order: 1
chapter: home
---

# Xác suất và Thống kê Tính toán: Giải mã Bất định bằng Toán học và Mô phỏng Dữ liệu

Không ít người từng đi qua một học kỳ xác suất – thống kê đại cương với ấn tượng rằng môn học này chỉ xoay quanh việc lắp số vào công thức đóng, tra bảng phân phối chuẩn $$z$$, bảng Student $$t$$ rồi áp dụng máy móc quy tắc *"nếu $$p < 0{,}05$$ thì bác bỏ giả thuyết $$H_0$$"*. Cách học thuộc lòng ấy thường sụp đổ ngay khi bước vào dữ liệu thực tế: nơi phân phối bị lệch nặng, nhiễu ngoại lai xuất hiện, số chiều biến đầu vào lớn, hoặc cỡ mẫu hàng triệu dòng khiến hầu như mọi khác biệt nhỏ nhặt đều cho $$p$$-value cực nhỏ.

Khóa học **Xác suất và Thống kê Tính toán** này đi theo một hướng tiếp cận hiện đại và thực chất hơn hẳn: đặt **lý thuyết xác suất chặt chẽ** (theo tinh thần *Sheldon Ross* và *OpenIntro Statistics*) song hành trực tiếp với **tư duy mô phỏng Monte Carlo, tái lấy mẫu (*resampling / cross-validation*) và thực nghiệm Python (NumPy, SciPy, scikit-learn)**. Mỗi định lý không còn là dòng chữ tĩnh trên trang giấy — bạn vừa hiểu chứng minh toán học đứng sau nó, vừa tự tay sinh hàng vạn mẫu số liệu để nhìn tận mắt các quy luật ngẫu nhiên hội tụ trên màn hình.

<div class="content-box insight-box textbook-block" markdown="1">

**Tư tưởng hạt nhân xuyên suốt 8 chương.** Từ Luật số lớn (LLN) và Định lý giới hạn trung tâm (CLT) trong lý thuyết xác suất cho tới bài toán đánh giá mô hình dự báo trong khoa học dữ liệu, toàn bộ suy luận thống kê xoay quanh nghệ thuật định lượng sai số mẫu và **Phân rã Chệch – Phương sai (*Bias–Variance Decomposition*)**:

$$\mathbb{E}\!\left[\bigl(Y - \hat{f}(X)\bigr)^2\right] = \operatorname{Bias}^2\!\bigl(\hat{f}(X)\bigr) + \operatorname{Var}\!\bigl(\hat{f}(X)\bigr) + \sigma_\varepsilon^2$$

*Hiểu trực quan:* Mọi bài toán học từ dữ liệu hữu hạn đều đi trên một sợi dây cân bằng: nếu chọn mô hình quá cứng nhắc, ước lượng sẽ luôn bắn lệch khỏi quy luật thật (*độ chệch cao — underfitting*); nhưng nếu chiều theo từng điểm dữ liệu một cách quá linh hoạt, mô hình sẽ học thuộc cả nhiễu ngẫu nhiên và dao động dữ dội mỗi khi thu thập bộ mẫu mới (*phương sai cao — overfitting*). Hiểu rõ cơ chế này là điều quan trọng thống nhất ước lượng điểm/khoảng, kiểm định giả thuyết, kiểm định chéo (*Cross-Validation*), tiêu chuẩn thông tin AIC/BIC và các phương pháp học thống kê hiện đại.

</div>

<figure class="textbook-figure" style="margin: 1.6rem 0; text-align: center;">
  <img src="{{ site.baseurl }}/img/home/intro_concept.svg" alt="Phễu hội tụ Monte Carlo của Luật số lớn và đường cong chữ U của Đánh đổi Chệch - Phương sai" style="max-width: 100%; height: auto; display: block; margin: 0 auto;">
  <figcaption style="margin-top: 0.6rem; font-size: 0.92rem; color: #475569; font-style: italic;">
    Hai quy luật định hình tư duy thống kê hiện đại: (Trái) Luật số lớn và Định lý giới hạn trung tâm đảm bảo trung bình mẫu $\bar{X}_n$ hội tụ về kỳ vọng thật $\mu$ với dải bất định thu hẹp theo tỷ lệ $1/\sqrt{n}$; (Phải) Sai số tổng quát hóa $\operatorname{MSE}$ đạt cực tiểu tại điểm cân bằng tối ưu giữa $\operatorname{Bias}^2$ giảm dần và $\operatorname{Variance}$ tăng dần.
  </figcaption>
</figure>

## Bốn chặng kiến thức của khóa học

Khóa học gồm **8 chương (36 bài giảng tiếng Việt hoàn chỉnh 100% cùng 15 bài tiếng Anh)** và **36 video ngắn**, kết nối mạch lạc giữa nền tảng cổ điển và thống kê dữ liệu năm 2022–2026:

1. **Chặng I · Chương 01–02 — Tư duy Thống kê Tính toán và Khám phá Dữ liệu (12 bài):** Ôn tập công cụ giải tích (liên tục, đạo hàm, cực trị) dưới cách nhìn tối ưu hàm mất mát; làm chủ khung học có giám sát, phân rã *Bias–Variance*, *Cross-Validation*, tiêu chuẩn *AIC/BIC*, cùng thống kê mô tả bền vững trước giá trị ngoại lai (cái bẫy trung bình cộng vs trung vị/IQR).
2. **Chặng II · Chương 03–04 — Xác suất, Biến ngẫu nhiên và Các Định lý Giới hạn (7 bài):** Không gian xác suất, xác suất có điều kiện, công thức Bayes, tính độc lập; biến ngẫu nhiên rời rạc và liên tục, kỳ vọng, phương sai, các họ phân phối nền tảng (Nhị thức, Poisson, Mũ, Chuẩn) cùng **Luật số lớn và Định lý giới hạn trung tâm**.
3. **Chặng III · Chương 05–06 — Ước lượng Tham số và Kiểm định Giả thuyết (6 bài):** Phân phối mẫu, ước lượng hợp lý cực đại (MLE), bản chất xác suất thật sự của khoảng tin cậy $$95\%$$, sai lầm loại I – loại II, lực kiểm định (*statistical power*), giá trị $$p$$-value và thiết kế thử nghiệm đối chứng ngẫu nhiên (**A/B Testing**).
4. **Chặng IV · Chương 07–08 — Mô hình Hồi quy Tuyến tính và Phân tích Phương sai ANOVA (11 bài):** Hồi quy đơn biến và đa biến, chẩn đoán phần dư, đa cộng tuyến, biến giả, suy luận trên hệ số hồi quy và phân tích phương sai (ANOVA). Đặc biệt, cuối mỗi chương đều có bài chuyên đề **Ứng dụng hiện đại** (*Conformal Prediction* bảo đảm độ phủ không cần giả thiết phân phối, thống kê đánh giá LLM, kiểm soát tỷ lệ phát hiện sai FDR quy mô lớn và suy luận nhân quả *Double Machine Learning*).

## Điều kiện đầu vào và lộ trình học cá nhân hóa

**Kiến thức cần biết trước:** Đại số và Giải tích một biến cơ bản (đạo hàm tìm cực trị, tích phân hàm mật độ — đã được ôn tập súc tích ngay trong các bài đầu của [Chương 01]({{ site.baseurl }}/contents/vi/chapter01/)) cùng kiến thức đọc hiểu Python căn bản.

| Đối tượng người học | Lộ trình đề xuất | Trọng tâm chính cần nắm vững |
|---|---|---|
| **Sinh viên CNTT, Khoa học Dữ liệu & Kinh tế lượng** | Học tuần tự toàn bộ **Chương 01 $$\rightarrow$$ Chương 08** (Bản tiếng Việt) | Thống kê mô tả, phân phối xác suất, CLT, khoảng tin cậy, kiểm định giả thuyết, hồi quy tuyến tính và ANOVA |
| **Kỹ sư Học máy, AI & Phân tích Sản phẩm (Product/Growth)** | Chương 01 $$\rightarrow$$ Chương 04–06 $$\rightarrow$$ Chương 07 + toàn bộ bài *Ứng dụng hiện đại* (VI/EN) | Đánh đổi Bias–Variance, Cross-Validation, thiết kế A/B testing đủ lực thống kê, Conformal Prediction, đánh giá mô hình lớn và Double ML |
| **Người chuẩn bị học sâu Thống kê Bayes & Học máy xác suất** | Chương 01, 03–05 $$\rightarrow$$ Chương 07 $$\rightarrow$$ chuyển tiếp sang khóa *Thống kê Bayes* | Xác suất có điều kiện, hàm mật độ liên tục, kỳ vọng/phương sai, ước lượng hợp lý cực đại (MLE) và mô hình tuyến tính |

<div class="content-box note-box textbook-block" markdown="1">

**Ghi chú về phiên bản ngôn ngữ:** Bản **Tiếng Việt** đã hoàn thiện đầy đủ toàn bộ 8 chương (36 bài giảng). Bản **Tiếng Anh** hiện bao gồm trọn vẹn [Chapter 01]({{ site.baseurl }}/contents/en/chapter01/) (8 bài nền tảng thống kê tính toán) cùng toàn bộ chuỗi bài chuyên đề *Modern Applications* của Chương 01–08.

</div>

## Vị trí trên Bản đồ Toán học và Kết nối Liên ngành

<figure class="textbook-figure" style="margin: 1.6rem 0; text-align: center;">
  <img src="{{ site.baseurl }}/img/home/intro_math_map.svg" alt="Bản đồ nhận thức Xác suất Thống kê tính toán và giao lộ sang Lý thuyết độ đo, Giải tích điều hòa, Lý thuyết thông tin và Học thống kê" style="max-width: 100%; height: auto; display: block; margin: 0 auto;">
  <figcaption style="margin-top: 0.6rem; font-size: 0.92rem; color: #475569; font-style: italic;">
    Xác suất và Thống kê kết nối chặt chẽ Giải tích và Đại số tuyến tính với Lý thuyết độ đo Kolmogorov, Giải tích điều hòa, Lý thuyết thông tin Shannon và Tối ưu hóa học máy.
  </figcaption>
</figure>

### Mở rộng sang các ngành Toán học hiện đại
- **Xác suất trên nền Lý thuyết độ đo (*Measure-Theoretic Probability*):** Ở bậc cao hơn, hệ tiên đề của Andrey Kolmogorov thống nhất hoàn toàn biến ngẫu nhiên rời rạc (tổng $$\sum$$), biến ngẫu nhiên liên tục (tích phân $$\int$$) và các phân phối hỗn hợp dưới cùng một không gian độ đo $$(\Omega, \mathcal{F}, \mathbb{P})$$, trong đó kỳ vọng $$\mathbb{E}[X] = \int_\Omega X\,d\mathbb{P}$$ chính là tích phân Lebesgue.
- **Giải tích điều hòa (*Harmonic Analysis & Characteristic Functions*):** Phép biến đổi Fourier của một phân phối xác suất — gọi là *hàm đặc trưng* $$\varphi_X(t) = \mathbb{E}[e^{itX}]$$ — biến phép cộng các biến ngẫu nhiên độc lập (tích chập mật độ phức tạp) thành phép nhân đại số đơn giản, tạo nên chứng minh thanh lịch và tổng quát nhất cho Định lý giới hạn trung tâm.
- **Lý thuyết thông tin (*Information Theory*):** Khái niệm Entropy Shannon, thông tin Fisher và phân kỳ Kullback–Leibler $$D_{\mathrm{KL}}(P \parallel Q)$$ đặt ra giới hạn vật lý – toán học cho mọi bài toán thống kê: ước lượng hợp lý cực đại (MLE) thực chất là tìm mô hình gần phân phối thực nghiệm nhất theo $$D_{\mathrm{KL}}$$, còn **bất đẳng thức Cramér–Rao** chặn dưới phương sai của mọi ước lượng không chệch.
- **Quá trình ngẫu nhiên và Lý thuyết học thống kê (*Stochastic Processes & Statistical Learning Theory*):** Mở rộng từ mẫu độc lập cùng phân phối (i.i.d.) sang dữ liệu phụ thuộc theo thời gian (chuỗi Markov, martingale, chuyển động Brown) và lý thuyết tập trung độ đo / chiều Vapnik–Chervonenkis giải thích khả năng tổng quát hóa trên không gian nhiều chiều.

### Liên thông trực tiếp trong hệ sinh thái khóa học
- **[Giải tích 1 và 2](https://nglelinh.github.io/calculus-self-learning/) & [Toán rời rạc](https://nglelinh.github.io/discrete-mathematics-self-learning/):** Toán rời rạc cung cấp tổ hợp đếm cho không gian mẫu hữu hạn, trong khi Giải tích cung cấp chuỗi vô hạn, tích phân suy rộng Gauss $$\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}$$, hàm Gamma và định thức Jacobian khi đổi biến vector ngẫu nhiên.
- **[Đại số tuyến tính](https://nglelinh.github.io/linear-algebra-self-learning/) & [Tối ưu hóa](https://nglelinh.github.io/optimization-for-data-science-self-learning/):** Dưới cách nhìn hình học, hồi quy bình phương tối thiểu (Chương 07) và phân tích phương sai ANOVA (Chương 08) chính là **phép chiếu trực giao** vector quan sát $$y \in \mathbb{R}^n$$ lên các không gian con trực giao, còn hồi quy Ridge/LASSO và MLE tổng quát được giải bằng thuật toán tối ưu lồi.
- **[Thống kê Bayes](https://nglelinh.github.io/bayesian-statistics-self-learning/):** Bước tiếp nối tự nhiên ngay sau khóa học này — mở rộng ước lượng điểm hợp lý cực đại sang suy luận toàn bộ phân phối hậu nghiệm bằng MCMC/PyMC, mô hình phân cấp đa tầng và đồ thị nhân quả.

---

*English Overview: **Probability and Computational Statistics Self-Learning** pairs classical probability and mathematical statistics with hands-on Monte Carlo simulation, resampling, and Python data analysis. The complete **Vietnamese curriculum spans 8 chapters (36 lessons and 36 short videos)** from statistical learning foundations, probability distributions, estimation, and hypothesis testing to linear regression and ANOVA; the **English track** currently includes all of [Chapter 01]({{ site.baseurl }}/contents/en/chapter01/) plus modern application lessons (Conformal Prediction, LLM evaluation, large-scale A/B testing, Double ML) across Chapters 01–08.*
