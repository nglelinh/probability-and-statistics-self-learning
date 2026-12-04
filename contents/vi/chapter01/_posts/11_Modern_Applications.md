---
layout: post
title: 01-11-00 Ứng dụng và phát triển gần đây
chapter: "01"
order: 11
owner: nglelinh
lang: vi
categories:
- chapter01
lesson_type: optional
---

Phần lớn các công thức khoảng tin cậy cổ điển đều bắt đầu bằng một câu giả định rất đẹp nhưng hiếm khi đúng ngoài đời thực: *"Giả sử sai số tuân theo phân phối chuẩn..."*. Thế nhưng khi ta đưa vào một mạng nơ-ron sâu hay một mô hình ngôn ngữ lớn (LLM) như một hộp đen khổng lồ, chẳng ai biết phân phối sai số của nó có hình thù ra sao!

Đó là lý do trong giai đoạn gần đây, những ý tưởng cốt lõi của Chương 1 — tách mẫu, mô phỏng Monte Carlo và kiểm định chéo — đã lột xác thành **ba vũ khí hiện đại cực kỳ thực dụng**: **Conformal Prediction** (tạo khoảng dự đoán có bảo đảm toán học hữu hạn mẫu cho *bất kỳ* mô hình hộp đen nào), mô phỏng thống kê trong **đánh giá LLM**, và lý thuyết chính xác giải thích **Cross-Validation thực sự ước lượng đại lượng nào**.

---

## Kiến thức cần nhớ: Thống kê tính toán hiện đại mở rộng Chương 1 theo ba hướng nào?

![Thống kê Hiện đại trong Học máy và Khoa học Dữ liệu]({{ site.baseurl }}/img/course/ch01_11_modern_apps.svg)

1. **Conformal Prediction (Dự đoán bảo giác — Không cần giả định phân phối):** Chỉ cần giả định dữ liệu *có thể hoán đổi* (exchangeable), phương pháp dùng một tập hiệu chuẩn (calibration set) tách riêng để đo phân vị của sai số và dựng khoảng dự đoán đạt độ phủ $$\ge 1 - \alpha$$ chính xác ngay cả với cỡ mẫu hữu hạn.
2. **Mô phỏng & Bootstrap trong đánh giá LLM:** Thay vì tin một con số điểm benchmark duy nhất, các phòng thí nghiệm hiện đại dùng lấy mẫu nhiều lần và bootstrap để đo khoảng tin cậy khi so sánh hai mô hình ngôn ngữ.
3. **Bản chất mục tiêu của Cross-Validation:** Kết quả gần đây (Bates, Hastie, Tibshirani 2024) làm rõ rằng CV ước lượng tốt *sai số trung bình trên các tập huấn luyện ngẫu nhiên*, chứ không nhất thiết sát với sai số riêng của *một* mô hình cố định vừa huấn luyện.

---

## Conformal prediction như một quy trình kiểm định tách mẫu

### Video ngắn: Conformal Prediction — Dựng khoảng dự đoán bảo chứng 80%

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#050508;" src="{{ site.baseurl }}/public/videos/reels/prob-0108-conformal-prediction.mp4"></video>
</div>

Video dài khoảng 3 phút 07 giây (có nhạc nền nhẹ): sắp xếp 9 sai số hiệu chuẩn, chọn phân vị bậc k = 8 (q̂ = 1.9) và mở rộng dải dự đoán [ŷ − q̂, ŷ + q̂] có bảo chứng độ phủ hữu hạn mẫu không cần giả định phân phối chuẩn.

Một mô hình phân loại hoặc hồi quy $$f$$ thông thường chỉ trả về một giá trị dự đoán điểm $$\hat{y}$$. Trong các bài toán đòi hỏi kiểm soát rủi ro cao (chẩn đoán y khoa, xếp hạng, kiểm duyệt nội dung), người dùng cần một *tập dự đoán* $$C(x)$$ chứa nhãn thật với mức xác suất đảm bảo cho trước. **Split conformal prediction** thực hiện điều này bằng chính nguyên lý của tập kiểm định tách riêng (hold-out): ta khớp mô hình $$f$$ trên tập huấn luyện; trên tập hiệu chỉnh (calibration fold) độc lập kích thước $$n$$, tính điểm không phù hợp (nonconformity score) $$s_i = s(x_i, y_i)$$ (ví dụ phần dư tuyệt đối); rồi lấy phân vị thực nghiệm

$$
\hat{q} = \text{Quantile}_{1-\alpha}\bigl(s_1,\ldots,s_n,+\infty\bigr).
$$

Khi đó, dưới giả thiết tính trao đổi được (exchangeability) của dữ liệu, tập dự đoán $$C(x)=\{y : s(x,y)\le \hat{q}\}$$ đảm bảo mức độ phủ hữu hạn mẫu:

$$
P\bigl(Y_{n+1}\in C(X_{n+1})\bigr) \ge 1-\alpha.
$$

Kết quả này không yêu cầu nhiễu tuân theo phân phối chuẩn và cũng không đòi hỏi mô hình phải đúng đặc tả — chỉ cần giả thiết trao đổi được, tương tự nền tảng của kiểm định chéo thông thường. Chuyên khảo của Angelopoulos và Bates (*Foundations and Trends in Machine Learning*, 2023; [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)) trình bày công thức được phần lớn thư viện giai đoạn 2023–2026 tham chiếu, còn thư viện thuộc hệ sinh thái scikit-learn-contrib [MAPIE](https://mapie.readthedocs.io/) (Cordier, Blot, Lacombe, Morzadec, Capitaine, Brunel, COPA 2023) cho phép áp dụng quy trình hiệu chỉnh phân vị này lên nhiều bộ ước lượng khác nhau. Khi học đến khoảng tin cậy bootstrap ở các chương sau, có thể đối chiếu lại ý tưởng này: conformal prediction thay việc giả định một phân phối lấy mẫu bằng việc tái sử dụng trực tiếp tập hiệu chỉnh — đúng tinh thần tính toán của Chương 01.

## Mô phỏng trong đánh giá mô hình ngôn ngữ lớn (LLM)

Không có công thức dạng đóng nào để đo độ chính xác của một mô hình hội thoại. Liang, Bommasani, Lee và cộng sự (*Holistic Evaluation of Language Models*, [TMLR 2023](https://openreview.net/forum?id=iO4LZibEqW); [arXiv:2211.09110](https://arxiv.org/abs/2211.09110); bộ công cụ [stanford-crfm/helm](https://github.com/stanford-crfm/helm)) xem đánh giá LLM như một thí nghiệm thống kê có thiết kế chặt chẽ: 16 kịch bản cốt lõi, 7 nhóm thước đo (accuracy, **calibration**, robustness, fairness, bias, toxicity, efficiency) áp dụng thống nhất trên 30 mô hình theo cùng một giao thức. Chính Luật số lớn ở bài mở đầu đảm bảo cho giá trị trung bình trên nhiều kịch bản có ý nghĩa thống kê, thay vì chỉ dựa vào một con số đơn lẻ như một lần rút mẫu Monte Carlo.

Mức độ ưa thích của người dùng thậm chí còn khó mô hình hóa bằng giải tích hơn. Chiang, Zheng, Sheng, Angelopoulos, Li, Li, Zhu, Zhang, Jordan, Gonzalez và Stoica (*Chatbot Arena*, [ICML 2024](https://proceedings.mlr.press/v235/chiang24b.html); [arXiv:2403.04132](https://arxiv.org/abs/2403.04132)) thu thập phiếu so sánh cặp ẩn danh và ước lượng tham số năng lực Bradley–Terry $$\theta_i$$ cho từng mô hình. Với xác suất mô hình $$i$$ thắng mô hình $$j$$ là

$$
P(i \succ j) = \frac{e^{\theta_i}}{e^{\theta_i}+e^{\theta_j}},
$$

việc xếp hạng trở thành một bài toán ước lượng thống kê thay vì một bảng điểm cố định. Các khoảng tin cậy và chiến lược lấy mẫu cặp thích nghi trong nghiên cứu này chia sẻ cùng trực giác Monte Carlo và lấy mẫu lại như bài toán sinh nhật: thay vì suy diễn $$P(i\succ j)$$ từ một giả thuyết giải tích về năng lực mô hình, ta đếm kết quả các lượt so sánh lặp lại và lượng hóa độ bất định của ước lượng.

## Cross-validation thực sự ước lượng đại lượng nào?

Bài học về cross-validation trong Chương 01 thường xem điểm CV như ước lượng sai số kiểm tra của chính mô hình $$\hat{f}$$ vừa huấn luyện. Tuy nhiên, Bates, Hastie và Tibshirani (*Journal of the American Statistical Association*, 2023; [PMC11412612](https://pmc.ncbi.nlm.nih.gov/articles/PMC11412612/)) chứng minh rằng, ngay cả với hồi quy bình phương tối thiểu, kiểm định chéo $$K$$-fold thực chất ước lượng sai số dự đoán *trung bình* của các mô hình được huấn luyện trên những lần rút tập huấn luyện khác nhau — chứ không phải sai số riêng của mô hình $$\hat{f}$$ cụ thể sẽ được triển khai. Vì sai số giữa các fold có tương quan (mỗi điểm dữ liệu vừa tham gia huấn luyện ở fold này vừa dùng để kiểm định ở fold khác), sai số chuẩn tính theo công thức độc lập thông thường sẽ bị đánh giá thấp, khiến khoảng tin cậy có độ phủ thấp hơn mức danh nghĩa. Hướng khắc phục của nhóm tác giả là dùng kiểm định chéo **lồng nhau (nested CV)** để ước lượng phương sai này — phản ánh cùng nguyên tắc thận trọng khi tái sử dụng dữ liệu nhiều lần trong bài học về resampling. Trong scikit-learn, quy trình này tương ứng với việc đặt `GridSearchCV` bên trong một vòng `cross_val_score` ngoài, thay vì chỉ báo cáo giá trị `best_score_` vốn có xu hướng lạc quan.

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score

X, y = make_regression(n_samples=200, n_features=20, noise=8.0, random_state=0)
inner = KFold(n_splits=5, shuffle=True, random_state=0)
outer = KFold(n_splits=5, shuffle=True, random_state=1)
search = GridSearchCV(Ridge(), {"alpha": np.logspace(-2, 2, 9)}, cv=inner)
# CV ngoài ước lượng lỗi của *quy trình chọn mô hình*, không của một alpha.
scores = cross_val_score(search, X, y, cv=outer)
print("nested CV mean:", scores.mean(), "sd:", scores.std(ddof=1))
```

Đoạn mã trên minh họa trực tiếp phân biệt của Bates, Hastie và Tibshirani: đại lượng được báo cáo là hiệu suất trung bình của cả quy trình huấn luyện và tinh chỉnh lại mô hình trên các tập dữ liệu khác nhau, không phải của một giá trị `alpha` cố định.

## Tóm lược

Khi một bài báo trình bày việc hiệu chỉnh tập dự đoán bằng conformal prediction cho mô hình hộp đen, báo cáo bảng xếp hạng Arena kèm khoảng tin cậy, hay dùng kiểm định chéo lồng nhau để đánh giá quy trình tinh chỉnh, đó đều là những ứng dụng trực tiếp của các ý tưởng trong chương này. Các chương tiếp theo sẽ bổ sung lý thuyết biến ngẫu nhiên và kiểm định giả thuyết, nhưng mô phỏng, lấy mẫu lại và thói quen xác định rõ *đại lượng sai số nào đang được ước lượng* vẫn luôn là nền tảng xuyên suốt.

### Giải thích: tự tay dựng khoảng dự đoán Conformal Prediction trên 9 điểm hiệu chuẩn

Để thấy Conformal Prediction đơn giản và chặt chẽ đến mức nào, giả sử bạn có một mô hình hộp đen bất kỳ dự đoán giá nhà (tỷ đồng) và muốn khoảng dự đoán phủ đúng ít nhất **90%** ($$\alpha = 0.1$$) trên nhà mới.

1. **Bước 1 — Đo sai số tuyệt đối trên tập hiệu chuẩn ($$n = 9$$ căn nhà tách riêng):**
   Tính $$s_i = \lvert y_i - \hat f(x_i)\rvert$$ rồi sắp xếp tăng dần:
   $$
   0.2,\; 0.5,\; 0.7,\; 0.9,\; 1.1,\; 1.4,\; 1.8,\; 2.0,\; 3.5.
   $$
2. **Bước 2 — Tính chỉ số phân vị hiệu chuẩn hữu hạn mẫu:**
   Công thức Split Conformal chọn phần tử thứ $$k = \lceil (n + 1)(1 - \alpha) \rceil$$ trong dãy đã sắp xếp:
   $$
   k = \lceil (9 + 1)(1 - 0.1) \rceil = \lceil 9 \rceil = 9
   \;\Longrightarrow\;
   \hat q = s_{(9)} = 3.5.
   $$
   (Lưu ý yếu tố $$n+1$$ thay vì $$n$$ chính là mẹo đối xứng hoán vị giúp định lý đúng tuyệt đối ở mọi cỡ mẫu hữu hạn!)
3. **Bước 3 — Phát ra khoảng dự đoán cho căn nhà mới:**
   Nếu mô hình dự đoán căn nhà mới có giá $$\hat f(x_{\text{mới}}) = 20.0$$ tỷ, khoảng dự đoán Conformal là:
   $$
   \bigl[20.0 - 3.5,\; 20.0 + 3.5\bigr] = [16.5,\; 23.5]\text{ tỷ đồng}.
   $$

**Bảo chứng toán học:** Không cần biết mô hình bên trong là hồi quy tuyến tính hay mạng Transformer 100 tỷ tham số, miễn dữ liệu mới cùng phân phối hoán đổi với 9 điểm hiệu chuẩn, xác suất giá thật rơi vào $$[16.5, 23.5]$$ được chứng minh **$$\ge 90\%$$**!

## Video tham khảo

- [A Tutorial on Conformal Prediction](https://www.youtube.com/watch?v=nql000Lu_iE) — Anastasios Nikolas Angelopoulos, tiếng Anh. **Xem trước.** Trình bày split conformal prediction từ điểm không phù hợp trên tập hiệu chỉnh đến bước lấy phân vị, tương ứng chuyên khảo arXiv:2107.07511 trong bài.
- [Holistic Evaluation of Language Models (HELM) - Yifan Mai, Stanford University](https://www.youtube.com/watch?v=fLoYcXLG6ro) — PyTorch, tiếng Anh. Yifan Mai giới thiệu khung đánh giá đa kịch bản HELM, tương ứng góc nhìn thí nghiệm Monte Carlo cho mô hình ngôn ngữ trong bài.
- [11.5 Nested CV for Algorithm Selection (L11 Model Eval. Part 4)](https://www.youtube.com/watch?v=XXFLFWHP9Nc) — Sebastian Raschka, tiếng Anh. Giải thích kiểm định chéo lồng nhau để đánh giá toàn bộ quy trình chọn mô hình, gắn trực tiếp với kết quả của Bates, Hastie và Tibshirani.

## Nguồn

1. A. N. Angelopoulos và S. Bates, “Conformal Prediction: A Gentle Introduction,” *Foundations and Trends in Machine Learning* 16(4), 2023. [DOI](https://doi.org/10.1561/2200000101) · [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
2. T. Cordier và cộng sự, “Flexible and Systematic Uncertainty Estimation with Conformal Prediction via the MAPIE Library,” COPA 2023. [tài liệu](https://mapie.readthedocs.io/)
3. P. Liang và cộng sự, “Holistic Evaluation of Language Models,” *TMLR*, 2023. [OpenReview](https://openreview.net/forum?id=iO4LZibEqW) · [arXiv:2211.09110](https://arxiv.org/abs/2211.09110)
4. W.-L. Chiang và cộng sự, “Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference,” ICML 2024. [PMLR](https://proceedings.mlr.press/v235/chiang24b.html) · [arXiv:2403.04132](https://arxiv.org/abs/2403.04132)
5. S. Bates, T. Hastie và R. Tibshirani, “Cross-Validation: What Does It Estimate and How Well Does It Do It?,” *JASA*, 2023. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11412612/)
