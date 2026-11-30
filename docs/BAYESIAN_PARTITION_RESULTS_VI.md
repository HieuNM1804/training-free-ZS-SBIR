# Adaptation Bayes suy biến về một nhóm: có nguyên nhân đại số

Đối chứng novelty thấp trên cây FINCH cố định, không phải bản tái lập toàn bộ Bayesian Hierarchical Clustering. Tất cả sáu miền của ba benchmark chọn một nhóm duy nhất với cả quan sát semantic thật lẫn hoán vị. Vì native semantic phá hòa, mAP bằng baseline: **74,054 / 74,645 / 72,019** trên các pilot768. Không có tăng điểm.

Nguyên nhân không cần giải thích bằng một sweep prior. Với concentration của Dirichlet và DP đều bằng1, số từ W và a=1/W, trọng số dừng tại một node có N ảnh là

`w(n) = Gamma(N) L(n) = (1/N) product_w (a)_{n_w}`,

trong đó `(a)_k` là rising factorial. Khi gộp các con có số ảnh N_i, tỷ số trọng số parent so với tích trọng số các con là

`(product_i N_i / sum_i N_i) * product_w [(a)_{sum_i n_iw} / product_i (a)_{n_iw}]`.

Mỗi thừa số từ vựng không nhỏ hơn1 vì `(a)_{u+v} >= (a)_u (a)_v` với số đếm không âm và a>0. Các lá FINCH có ít nhất2 ảnh, đã kiểm tra trên toàn bộ sáu miền. Với ít nhất2 con và mỗi N_i>=2, `product_i N_i >= sum_i N_i`. Do đó gộp luôn không kém tách. Áp dụng quy nạp lên cây cho thấy root là nghiệm MAP; code chọn dừng khi hòa. Đây là suy biến của mô hình quan sát một categorical event mỗi ảnh cùng prior và leaf restriction đã chọn, không phải kết luận chống lại Bayesian clustering nói chung.

Kiểm chứng trên Kaggle offline: liệt kê cả5 cuts của fixture cho evidence và MAP đúng chính xác; Dirichlet integral khớp tích predictive probabilities. Baseline và FINCH level0 khớp archive trước; AP/precision từng hàng khớp evaluator gốc trong2e-6. Hash nguồn và minimum leaf sizes được xác minh. Không gradient/training hay cập nhật CLIP.

Dừng adaptation này; không đổi prior chỉ để đạt điểm. Một mô hình mới phải có quan sát hoặc cấu trúc xác suất phù hợp hơn và lập luận độc lập trước khi chạy lại.

[Protocol](BAYESIAN_PARTITION_PROTOCOL.md) · [Kiểm chứng](results/bayesian-partition/remote-snapshot/verification.json). SHA-256 archive: `bb97564df9902c8c70a00f39299eeb28d58d1a41d0f7eea02fae680a1da1bc19`.
