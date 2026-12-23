# Chênh lệch khi đổi miền đối chiếu có theo lớp gây nhầm cố định?

22/12/2026 · `research/matched-rival-shift` · nền `4922e206` · Chỉ chẩn đoán Sketchy Ext‑1, R và fixed-prefix zero-data, ViT-B/32 khóa, GPU Kaggle T4.

[So sánh cân nguồn](role_domainswap.md) đo độ khó trung bình. [Lớp đối thủ](paired_rivals.md) dùng cùng gallery photo. Còn thiếu một phép tách theo từng lớp âm khi chuyển miền trên cùng danh tính, với kiểm tra lặp trên những vật thể đối chiếu rời nhau. Câu hỏi là một thiên lệch chung theo lớp hay khác biệt giữa những bản vẽ chi phối phần thay đổi. [DBNorm](https://aclanthology.org/2023.emnlp-main.652/) xem xét vật thể hay được trả về ở nhiều truy vấn. Không dùng ngân hàng dữ liệu hoặc chuẩn hóa điểm ở đây. Mượn nguyên tắc tích chéo giữa hai phép đo trong [phân tích hình học biểu diễn](https://arxiv.org/abs/2007.02789). Không giả định ảnh độc lập hoàn toàn hay kết quả không chệch trên bộ dữ liệu khác.

## Đại lượng chính

Truy vấn sketch độc lập. Từ điểm gốc, với mỗi miền đối chiếu S hoặc P, phân bổ 1−A cho 24 lớp âm. Nếu ảnh dương p có trọng số w, mỗi ảnh âm n cùng hoặc trên điểm p nhận đóng góp (w/khối lượng dương) nhân trọng số n chia khối lượng tích lũy qua ngưỡng p. Tổng bằng 1−A ngay cả khi điểm bằng nhau. Chỉ đo sau suy luận. Giữ mọi ảnh trong quy trình chính thức. Cân đều theo nguồn như ở phép đo trước.

Gọi vectơ theo lớp âm là L, lấy D=L(P)−L(S). Trừ trung bình 24 lớp âm trong D để loại thay đổi đồng loạt. Tính hai bản D₁, D₂ bằng cách chia ngẫu nhiên 100 vật thể mỗi lớp thành hai nửa, cả hai miền chia giống nhau, mỗi nguồn chỉ ở một bên. Bỏ đóng góp cùng nguồn truy vấn bằng trọng số 0. Seed 42 chính và 43 kiểm tra. Mọi sketch truy vấn đều được dùng trên cả hai nửa.

Tính K là trung bình tích D₁ᵀD₂ theo bản vẽ, cân đều bản vẽ trong nguồn, 100 nguồn trong lớp, 25 lớp. Tính T bằng cách lấy trung bình bản vẽ trong từng nguồn trước khi nhân, và C khi lấy trung bình nguồn trong lớp trước khi nhân. Ba hạng C, T−C, K−T đo phần lặp chung theo lớp truy vấn, khác biệt giữa nguồn trong lớp và khác biệt giữa các bản vẽ cùng nguồn. Có thể có hạng âm. Kiểm tra cộng lại, kiểm tra tích chéo với các nguồn khác nhau cùng lớp để phát hiện ảnh hưởng của số mẫu. Lặp trên L(S), L(P) và thay đổi chưa trừ trung bình. Xét thêm sự đồng hướng giữa L(S) và L(P) khi đổi nửa đối chiếu. Không coi tỷ số của các hạng là điểm mAP có thể phục hồi.

Phép thử chính ở R. Chỉ kết luận phần riêng từng bản vẽ trội hơn toàn bộ phần chung trong nguồn khi K−2T có CI95 dương. Nếu C trội hơn phần còn lại qua 2C−K và lặp lại ở fixed-prefix, ưu tiên xem xét sai lệch chung theo lớp. Nếu không, chỉ báo cấu trúc hỗn hợp. Bootstrap ghép 25 cụm lớp 5.000 lần seed 42, giữ danh tính đối chiếu cố định. Báo cả mức đổi trung bình thứ hạng để tránh ngộ nhận sự biến thiên là thiệt hại. So khớp A trên đủ danh tính với kết quả trước. Không thay mô hình hoặc chọn tham số từ các lớp riêng lẻ.
