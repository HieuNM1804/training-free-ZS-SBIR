# P868 · Giữ quan hệ giữa các từ có đủ không?

[Thiết kế](plan.md) · [Điểm theo seed và CI](scores.csv) · [Hình học](geometry.csv) · [Xác minh](manifest.json). Mẫu 1.000 / 840 sketch, gallery đầy đủ. Mọi hàng cùng N49 ở sketch và F49 ở photo. Chiếu tuyến tính dùng tích vô hướng, không chuẩn hóa L2 đầu ra, chia cho hằng số phổ chung. Các hàng ngẫu nhiên báo mAP trung bình ba seed, không gộp dự đoán. Câu drawing cả hai bên, hai từ điển chấm riêng.

|Phép đo|601, Ext‑1 / Ext‑2|32.875, Ext‑1 / Ext‑2|
|---|---:|---:|
|Cosine trực tiếp cùng bộ đọc|54,56 / 58,86|54,56 / 58,86|
|Chiếu tuyến tính|5,34 / 6,57|4,95 / 6,38|
|Chiếu sau khi trừ tâm text|54,58 / 56,35|38,03 / 52,85|
|Text thật, softmax β90|74,12 / 69,11|76,24 / 74,81|
|Xoay trực giao chung|12,01 / 13,16|16,91 / 17,03|
|Ngẫu nhiên giữ trung bình và covariance|27,29 / 31,00|22,85 / 26,95|
|Chuẩn hóa lại từng hàng ngẫu nhiên|37,76 / 39,92|48,21 / 56,11|

Xoay chung bảo toàn tích vô hướng giữa từ, phá căn chỉnh với encoder ảnh. Đối chứng covariance giữ moment trước khi đổi sang float32, cho phép chuẩn hàng khác nhau. Chuẩn hóa lại phá bảo toàn moment. Các CI ghép lớp 10.000 lượt seed 42 trong bảng điểm chỉ phản ánh biến thiên lớp, không bao quát mọi phép quay. Sai khác mAP của baseline so P867 dưới 0,00012 điểm. KD khớp trong 1,8×10⁻⁷ trên các hàng kiểm tra. Không quy toàn bộ hiệu ứng cho nghĩa từ. Các đối chứng có thể thay đổi entropy và các cực trị logit theo ảnh.
