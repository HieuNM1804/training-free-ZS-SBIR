# Đúng lớp hay đúng cá thể?

Bổ sung sau [thử nghiệm hai nửa](PATCH_TRANSFER_RESULTS.md). Với cùng sketch, chọn patch gần nhất theo cosine với ba biểu diễn photo. Gồm FP, patch tốt nhất có nhãn ở A, hoặc patch gần FP photo nhất. Đo AP sketch trên B. Đảo A/B, giữ nguyên mọi thứ khác.

Thử photo gốc, khác nguồn cùng lớp, khác lớp ngẫu nhiên và khác lớp gần bằng điểm FP với photo cùng lớp (lệch ≤0,001). Mỗi sketch so trên cùng tập con. Cận dưới CI95 của đúng lớp trừ khác lớp phải dương trên cả hai split. Báo cả tỷ lệ ghép được và độ nhạy với hòa top 3. Đây là phân tích với đáp án.
