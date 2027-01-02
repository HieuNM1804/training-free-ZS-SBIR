# Photo có xác nhận đúng patch của từ chung?

[Chọn bằng từ](FP_WORD_PROBE_RESULTS.md) làm mất điểm. Giữ P376 bốn bản, mỗi từ chọn patch sketch theo [FILIP](https://arxiv.org/abs/2111.07783). Lấy hai từ độc lập theo sketch. Trong hai patch tương ứng, photo chọn bằng cosine FP, hòa chia đều. Điểm là kỳ vọng xác suất photo gán cho từ thắng.

So với chọn ngẫu nhiên (đúng P376 bốn bản), chọn thua, tráo 49 vị trí và dùng FP sketch để chọn. Đo khả năng phân biệt ở các cặp đúng sai liền hạng có chênh log điểm ≤0,01 trong top 200. Dừng nếu không vượt P376 bốn bản và tráo ở cả hai split.
