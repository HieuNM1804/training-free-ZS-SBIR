# P485 · Độ khớp giữa trọng số attention và nội dung được đọc

Với mỗi head và mỗi từ, hạng attention của P484 là tích giữa chuẩn attention trừ đều, chuẩn value chiếu lên từ rồi trừ tâm theo patch, cosine hai vector đó và hệ số chuẩn hóa đầu ra. Dùng Shapley chính xác cho bốn thừa số trên các cặp cùng nguồn P482. Kế thừa ý tưởng phân rã của P181. Đơn vị là logit, không chấm mAP.

|Chênh lệch biên do attention|Ext-1|Ext-2|
|---|---:|---:|
|Tổng|0,4685|0,4003|
|Cosine, CI 95%|0,3998 [0,3670, 0,4353]|0,3393 [0,3021, 0,3821]|
|Tỷ trọng cosine|85,33%|84,77%|
|Độ tập trung attention|1,50%|−1,46%|
|Độ phân tán value|16,82%|22,22%|
|Chuẩn hóa đầu ra|−3,66%|−5,53%|

Chỉ riêng nhóm chênh AP ≥10 điểm, cosine còn 80,11% / 76,30%. Đây là phân rã đại số trên 836 / 959 neo có chọn theo nhãn, chưa định vị nguyên nhân. Sai số tái tạo P484 tối đa 1,52×10⁻⁶. CI theo lớp neo, 10.000 lượt seed 42, cố định đối tác. Dùng P484 và P482, chạy start.py parts485a rồi run.py launch, run.py check và report.py. [Bảng](parts.csv).
