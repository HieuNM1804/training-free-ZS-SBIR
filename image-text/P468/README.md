# P468 · Tách bốn vùng con trong conv1

**Loại.** Thử trên 1.000 / 840 sketch, 40 mỗi lớp, seed 42. DD cùng 17.100 / 12.552 photo, từ điển, dot và KD. Không dùng kết quả này làm điểm toàn tập. Mã dùng cùng vị trí cha cho bốn vùng con. PI ở đây là kernel PI với toán tử giảm cỡ trung bình, không phải tái hiện đầy đủ huấn luyện FlexiViT.

|Phép thử|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Lặp nguyên token và bù khối lượng CLS|76,423|74,508|
|PI có bù|44,670|47,858|
|Giữ trung bình trước LN, không bù|61,759|61,020|
|Giữ trung bình trước LN, có bù|64,342|62,084|
|Δ so DD và CI 95% ghép lớp|−12,08 [−16,16, −7,96]|−12,42 [−18,45, −6,48]|

Sai số trung bình token trước LN nhỏ hơn 4×10⁻⁶. Ngay sau LN, chênh tương đối trung vị là 9,60% / 8,92%. Lặp nguyên token không đổi bất kỳ hit@32 nào và sai khác AP tuyệt đối trung bình dưới 0,00011 điểm. Tách có giữ trung bình hơn PI 19,67 / 14,23 điểm nhưng vẫn thua xa DD. Chưa biết mức mất do LN hay các block sau.

Hậu kiểm. Cứu 8 / 5 tên từ sau vị trí 512, AP tăng ở 8 / 4 ca này. Tất cả ca mới vào 32 đóng góp +0,93 / +0,80 mAP, 189 / 119 ca rơi khỏi 32 gây −8,66 / −6,27. Nhóm giữ trạng thái trúng hoặc trượt gây −4,35 / −6,95. Ba đóng góp cộng thành mức giảm toàn mẫu. Đây là phân nhóm theo kết quả sau can thiệp, không chứng minh nhân quả của tên lớp. [Chi tiết](breakdown.csv).

Dùng P308, P350, P351 như P457, PYTHONPATH trỏ đến .review. Chạy `python -B start.py refine468a` trên thư mục đích chưa tồn tại rồi `python -B fetch.py`, `python -B report.py`, `python -B breakdown.py`. [Khóa](locked.json), [điểm](scores.csv), [sai số](checks.json).
