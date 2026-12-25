# P172 · Lợi thế nhận đúng nguồn của P171 không rõ khi ghép hai chiều

**Loại P171.** Đây là phân tích sau thí nghiệm trên Ext‑1, không phải mAP hay đánh giá độc lập. Dùng đúng 2.500 chỉ số của P162, một sketch cho mỗi ảnh nguồn, 100 nguồn mỗi lớp. Xét 123.750 cặp khác nguồn cùng lớp. So hai cách ghép hai sketch với hai photo, chọn đường chéo nếu m = (sᵢᵢ + sⱼⱼ − sᵢⱼ − sⱼᵢ)/2 dương. Hòa tính nửa. Mọi thiên lệch cộng theo hàng hoặc cột đều triệt tiêu. Mốc so sánh biên là trung bình điểm của 2.400 ảnh khác lớp theo từng sketch. P171 giữ đủ gallery kể cả ảnh trùng.

|Đọc ảnh|Ghép đúng (%)|Chênh so FP (điểm phần trăm), CI95|
|---|---:|---:|
|CLIP|71,400|−0,019 [−1,229, 1,130]|
|FP|71,418|0|
|Psham|72,379|+0,961 [0,301, 1,577]|
|P171 hai phía|71,551|+0,133 [−0,375, 0,632]|

Biên ghép tăng 0,000937 [0,000303, 0,001570] nhưng chưa có bằng chứng tăng tỷ lệ ghép đúng. H1–H3 không đạt. Biên nguồn so với khác lớp thay đổi −0,001626 [−0,003821, 0,000761] và biên cùng lớp khác nguồn thay đổi −0,002563 [−0,004950, 0,000072]. H4 đạt danh nghĩa. Trong các cặp có biên tăng, giảm điểm ghép chéo tương đối đóng góp 0,006622 và tăng điểm đúng nguồn đóng góp 0,001653, chênh 0,004970 [0,000146, 0,009440]. Chọn theo biên tăng không đồng nghĩa sửa thứ tự. Chưa hiệu chỉnh bốn phép thử, chưa suy ra nguyên nhân.

Bootstrap ghép 25 lớp 10.000 lần, seed 42. Lần đầu dừng do biến trùng tên encoder. Lần sau sửa tên và cố định tham chiếu, giữ nguyên giả thuyết. So P162, FP và Psham trùng tỷ lệ, CLIP lệch tương đương 1/123.750 cặp. Từ gốc workspace chạy check.py với agg.npz và các khóa. [Kế hoạch](plan.md) · [Số liệu](decision.json) · [Nguồn](source.json).
