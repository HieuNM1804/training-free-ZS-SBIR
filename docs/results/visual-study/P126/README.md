# P126 · Tín hiệu khi đổi bản vẽ

**Bác dự đoán chính.** Khi xét lỗi CLIP gốc, hiệu cùng nét trừ đổi nét là −1,466 [−2,067, −1,001] theo tiếp tuyến và −0,439 [−0,822, −0,134] theo dây cung, đơn vị biên cosine × 1.000. Độ lớn chênh lệch so với đổi nguồn trong lớp vượt 0 cho tiếp tuyến nhưng CI95 dây cung là [−0,020, +0,558]. Không thể kết luận cách vẽ chi phối. Dấu âm ở cả 25 lớp P124 không chứng minh hại thông tin instance.

**Hậu kiểm có khóa riêng.** Chọn hướng lỗi từ một bản vẽ bằng thứ hạng CLIP gốc. Với 14.164 truy vấn có ít nhất hai bản vẽ khác cùng nguồn, đo biên A trung bình và phương sai mẫu N trên các bản vẽ khác khi giữ nguyên photo NP. Tính A/√N trong lớp rồi lấy trung bình đều theo lớp. Đây là tỷ số mô tả. Không dùng nhiều sketch để xếp hạng. Tất cả 14.179 truy vấn được chấm riêng. Chỉ thiếu đối chiếu bằng nét vẽ khác cho một truy vấn ở phép đo chính và 15 truy vấn ở hậu kiểm.

|Đại lượng|NP|Qfix|Chênh [CI95]|
|---|---:|---:|---:|
|Biên A|0,11368|0,13266|0,01898 [0,01411, 0,02470]|
|Phương sai N|0,00458|0,00536|0,00079 [0,00043, 0,00121]|
|A/√N|1,961|2,120|0,160 [0,110, 0,208]|

Tỷ số tăng ở 22/25 lớp, phương sai tăng ở 24/25. Kết quả giữ dấu khi đưa V về vector đơn vị. Không gọi đây là bất biến theo cách vẽ. Trên hai GPU, sai số AP dưới 2×10⁻⁷, cosine khớp và từng biên hai đầu khớp P124 trong 10⁻¹⁵. Nhánh `research/visual-redraw` tại `abb8a7cb`, chạy `check.py` và `repeated.py` với các bảng đã lưu. [Kế hoạch](plan.md) · Đo theo lớp (tệp cục bộ) · [CI](decision.json) · Khóa phụ (tệp cục bộ) · Số liệu phụ (tệp cục bộ)
