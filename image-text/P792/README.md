# P792–795 · Độ nhạy với đổi vị trí value trong từng sketch

[Thiết kế](plan.md) · [Cạnh gần](results.csv) · [Mọi cặp](results793.csv) · [Đổi nguồn](results794.csv) · [Mốc logit](results795.csv)

Mẫu P767 có 1.000 và 840 sketch chấm độc lập, gallery đủ. Trong top 200 tìm ảnh đúng và sai có từ trội khác nhau và lệch dưới 0,1 log điểm. 387 và 560 truy vấn có cặp như vậy. Báo tỷ lệ từ của ảnh đúng thắng, tính trung bình trong từng sketch rồi giữa các sketch. Đối chiếu từng AP với P785 khớp, công thức thay value và tính lại trực tiếp sai lệch dưới 7e−7. Chỉ chẩn đoán sau chấm, bootstrap lớp 10.000, seed 42.

1. P792. Chênh lệch phản ứng giữa đổi value gần và tráo bảo toàn bán kính đạt 51,10% và 48,01%. Bác giả thuyết về lân cận.
2. P793. Số vùng hiệu dụng không hơn tráo cạnh. Tổng bình phương thay đổi logit đạt 58,40% và 55,48%. Tính một lần mỗi cặp từ còn 54,97% và 53,29%.
3. P794. Giữ hai từ, thay bản vẽ dùng để đo năng lượng bằng toàn bộ bản lớp khác ở hậu kiểm. Lợi thế của bản gốc chỉ 3,60 [−1,79, 9,34] và 3,00 [−2,29, 8,57] điểm phần trăm. Không đủ bằng chứng năng lượng đặc trưng cho bản gốc.
4. P795. Trừ hai lần trung bình thay đổi logit của từ điển cho mọi từ giữ nguyên softmax nhưng đảo 34,09% và 36,87% quyết định so năng lượng. Đổi sang thay đổi của log xác suất cho 57,92% và 53,94%, CI của Ext‑2 chứa 50%. Loại tiêu chí từng từ.

Tái lập số liệu từ tệp NPZ bằng report.py, report793.py, report794.py, report795.py. Không dùng phép đổi nội bộ để cộng thêm điểm.
## P796 · Hiệu logit bất biến khi dịch tâm

[Thiết kế](p796.md) · [Kết quả](results796.csv). Bản đầu dừng ở tổng hợp do khác kiểu số. P796b sửa kiểu trọng số thành float64. Mọi chênh lệch quyết định sau dịch bằng 0, AP từng truy vấn giống P785. Đa số trong 1.176 phép đổi chỉ chọn đúng từ trội của ảnh đúng ở 51,23% [43,07, 59,33] / 45,97% [41,70, 50,88] trên cặp gần điểm, tính trung bình trong mỗi truy vấn rồi trung bình giữa các truy vấn có cặp. Với cặp từ duy nhất đạt 50,82% và 47,15%. Chưa tốt hơn cả hai đối chứng. Loại cách chọn bằng độ nhạy đổi vị trí value. Thử nghiệm chỉ đo sau khi xếp hạng. Tái lập bằng report796.py.
