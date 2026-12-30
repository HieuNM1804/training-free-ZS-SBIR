# P945 · Kiểm tra bố cục chung

Với cùng số patch chồng lấn, mức tăng tương quan trên phần lưới giữ lại gần như giống hệt ở ảnh đúng và ảnh sai kẹp theo log điểm P376. Chênh giữa đúng và sai +0,00030 [−0,00589, 0,00622] / +0,00003 [−0,00679, 0,00795]. Khi trừ mức tăng của sketch lớp khác tự chọn vị trí trên cùng photo, còn +0,00037 / −0,00183. Loại. Không suy ra mọi đối sánh quan hệ đều thất bại.

P945 ban đầu dừng do sai khác ở 1/6000 và 2/2883 cặp. Chênh điểm chọn vị trí tối đa 6,61 × 10⁻⁹ trong ba trường hợp. P945b giữ nguyên độ dịch do P943 chọn cho đối chiếu đó, sai số tái tạo tối đa 2,99 × 10⁻⁷. Kiểm tra cùng diện tích vẫn tự chọn lại theo nhóm. Chỉ hậu kiểm trên 1.000/476 bộ ba P376 và 1.000/485 bộ ba DD. Bootstrap ghép lớp 10.000 seed 42. [Kế hoạch](plan.md) · [Bảng](effects945.csv).

## P946 · Đối chứng bằng ảnh nguồn

Tính điểm tất cả ảnh trước khi lấy quan hệ nguồn. Xác định đủ nguồn cho 1.000 / 840 truy vấn. Tỷ lệ ảnh nguồn thắng photo cùng lớp 50,93% [48,82, 52,97] / 53,51% [49,99, 57,00]. Giữ nguyên vị trí đạt 52,88 / 56,97%. Với photo cùng lớp khác nguồn so với khác lớp, mức tăng so với giữ nguyên vị trí là +0,16 / −0,09 điểm phần trăm. Loại giả thuyết. Đây là xác suất thắng theo cặp, không phải mAP. Hai T4, tương ứng 12,61 / 8,40 ms mỗi sketch từ đặc trưng có sẵn. Dựng chỉ mục và xác thực cache 18,79 / 14,16 giây. [Kế hoạch](plan946.md) · [Bảng](effects946.csv) · [Lớp](classes946.csv). Chạy lại `python transfer.py abd630 p946 launch`, `python fetch.py p946`, `python report946.py` sau P930 trên phiên Kaggle mới có cache.
