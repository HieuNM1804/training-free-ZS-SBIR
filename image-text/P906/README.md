# P906–907 · Vì sao P902 cải thiện ở cuối bảng?

[Thiết kế](plan.md) · [Đối chứng](p906.py) · [Chấm điểm](p907.py) · [Bảng](effects.csv). Hậu kiểm trên mẫu P871 với 1.000 / 840 sketch, toàn gallery. Cố định N49 của sketch, đổi thứ tự từ và dãy xác suất đã sắp xếp giữa F49 và P902 ở từng photo. Lấy trung bình hai thứ tự can thiệp. Giữ nguyên mẫu số toàn gallery khi phân rã AP. Ghép cụm lớp 10.000 lần seed 42. Điểm cặp ở hai đầu khớp P903, AP khớp P905.

Phần AP sau 200 do dãy xác suất là +0,291 / +0,200 điểm, do đổi thứ tự từ là +0,330 / +0,352. Hiệu hai phần −0,039 [−0,261, +0,178] / −0,152 [−0,576, +0,183]. Không đủ bằng chứng cho dự đoán dãy xác suất đóng vai trò lớn hơn. Các CI của từng phần trên AP@200 đều chứa 0. Giữ quyết định loại P902.
