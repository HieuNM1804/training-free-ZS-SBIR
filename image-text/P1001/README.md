# P1001 · Đổi đầu đọc photo có cải thiện AP trên toàn gallery?

**Loại.** Giữ sketch N49 và cùng 32.875 từ, chuyển photo từ F49 sang đầu ra gốc. Trên 1.000 / 840 sketch, đủ 17.100 / 12.552 ảnh, AP trung bình 75,452 / 72,970 so với P376 76,238 / 74,810. Chênh −0,786 [−2,231, 0,674] / −1,839 [−4,305, 0,451]. Cả hai khoảng tin cậy đều chứa 0. DD cùng mẫu từ P968 đạt 76,423 / 74,508. Trên Ext‑2, 11 sketch chuyển từ không có hit sang có hit, 16 theo chiều ngược lại. Số hạng thay đổi hạng các ảnh đúng chung là −3,416 / −5,362 điểm. Đây là hiệu ròng, không phải tổng số cặp sửa hay phá.

Hậu kiểm từ cache, nhãn sau khi chốt điểm. T4 41,50 / 22,66 giây, chưa tính trích xuất đặc trưng. AP ba đối chứng khớp P961 trong 1,70e−7. Bootstrap ghép theo lớp 10.000 lượt seed 42. Chạy p1001 sau P961 và report1001.py sau P968. [Kế hoạch](plan.md) · [Bảng](effects1001.csv).
