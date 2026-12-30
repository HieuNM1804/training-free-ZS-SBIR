# P1007 · Đổi thứ tự hay độ tập trung xác suất ở tầng cuối text?

P1006 cho thấy bỏ tầng cuối làm mất hơn 11 điểm. Trên từng ảnh, giữ thứ tự của một block và gán dãy xác suất đã sắp của block kia. Cả sketch và photo đều nhận cùng phép biến đổi. Mẫu P930 1.000 / 840, giữ đủ gallery. Đây là đối chứng P993, chưa phải phương pháp.

| Thứ tự | Xác suất | Ext-1 | Ext-2 |
|---|---|---:|---:|
|11|11|64,623|63,617|
|11|12|66,390|65,701|
|12|11|74,447|72,707|
|12|12|76,238|74,810|

Trung bình hai thứ tự can thiệp, đổi thứ tự từ đóng góp 9,836 / 9,100 điểm và thay dãy xác suất 1,779 / 2,093. Hiệu số 8,057 [5,000, 11,437] / 7,007 [1,585, 12,716] vẫn dương sau khi bỏ riêng từng lớp. Tương tác 0,024 / 0,019 có CI chứa 0. Không suy ra hiệu quả của chỉnh temperature hay lỗi riêng của sketch. Tiếp theo tách hai miền để kiểm tra liệu việc cùng đổi thứ tự có mang lợi ích riêng. Đối chứng liên quan [P687](../P687/README.md) thay đổi cách đọc photo.

[Đăng ký](plan.md) · [Bảng](effects1007.csv). Hai góc P1006 khớp từng truy vấn, sai số KD dưới 2e-7. Bootstrap lớp ghép 10.000 seed 42. T4 88,21 / 55,17 giây, đỉnh 3,23 / 2,63 GB. Chạy p1007 sau P1006, rồi report1007.py.
