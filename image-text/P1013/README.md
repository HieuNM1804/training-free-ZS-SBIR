# P1013 · Một từ duy nhất cho cả truy vấn

Hậu kiểm có nhãn, 1.000 / 840 sketch P930, toàn bộ photo và bản trùng. Đối chiếu [P445](../P445/README.md) và [P785](../P784/README.md). Khác với việc chọn riêng cho từng ảnh sai, mỗi truy vấn chỉ có thể xóa cùng một từ ở toàn gallery, hoặc giữ nguyên. Dùng xác suất float, nhân cộng double rồi ép float trước KD, không chia lại cho tổng sau xóa. Mốc này giới hạn đúng phép xóa đã mô tả.

| Phép thử | Ext-1 | Ext-2 |
|---|---:|---:|
| P376 | 76,23832 | 74,80973 |
| Tích double | 76,23833 | 74,80970 |
| Xóa từ đầu | 73,54034 | 72,47824 |
| Tối ưu theo nhãn trong 32 từ hoặc giữ nguyên | 77,60725 | 78,59712 |
| Cận trên cho toàn bộ từ điển | 79,71122 | 81,33189 |

Với mỗi photo, trừ đóng góp lớn nhất ngoài 32 từ để có cận dưới điểm. Cận trên là điểm không đổi. Cho từng photo sai chạm cận dưới, từng ảnh đúng chạm cận trên, rồi dùng khoảng thứ hạng P1011 và cho phép hòa theo cách có lợi nhất. Lấy max cận này và kết quả chính xác của 33 lựa chọn. Loại theo [kế hoạch](plan.md) vì cận trên Ext-1 mẫu dưới 80, không suy ra cận cho toàn tập. CI 95% của tăng tối đa trong top 32 là [1,045, 1,734] / [2,711, 5,058]. Bootstrap 10.000 lần theo lớp ghép seed 42. [Bảng](effects1013.csv). Kaggle T4 138,87 / 64,19 giây, đỉnh 11,37 / 8,37 GB. Chạy p1013.py sau P931b rồi report1013.py.
