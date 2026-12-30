# P1008 · Tầng cuối đổi từ ở phía nào?

Thử xem mức tăng khi đổi thứ tự từ có cần cả hai bên đổi cùng lúc. Trên mỗi ảnh giữ dãy xác suất đã sắp của tầng 12. Chỉ thay thứ tự từ trong từng miền. Hai mẫu 1.000 / 840, đủ gallery. Cột ghi thứ tự sketch và photo.

| Split | 11,11 | 12,11 | 11,12 | 12,12 | Tương tác và CI 95% |
|---|---:|---:|---:|---:|---:|
| Ext-1 | 66,390 | 70,913 | 72,055 | 76,238 | −0,340 [−1,521, 1,026] |
| Ext-2 | 65,701 | 70,879 | 69,433 | 74,810 | +0,198 [−2,269, 3,159] |

Đổi chỉ sketch tăng 4,523 / 5,178. Đổi chỉ photo tăng 5,665 / 3,733. Tương tác trừ nửa tăng chung là −5,264 [−7,479, −3,237] / −4,357 [−6,657, −1,957]. Loại giả thuyết cần phối hợp chiếm đa số. Chưa thể kết luận hai miền độc lập trên mỗi truy vấn hoặc bên nào gây lỗi nhiều hơn ở P376. Tầng 12 ở cả hai phía là mốc P376. Dừng nhánh này.

[Đăng ký](plan.md) · [Bảng](effects1008.csv). Bootstrap ghép cụm lớp 10.000 seed 42. P1007 khớp từng sketch ở cả hai góc. Kiểm KD sai khác dưới 2e-7. T4 85,62 / 54,93 giây, đỉnh 3,23 / 2,63 GB. Chạy p1008 sau P1007 rồi report1008.py.
