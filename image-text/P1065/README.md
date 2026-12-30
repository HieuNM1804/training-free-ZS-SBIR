# P1065 · Có nên gỡ hướng thay đổi prompt theo từng cặp từ?

**Loại.** Kết quả pilot Sketchy trên Kaggle qua `research.ipynb`, 12 sketch mỗi lớp, toàn bộ gallery. Hai split đều là tập phát triển. Xem [giả thuyết](plan.md) và [bảng](effects.csv).

| Cùng mẫu | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| Z | 73,438 | 77,830 |
| P376 | 75,185 | 80,057 |
| Trừ hai hướng riêng của hai từ | 74,793 | 78,425 |
| Tráo hướng | 75,397 | 79,713 |
| Chỉ thay thứ tự từ | 74,969 | 79,001 |
| Chỉ thay dãy xác suất | 75,017 | 79,468 |

Chênh lệch với P376 là −0,392 [−1,166, 0,294] và −1,633 [−3,036, −0,422]. Trên Ext‑2, ghép đúng cặp hướng còn kém tráo 1,288 điểm. Không có bằng chứng hướng đổi prompt là nhiễu cần loại. Cấu hình tham chiếu 80,057 ở đây chỉ là pilot, toàn tập P376 đạt 75,322.

Các bước kiểm tra số học và độc lập truy vấn đều qua. Có đồng điểm sau ánh xạ KD khi đảo gallery. Trong các lần kiểm tra có đổi hạng, sai khác score tối đa 1,87 × 10⁻⁹, biến động metric tối đa 0,0372 điểm. Xem [kiểm tra](rank_audit.csv). P376 so với AP lưu ở P1052 lệch tối đa 0,00536 / 0,00684 điểm, không khớp tuyệt đối. 25 cấu hình ảnh khớp V114. Chạy `python report.py ph1065a` và `python rank_check.py` với P865, P1052 và V114, V125 như P1064.
