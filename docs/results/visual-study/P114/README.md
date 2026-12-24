# P114 · Giữ đường vào MLP 11 không vượt đối chứng tráo vị trí

**Loại P01.** Cắt đường cộng trực tiếp phía photo giúp FP, nhưng giữ đúng vị trí cập nhật không thắng tráo vị trí hoặc bỏ hẳn attention. Chưa giải thích được vì sao biên cosine trung bình tăng nhiều mà thứ hạng không tốt hơn. Bước tiếp theo đo tổn thất trên mọi đối thủ đứng trước ảnh đúng.

[Khóa trước](plan.md) · [Quyết định](decision.json) · Nguồn và công thức PaLM (tệp cục bộ) · [Điểm](metrics.csv) · [Theo lớp](classes.csv) · [Chênh lệch](paired.json).

Với x vào block 11, a là cập nhật attention, m gồm LN2 và MLP. Đọc FP từ x + d a + m(x + c a). P, Q, B chỉ photo, sketch, cả hai. P01 có d=0 và c=1. P10direct có d=1 và c=0. P10 là đầu đọc sớm ngay sau block 10. Tất cả dùng một sketch RGB và từng photo RGB độc lập, trả cosine của hai vector. Tráo patch trong trạng thái ẩn chỉ là đối chứng.

| So sánh | Δ toàn bảng [CI95] | Sửa / hỏng | Đúng vào / ra 200 |
|---|---:|---:|---:|
| FP-CLIP | +38.998 [+34.413, +43.853] | 26624417959 / 3169101312 | 1405268 / 440719 |
| Qproj-FP | +1.027 [+0.452, +1.668] | 1033721784 / 719030345 | 153069 / 125305 |
| P01-CLIP | +40.165 [+35.430, +45.106] | 26940873529 / 3155394983 | 1458335 / 456569 |
| P01-FP | +1.167 [+0.557, +1.792] | 1534534859 / 1204372960 | 298730 / 261513 |
| P01-Qproj | +0.141 [-0.357, +0.604] | 1412015699 / 1396545239 | 291389 / 281936 |
| P01-Psham | -0.026 [-0.573, +0.482] | 736110399 / 920954665 | 222299 / 216094 |
| P01-P00 | +0.168 [-0.870, +1.060] | 1164554671 / 1282139739 | 310119 / 298063 |
| P01-Pangle | +2.086 [+1.078, +3.180] | 1977071816 / 1311813344 | 365910 / 306247 |
| Q01-FP | -0.841 [-1.648, -0.125] | 1085037926 / 1480464605 | 178869 / 197169 |
| P01-Q01 | +2.008 [+0.896, +3.204] | 2317315196 / 1591726618 | 406427 / 350910 |
| B00-FP | -0.012 [-1.254, +1.270] | 2192950064 / 2185935952 | 462103 / 468418 |
| B01-FP | +0.185 [-0.747, +1.134] | 1738285579 / 1653041756 | 300075 / 294072 |


## Kiểm tra nguyên nhân và giới hạn

P01 đạt 70,326 mAP toàn bảng và 78,678 ở 200. Psham đạt 70,353 và 78,495. Phần tăng so Qproj chỉ 0,141 điểm. Chỉ dùng các cấu hình này làm đối chứng. Tách riêng 957.698 cặp theo kế hoạch chỉ bao phủ 0,0165 điểm AP ở hạng cũ. B00 tăng biên cosine lớp 0,04676 nhưng thay đổi −0,012 điểm mAP. Trong 35,00% truy vấn, biên tăng trong khi AP giảm. Phép đo (tệp cục bộ) · Khối lượng lỗi (tệp cục bộ) · Ảnh nguồn (tệp cục bộ) · Các đường đi (tệp cục bộ) · Kiểm tra dịch chuyển (tệp cục bộ).

Cả 142 phần trùng bản đầy đủ ở hai T4. Năm cấu hình tham chiếu lặp đúng P113b. Điểm theo ID khớp. B00 đổi hai vị trí đồng điểm trong top 200 khi hoán vị gallery, giữ nguyên thành viên. Sai số phân rã AP tối đa ở phép kiểm khoảng 2,22 × 10⁻¹⁶. Chưa đạt kiểm tra tuyệt đối. [Biên bản](validation.json).

Nhánh research/visual-context-write, bản 04a0bfa1. Từ thư mục gốc trên phiên Kaggle offline sạch, chạy tuần tự test_source.py, test_offset.py, launch.py --start, pull.py --watch, finish.py, geometry.py, offset.py, cell_contrasts.py và spread.py trong experiments/visual_context_write. [Đăng ký bước tiếp](../P115/plan.md).
