# Kiểm soát khoảng cách tới nét và FP

[Thiết kế hậu kiểm](ENCLOSURE_CHECK.md) · [Mã](patchstudy/enclosure_check.py) · [Ext-1](patchstudy/enclosure_check_1.json) · [Ext-2](patchstudy/enclosure_check_2.json)

Giữ hai ô trắng cùng khoảng cách tới tâm của cùng sketch, mức bao quanh chênh ít nhất 0,1. Hàng ghi xác suất ô kín hơn cho AP cao hơn, tính trung bình theo sketch, hòa nửa điểm. Hàng đầu dùng điều kiện chặt hơn so với [phép phân tích ban đầu](ENCLOSURE_RESULTS.md).

| Điều kiện bổ sung | Cặp 1 / 2 | Ext-1 (%) | Ext-2 (%) |
|---|---:|---:|---:|
| Không | 1.759 / 1.653 | 83,28 [80,02, 86,68] | 83,72 [72,96, 90,58] |
| Khoảng cách trung bình tới nét chênh tối đa 4 pixel | 269 / 286 | 76,41 [66,59, 86,22] | 84,43 [67,75, 91,67] |
| Ô kín hơn cũng xa nét hơn | 225 / 296 | 64,75 [56,54, 75,06] | 78,55 [56,45, 88,21] |
| Cosine với FP chênh tối đa 0,02 | 38 / 33 | 48,15 [30,00, 64,34] | 48,44 [28,13, 71,15] |
| Cả hai giới hạn khoảng cách và cosine | 15 / 12 | 46,67 [23,08, 76,92] | 58,33 [30,77, 84,62] |

Trong kiểm tra khoảng cách tối đa 4 pixel có 207 và 228 sketch. Chọn ô gần FP hơn cho 83,82% và 84,28% trên đúng các cặp đó. Cả hai khoảng so với FP gần hòa đều rộng vì rất ít cặp. Kết quả phù hợp với khả năng FP đã phản ánh phần lớn tín hiệu hình học này. Không thể suy ra quan hệ nhân quả hoặc kết luận hiệu ứng riêng bằng 0.

Có 2.035 và 1.639 sketch chứa một ô trắng với độ kín trên 0,1. Trong 1.345 và 1.291 sketch có ô trắng thắng mọi ô có nét, chỉ 200 và 161 trường hợp có vị trí trắng tối ưu đạt điều kiện trên. Dù độ kín tương quan tốt với AP của một cặp, dùng nó để lọc sẽ bỏ phần lớn các ô trắng thắng. Dừng cách chọn patch dựa vào độ kín.

### Mức thay đổi khi tô sketch, tính theo diện tích

| Độ kín trung bình | Số sketch 1 / 2 | Trực tiếp 1 / 2 | Mở rộng 1 / 2 |
|---|---:|---:|---:|
| Dưới 5% | 5.653 / 5.782 | −1,40 / +2,91 | +0,27 / +3,92 |
| Từ 5% đến dưới 15% | 6.517 / 5.185 | −1,23 / +1,44 | +0,52 / +2,37 |
| Từ 15% đến dưới 30% | 1.875 / 1.536 | −1,08 / −2,59 | +0,93 / −0,37 |
| Từ 30% | 134 / 191 | +0,01 / −2,18 | +1,41 / −1,55 |

Mọi khoảng của các chênh lệch trong bảng này đều chứa 0. Không dùng ngưỡng diện tích để thay đổi phương pháp. Hậu kiểm quan sát trên hai split phát triển, bootstrap ghép theo lớp 10.000 lượt seed 42, chưa hiệu chỉnh đa so sánh.

Giao thức 3600eb67, mã 11a99ddf, nhánh research/sketch-enclosure. Colab A100-SXM4-40GB qua training-free.ipynb. Sau các bước tái lập ở [báo cáo chính](ENCLOSURE_RESULTS.md) chạy python -Bu "$code/enclosure_check.py". 10 luồng đọc RGB, kiểm tra hàm băm đầu vào và xếp hạng với lô 512 truy vấn độc lập.
