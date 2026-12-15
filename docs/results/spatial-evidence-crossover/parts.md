# Điều gì tạo ra lợi thế khi bỏ hướng từ?

Phép chiếu [ở lần thử trước](rank.md) cho phép mỗi cặp có hướng khớp tối đa trong không gian ba chiều của photo. Tự do này cũng có thể làm tăng mức khớp tình cờ. Ta kiểm tra vai trò của ba hướng, từng vị trí và bố cục quanh tâm. Tất cả là chẩn đoán xếp hạng ảnh mẫu trên toàn bộ hai split. Chưa đưa điểm lớp vào phép thử này.

## Phép chiếu

Với một photo, dựng B theo [phân rã thông điệp patch cuối](../word-spatial-agreement/README.md) bằng QR theo thứ tự độ lớn, hình chiếu lên hướng hiệu, hình chiếu lên hướng tổng của hai đầu mút. Hai hướng sau được tính từ phần đóng góp sau khi trừ phân bổ theo độ lớn. Mỗi cột có trung bình bằng 0. Đặt P = BBᵀ và E = sᵀPs = ‖Bᵀs‖². Dùng s là map 49 giá trị tương phản sketch đã trừ trung bình và chuẩn hóa. E bằng tỷ phần năng lượng chiếu lên ba hướng photo. Thay đổi cơ sở trực chuẩn trong không gian này giữ nguyên E. Cách so một điểm với không gian con đã có tiền lệ, chẳng hạn [truy hồi 3D từ sketch](https://www.sciencedirect.com/science/article/pii/S0031320319302845). Câu hỏi ở đây là vì sao ba bản đồ của **một photo** trích từ cùng một thông điệp thị giác lại khớp với tín hiệu thô trên sketch.

## Tách vị trí riêng, quan hệ và phần đối xứng quanh tâm

Đặt n = 49, H = I − 11ᵀ/n, k = tr(P) = 3 và dᵢ = Pᵢᵢ − k/n. Ta có

```text
P = kH/(n−1) + n H diag(d) H/(n−2) + K
E = k/(n−1) + n Σᵢ dᵢ sᵢ²/(n−2) + sᵀKs
```

Mọi hạng ma trận đều có tổng mỗi hàng bằng 0. Vì Σ dᵢ = 0, đường chéo của H diag(d) H là (n−2)d/n. Do đó K có đường chéo bằng 0. Hạng giữa chỉ còn tổng theo từng vị trí. Hạng cuối chỉ gồm tích ở hai vị trí khác nhau. Hạng đầu là kỳ vọng khi gán các giá trị s cho các vị trí đồng đều không hoàn lại, vì kỳ vọng ssᵀ trong phép gán này là H/(n−1). Công thức tách này cần s đơn vị có trung bình 0.

Xét riêng các vị trí có cùng bán kính tới tâm, tạo thành 10 nhóm. Dự đoán R = tr(P M), trong đó M là kỳ vọng ssᵀ khi giữ nguyên tập giá trị tại mỗi bán kính. Nếu tổng và tổng bình phương của m vị trí trong nhóm là a và b, đường chéo trong nhóm có giá trị b/m, các phần tử ngoài đường chéo có giá trị (a²−b)/(m(m−1)) khi m > 1. Giữa hai nhóm dùng tích trung bình. Không sinh thêm ảnh hay lượt chạy CLIP. Đây là biến thể của [đối chứng bố cục quanh tâm](../radial-structure-bias/README.md) áp dụng trực tiếp lên năng lượng chiếu.

## Đối chứng trên toàn gallery

Điểm thắng là phần trăm, trúng là số lượt tìm được ảnh mẫu trong top 10. Mỗi ô Ext-1 / Ext-2. Cột thứ nhất chỉ xét 99 ảnh nguồn khác cùng lớp. Cột thứ hai xét mọi photo khác cùng lớp. Xếp hạng dùng trung bình khi hòa và lấy hạng dưới 11.

| Điểm | Thắng nguồn | Thắng cùng lớp | Trúng |
|---|---:|---:|---:|
| E | 70,661 / 69,706 | 69,755 / 67,749 | 253 / 234 |
| Chỉ độ lớn | 67,793 / 67,940 | 64,552 / 63,577 | 195 / 218 |
| Hai cột QR đầu | 69,979 / 69,669 | 69,060 / 67,337 | 232 / 240 |
| Hai cột sau | 57,090 / 55,545 | 59,655 / 57,909 | 83 / 68 |
| Đổi bên tạo B và s | 57,656 / 58,574 | 53,916 / 55,183 | 162 / 238 |
| Cosine tương phản hai ảnh | 61,965 / 63,064 | 64,492 / 65,084 | 363 / 403 |
| Hạng từng vị trí | 62,553 / 63,537 | 60,712 / 61,576 | 57 / 80 |
| Hạng tương tác K | 69,743 / 68,061 | 69,123 / 66,282 | 208 / 174 |
| Kỳ vọng theo bán kính R | 55,714 / 56,364 | 53,021 / 51,823 | 13 / 14 |
| E − R | 70,677 / 69,642 | 71,032 / 69,850 | 266 / 267 |
| Tráo vị trí s, seed 42 | 50,210 / 50,798 | 48,102 / 47,878 | 14 / 11 |

**Dự đoán 1 đạt trên tiêu chí đã chọn.** E hơn cột độ lớn 2,868 [1,652, 4,231] / 1,765 [0,443, 3,171] điểm phần trăm thắng nguồn. Hơn cosine tương phản 8,695 / 6,642 và hơn đổi vai 13,004 / 11,132 điểm. Riêng cột QR cuối chỉ thêm 0,681 [0,240, 1,149] / 0,037 [−0,532, 0,637]. Độ lớn là thành phần quan trọng trong thứ tự QR đã chọn. Cosine tương phản trúng nhiều hơn ở đầu danh sách.

**Dự đoán 2 đạt.** Hạng tương tác hơn hạng từng vị trí 7,190 [5,888, 8,471] / 4,524 [2,778, 6,241] điểm phần trăm. Vì chỉ đo quan hệ thống kê theo vị trí, chưa thể gọi đây là hiểu hình dạng hay nhận ra bộ phận.

**Dự đoán 3 đạt.** Trừ trung bình theo từng hàng điểm trước, rồi chia tổng bình phương của phần trung bình theo các truy vấn được lặp lại cho mọi hàng cho tổng bình phương ban đầu sau trừ trung bình hàng. Tỷ lệ này giảm từ 25,06% / 26,85% xuống 3,70% / 4,77% khi chuyển từ E sang E − R. Vẫn giữ 100,08% / 99,67% lợi thế trên 50% khi so 99 ảnh nguồn. E trừ (E − R) về tỷ lệ thắng là −0,017 [−0,468, 0,425] / +0,064 [−0,410, 0,533]. Các trung bình của toàn gallery và tập query chỉ dùng để báo cáo.

**Hạn chế.** [Quan hệ đầu vào sketch với block 8 photo](../relation-origin/README.md) đạt 74,613% / 73,831% thắng cùng lớp, trúng 676 / 769. E kém 4,858 / 6,082 điểm phần trăm, thêm 143 / 108 lượt trúng nhưng mất 566 / 643. E − R vẫn thấp hơn 3,581 / 3,981 điểm phần trăm. Phép chiếu khớp nguồn tốt hơn một hướng từ riêng lẻ, song chưa phải cách nhận dạng nguồn tốt nhất.

## Tái lập

Lần đầu `1795c99c` dừng ở kiểm tra chuẩn trước khi chấm. Mỗi split có một photo có vector tương phản sau trừ trung bình bằng 0. Đã giữ tất cả hàng. Ở `f3139eca`, kiểm tra s đơn vị trên sketch, cho phép photo có tương phản bằng 0. Khi dùng đối chứng đảo miền hoặc cosine, photo đó cho đáp ứng bằng 0. Các phép đọc B vẫn sử dụng chính photo này. Mọi ma trận B đều có hạng 3, bao gồm trường hợp này. Không đổi giả thuyết hay bộ ảnh.

[Mã phân rã](../../../tf_sbir/spatial_projection_parts.py) · [Thiết kế](../../../experiments/spatial_evidence_crossover/parts.py) · [Ext-1](results/parts-sketchy_1.json) · [Ext-2](results/parts-sketchy_2.json). Khoảng 95% theo lớp, thăm dò như [báo cáo chính](README.md).

```text
python -m experiments.spatial_evidence_crossover.verify_parts
```
