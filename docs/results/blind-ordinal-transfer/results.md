# Dự báo đúng nhiều cặp từ hơn nhưng ảnh đúng vẫn có thể tụt hạng

Chấm toàn bộ 14.179 sketch trên 17.100 ảnh ở Ext-1 và 12.694 sketch trên 12.552 ảnh ở Ext-2. Seed 42, frozen OpenAI CLIP ViT-B/32, 601 từ Open Images và evaluator KD-SBIR. Các lần đọc patch chỉ cần ở giai đoạn lập chỉ mục. Không sử dụng sketch khác khi xếp hạng.

## Giữ nguyên bảy xác suất và đổi thứ tự tên

| Phép đo trên bảy tên đứng sau từ đầu | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | Đúng thứ tự cặp, Ext-1 / Ext-2 |
|---|---:|---:|---:|
| Semantic | 75,34 / 77,10 | 72,67 / 71,10 | 61,20 / 58,44 |
| Dự báo qua hai phần ảnh và che hướng của từ | 74,28 / 76,21 | 72,20 / 70,19 | 71,31 / 73,00 |
| Bỏ điều kiện che | 74,60 / 76,37 | 72,47 / 70,58 | 71,85 / 72,61 |
| Che hướng ngẫu nhiên cùng hình học | 74,64 / 76,44 | 72,46 / 70,60 | 71,91 / 72,57 |
| Tráo ảnh giữa hai phần | 72,61 / 74,53 | 70,65 / 69,10 | 64,35 / 63,40 |
| Dùng trực tiếp prompt photo trên sketch | 75,01 / 76,75 | 72,45 / 70,85 | 63,67 / 60,04 |

Đúng thứ tự cặp là tỷ lệ đồng ý với thứ tự của bảy từ trên vector trung bình các vật thể nguồn **khác** cùng lớp. Trung bình trên 21 cặp, mỗi cặp có cùng trọng số. Điều kiện che tăng tỷ lệ này khoảng 10,12 và 14,56 điểm so với Semantic. Trong khi đó, mAP giảm 1,06 [−1,92, −0,33] và 0,48 [−1,57, +0,68] điểm nếu ghi chênh lệch theo chiều có che trừ Semantic. Sai số lớn nhất khi cộng một nhiễu vào không gian bắt buộc bị che là 1,14 × 10⁻¹⁵. Đây là kiểm tra tính đúng của phép che. Thước đo thứ tự cặp tính đều cả cặp có xác suất rất nhỏ. mAP phụ thuộc việc các ảnh đúng thực sự vượt qua bao nhiêu ảnh sai. [Giao thức và prior art](protocol.md) · [Ext-1](blind-ordinal-sketchy_1.json) · [Ext-2](blind-ordinal-sketchy_2.json) · [Hai metric của từng sketch](blind-ordinal-full-kd.zip)

## Lập chỉ mục từ đủ 180.300 cặp

| Phép lập chỉ mục photo | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75,34 / 77,10 | 72,67 / 71,10 |
| Che riêng hai hướng của từng cặp | 76,68 / 78,28 | 74,14 / 71,71 |
| Bỏ điều kiện che | 77,68 / 78,70 | 74,71 / 72,42 |
| Che hai hướng ngẫu nhiên cùng Gram | 77,67 / 78,70 | 74,70 / 72,42 |
| Cùng vùng ở hai lần đọc | 76,68 / 78,19 | 73,98 / 71,61 |
| Giữ điều kiện che và khớp entropy của gallery | 78,01 / 78,64 | 73,07 / 71,36 |
| Bỏ che và khớp entropy của gallery | 78,56 / 79,00 | 74,03 / 72,19 |

Từng so sánh trực tiếp thỏa điều kiện che. Khi chiếu 180.300 so sánh về 601 điểm nhất quán, năng lượng hệ số thuộc phần chu trình chiếm 1,60% ở Ext-1 và 1,79–1,81% ở Ext-2. mAP của phép che tăng 1,34 và 1,46 so với Semantic. Dùng cùng lượt đọc và bỏ riêng điều kiện che lại tăng thêm 0,99 và 0,57. Việc xóa bằng chứng theo đúng hướng của từ chưa giải thích được lợi ích. Sau khi khóa các đối chứng, quyết định dừng nhánh và giữ TU-Berlin cho ứng viên khác. [Công thức đủ từ](full_dictionary.md) · [Ext-1](ordinal-full-sketchy_1.json) · [Ext-2](ordinal-full-sketchy_2.json) · [Kết quả và checksum](ordinal-full-kd.zip)
