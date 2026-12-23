# Suy luận tên chủ thể trong một tập danh từ CLIP đề cử

Chấm toàn bộ hai split unseen trên Kaggle L4 với cùng ViT-B/32, seed 42 và evaluator KD-SBIR. Các phép thử dùng cùng ảnh và cùng 128 nhóm ảnh với đối chứng. Nhãn chỉ tham gia sau khi có xếp hạng. Ext-1 gồm 14.179 sketch và 17.100 ảnh. Ext-2 gồm 12.694 sketch và 12.552 ảnh.

| Quan sát của sketch | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic, từng ảnh riêng | 75,34 / 77,10 | 72,67 / 71,10 |
| Đối chứng 128 nhóm, toàn phân bố 601 từ | 80,60 / 80,13 | 75,61 / 73,28 |
| Bốn từ, một chủ thể và ba tên nhiễu rút không hoàn lại | 69,62 / 66,52 | 58,87 / 57,58 |
| Cùng quan sát, cho phép rút lại tên nhiễu | 69,30 / 66,03 | 58,37 / 57,07 |
| Cùng bốn từ, dùng nhiễu đều | 76,25 / 75,69 | 68,88 / 67,06 |
| Cùng bốn từ, giữ xác suất gốc của sketch | 77,04 / 76,53 | 71,19 / 69,17 |
| 64 tập bốn tên lấy mẫu từ toàn phân bố, có mô hình nhiễu | 72,03 / 71,03 | 60,70 / 58,75 |
| Cùng 64 tập, nhiễu đều | 79,67 / 79,74 | 75,61 / 73,11 |

So với mốc 128 nhóm dùng đầy đủ bằng chứng của sketch, cơ chế chính mất 10,98 [6,55, 15,51] và 16,74 [9,02, 25,47] điểm mAP. Bỏ giả định rút lại chỉ giúp +0,32 và +0,50. Thay luật nhiễu theo tần suất bằng luật đều ở cùng bốn danh từ giúp +6,63 và +10,01. Giữ xác suất gốc của bốn từ còn tốt hơn. Thay top bốn cố định bằng 64 tập lấy mẫu cải thiện, nhưng dưới cùng cách lấy mẫu, luật nhiễu theo tần suất vẫn làm mAP thấp hơn luật đều. Vì vậy dữ liệu không ủng hộ cách dùng độ hiếm của danh từ theo gallery để xác định tên chủ thể.

Sai số lớn nhất của likelihood khi đối chiếu mọi hoán vị trên ví dụ nhỏ là 6,67 × 10⁻¹⁶. Đối chứng có thứ tự chuẩn hóa về một trên toàn bộ báo cáo có thể, với sai số dưới 10⁻¹⁵. Ở luật nền đều, tỷ số likelihood tái hiện trung bình xác suất các danh từ nhân với kích thước từ điển. Dừng nhánh ở Sketchy. [Giao thức và prior art](protocol.md) · [Ext-1](ambiguous-set-sketchy_1.json) · [Ext-2](ambiguous-set-sketchy_2.json) · [Kết quả từng sketch và checksum](ambiguous-set-full-kd.zip)
