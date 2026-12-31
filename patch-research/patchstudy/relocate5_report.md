# Đổi chỗ hai ô có chuyển lợi thế truy hồi sang ô mới không?

**Dừng chọn patch theo độ ổn định khi đổi chỗ.** Trong 5 ứng viên, cosine với FP phân biệt patch thắng FP tốt hơn cả hai cách đo độ ổn định. Đây là kiểm tra cơ chế trên hai split phát triển Sketchy với CLIP ViT-B/32 đóng băng.

## Cách đo

Giữ nguyên 5 ô có attention FP lớn nhất của sketch ban đầu. Đổi từng cặp khối pixel 32×32, mã hóa lại toàn sketch và chấm hai ô với cùng gallery FP. Trong 10 cặp mỗi sketch, phép đo chính xét cặp có một patch thắng FP ban đầu và một patch không thắng. Nếu ô nhận nội dung của patch thắng có AP cao hơn sau đổi, tính một lần lợi thế đi theo nội dung. Đồng hạng tính 1/2. Lấy trung bình trong từng sketch rồi giữa các sketch đủ điều kiện. Nhãn chỉ dùng hậu kiểm. Khoảng tin cậy 95% dùng bootstrap theo lớp, 10.000 lần, seed 42.

| Phép đo | Ext-1 | Ext-2 |
|---|---:|---:|
| Sketch đã chấm | 14.179 | 12.694 |
| Sketch / cặp đủ điều kiện | 11.855 / 60.614 | 10.080 / 53.206 |
| Lợi thế theo nội dung | 47,45% [45,64–49,27] | 47,62% [45,73–49,34] |
| Cặp có lượng mực tương đương | 36.466 | 30.922 |
| Lợi thế theo nội dung ở các cặp đó | 48,87% [47,30–50,40] | 50,17% [48,94–51,38] |
| AUC độ ổn định tại vị trí cũ | 0,536 | 0,561 |
| AUC độ ổn định theo nội dung | 0,515 | 0,534 |
| AUC attention | 0,591 | 0,567 |
| AUC cosine với FP | **0,672** | **0,644** |
| FP gốc | 69,16 | 64,69 |
| FP sau đổi, trung bình 10 cặp | 54,47 | 51,78 |

Mực tương đương khi hai ô có độ phủ mực từ 0,001 và tỷ lệ trong khoảng 1/2 đến 2. AUC so trên các cặp chính, dùng độ tương đồng vector gốc với vector sau đổi ở vị trí cũ hoặc vị trí mới, trung bình bốn lần đổi có liên quan. Chênh AUC vị trí cũ trừ cosine là −0,136 [−0,176, −0,095] và −0,083 [−0,116, −0,052]. Ext-1 dùng mAP toàn gallery, Ext-2 dùng mAP@200.

## Phạm vi kết luận

Đổi chỗ làm FP trung bình giảm 14,69 điểm trên Ext-1 và 12,91 điểm trên Ext-2. Phép đổi có thể làm đứt nét và thay đổi ngữ cảnh ở những ô khác. Kết quả không tách được tác động riêng của mã vị trí. AUC chỉ đo thứ tự hai patch, chưa phải mAP của bộ chọn. Không dùng biến đổi này trong suy luận. TU-Berlin chưa tham gia.

## Kiểm chứng và tái lập

Hai lượt dùng cùng mã và không trùng truy vấn. Lượt đầu gồm 1.536 sketch mỗi split với seed 42, lượt sau gồm toàn bộ phần còn lại. Sai lệch lớn nhất so với mẫu KD-SBIR dưới 0,003 điểm AP. Phép tính độc lập khớp số cặp, số sketch và khoảng tin cậy theo lớp.

[Kế hoạch](relocate5_plan.md) · [Đổi ô](relocate5_model.py) · [Chấm điểm](relocate5.py) · [Thống kê](relocate5_stats.py) · [Kiểm tra độc lập](relocate5_verify.py) · [Ext-1](relocate5_full1.json) · [Ext-2](relocate5_full2.json) · [Các nhóm đối chứng](relocate5_sensitivity.csv)
