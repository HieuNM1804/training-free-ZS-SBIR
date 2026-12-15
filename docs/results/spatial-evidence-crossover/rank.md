# Thứ tự tên hay dãy xác suất mới quyết định lợi thế vị trí?

[Đổi phía tạo bản đồ](README.md) cho thấy với cùng Cᵢ, lấy kỳ vọng theo tên của photo thay vì sketch tăng mạnh tỷ lệ thắng của ảnh mẫu. Hai phân bố khác nhau cả về thứ tự tên lẫn dãy xác suất sau khi sắp xếp. Việc thay cả hai cùng lúc không cho biết phần nào quan trọng.

## Giữ cố định một trong hai thành phần

Với mỗi ảnh, lấy tên theo thứ tự xác suất giảm dần π và dãy xác suất giảm dần a. Khi hòa giữ thứ tự ban đầu trong từ điển. Chọn thứ tự từ ảnh A và xác suất từ ảnh B để tính Σⱼ aᴮⱼ C(πᴬⱼ), với C không đổi trên cùng cặp ảnh. Đây là một đối chứng dùng đúng hai phân bố của cặp đang xét. Không dùng ảnh khác để tính điểm. Nhánh p lấy đầu đọc cục bộ của sketch, y lấy photo sau phản chiếu. Phép đo thứ hai dùng chung prompt photo và đầu ra CLIP gốc trên cả hai ảnh.

| Thứ tự, xác suất | Hai đầu đọc khác nhau | Cùng đầu đọc gốc |
|---|---:|---:|
| p, p | 51,642 / 51,242 | 58,901 / 57,934 |
| p, y | 59,890 / 58,851 | 59,737 / 58,766 |
| y, p | 51,548 / 51,527 | 60,194 / 60,725 |
| y, y | 62,918 / 63,571 | 62,876 / 63,664 |

Mỗi ô là % thắng 99 nguồn khác cùng lớp trên Ext-1 / Ext-2. Gọi xᵢⱼ là điểm thắng ở dòng tương ứng. Đóng góp của thứ tự là [(xᵧₚ − xₚₚ) + (xᵧᵧ − xₚᵧ)]/2, phần còn lại là dãy xác suất. Cộng hai phần khôi phục đúng thay đổi tổng. Đây là phép gán đóng góp trung bình hai thứ tự can thiệp, khác với [giới hạn trùng từ](../lexical-order-ceiling/README.md) vốn xét tích vô hướng giữa hai phân bố.

**Dự đoán 1 bị bác bỏ.** Khi hai đầu đọc khác nhau, thay dãy xác suất giải thích +9,809 / +9,827 điểm phần trăm. Thay thứ tự tên chỉ giải thích +1,467 / +2,502 điểm. Hiệu thứ tự trừ dãy xác suất là −8,341 [−11,227, −5,300] / −7,324 [−10,687, −3,406]. Khi hai bên dùng cùng đầu đọc, thứ tự giải thích +2,216 / +3,844 và dãy xác suất giải thích +1,759 / +1,885. Hiệu hai phần có khoảng 95% chứa 0 ở cả hai split. Hai đầu đọc khác nhau làm nổi bật một bất đối xứng có thể thay đổi mạnh khi thay chính đầu đọc.

## Có cần chọn hướng theo từ?

Đặt B là cơ sở trực chuẩn của ba bản đồ photo, bᵢ là hướng của từ i trong không gian đó, s là tương phản sketch chuẩn hóa, u = Bᵀs. Công thức Cᵢ = 1/2 + arcsin(uᵀbᵢ)/π. Gọi v = Σᵢ yᵢ bᵢ. Nếu thay arcsin bằng hạng tuyến tính thì kỳ vọng của C chỉ còn một hàm tăng tuyến tính của uᵀv. Ảnh hưởng của y lên tích này đi qua đúng ba số cho mỗi photo. Khi chỉ muốn biết một hướng nào đó có thể giải thích s tốt đến đâu, giới hạn trên của uᵀb với ‖b‖ ≤ 1 là ‖u‖. Phép chiếu này không cần từ điển.

| Điểm | Thắng 99 nguồn khác (%) | Thắng mọi photo cùng lớp (%) |
|---|---:|---:|
| Trung bình đều 601 từ | 44,361 / 44,284 | 45,604 / 44,778 |
| Từ đứng đầu của sketch | 60,218 / 58,841 | 61,962 / 59,775 |
| Từ đứng đầu của photo | 63,025 / 63,767 | 64,992 / 65,614 |
| Zᵧ | 62,918 / 63,571 | 65,428 / 65,537 |
| uᵀv | 62,815 / 63,461 | 65,336 / 65,424 |
| uᵀv sau chuẩn hóa v | 64,073 / 64,783 | 66,099 / 66,762 |
| ‖u‖ | **70,661 / 69,706** | **69,755 / 67,749** |

**Dự đoán 2 bị bác bỏ.** Kỳ vọng theo y hơn trung bình đều 18,557 / 19,287 điểm phần trăm, nhưng kém phép chiếu 7,743 [5,775, 9,768] / 6,135 [4,297, 8,196]. So với từ đứng đầu photo, chênh lệch −0,108 / −0,196 có hai khoảng chứa 0. Điểm trung bình đều thấp hơn 50% cho thấy trung bình hướng từ trong một photo không trung tính về vị trí.

**Dự đoán 3 đạt.** Hạng tuyến tính giữ 99,21% / 99,19% lợi thế trên mức 50% của Zᵧ. Dù vậy, có chênh lệch nhỏ +0,103 [0,079, 0,128] / +0,110 [0,079, 0,144] nghiêng về arcsin. Tách độ lớn của v cải thiện nhiều hơn. Cần hỏi [thông tin gì nằm trong chính không gian con của photo](parts.md) trước khi xây dựng phương pháp.

Cùng phạm vi, dữ liệu và sai số như [phép thử đổi chéo](README.md). [Mã đối chứng](../../../tf_sbir/spatial_rank_exchange.py) · [Kế hoạch](../../../experiments/spatial_evidence_crossover/rank.py) ở `13200b79` · [Ext-1](results/rank-sketchy_1.json) · [Ext-2](results/rank-sketchy_2.json)

```text
python -m experiments.spatial_evidence_crossover.verify_rank
```
