# Ghép đúng vật thể có cần đúng từ riêng của bản vẽ?

[Trừ trung bình phép xoay](README.md) cho phần dư D vẫn nhận ảnh nguồn tốt hơn ngẫu nhiên. Nhưng nếu hai sketch cùng thích một photo vì chúng đều có tín hiệu về lớp, mức khớp với ảnh đúng có thể chưa phản ánh chi tiết riêng. Tách hai phép kiểm tra. Thứ nhất, buộc hai sketch chọn hai photo khác nhau trong một phép đo sau xếp hạng. Thứ hai, đổi phân bố từ giữa hai sketch trong khi giữ nét vẽ và ảnh ứng viên.

## Loại ưu tiên cộng chung cho photo

Giữ nguyên mọi hàng và điểm gốc. Xét hai sketch khác nguồn cùng lớp và hai photo nguồn tương ứng. Có 8.029.420 / 7.693.378 cặp có thứ tự. Mỗi sketch làm mốc có cùng trọng số. Với mỗi mốc, chia đều cho 99 nguồn còn lại, rồi chia đều cho các bản vẽ của nguồn đối thủ. Không coi hàng triệu cặp này là các quan sát độc lập. Mọi khoảng 95% bên dưới lấy mẫu lại theo lớp, chưa hiệu chỉnh lựa chọn.

Gọi a là điểm ảnh đúng trừ điểm ảnh còn lại của sketch thứ nhất, b tính tương tự cho sketch thứ hai. Điều kiện a + b > 0 chọn đúng phép ghép một đối một. Mọi hằng số cộng theo từng photo triệt tiêu. Tỷ trọng bình phương phần chung là tỷ số giữa trung bình (a − b)² và trung bình [(a − b)² + (a + b)²]. Hai sketch tự chọn đúng khi a và b cùng dương, cùng chọn một photo khi trái dấu. Hòa được chia đều độc lập.

| Điểm | Tự thắng (%) | Ghép đúng (%) | Cả hai tự đúng (%) | Cùng chọn một photo (%) | Tỷ trọng bình phương phần chung (%) |
|---|---:|---:|---:|---:|---:|
| E, toàn bộ năng lượng chiếu | 70,661 / 69,706 | 79,904 / 79,193 | 47,309 / 45,443 | 46,768 / 48,638 | 43,963 / 46,360 |
| T, trục từ trùng | 66,506 / 66,728 | 76,036 / 76,222 | 39,462 / 40,004 | 53,858 / 53,404 | 53,442 / 52,769 |
| D, sau trừ trung bình xoay | 57,481 / 58,321 | 62,630 / 63,624 | 26,804 / 28,158 | 61,203 / 60,246 | 66,843 / 66,319 |
| D, tráo trục | 51,608 / 48,842 | 52,902 / 47,881 | 20,102 / 17,107 | 63,039 / 63,429 | 70,019 / 71,116 |
| WG | 58,474 / 59,591 | 64,991 / 66,191 | 22,737 / 24,733 | 71,714 / 70,062 | 68,838 / 60,369 |
| WG(1 + D) | 59,425 / 60,506 | 66,698 / 67,739 | 24,256 / 26,245 | 70,553 / 68,851 | 67,899 / 59,626 |

**Dự đoán 1 đạt.** D ghép đúng nhiều hơn đối chứng tráo trục 9,728 [5,744, 13,853] / 15,743 [11,401, 20,342] điểm phần trăm. Với WG, bổ sung D làm tỷ lệ ghép đúng tăng 1,707 [1,013, 2,476] / 1,548 [0,754, 2,447] điểm. Khả năng nhận vật thể tốt hơn có thể cùng tồn tại với [mAP pilot giảm](README.md). Lợi thế ghép vượt qua phép loại hằng số cộng, nhưng chưa xác định kênh nào truyền thông tin.

## Nét và tên có gắn riêng với từng sketch?

Ký hiệu F(s,p,g) = T là trung bình các đáp ứng bình phương với trọng số từ trùng. Giữ gᵢ cố định, lấy cả bốn cách kết hợp nét s và phân bố từ p từ hai sketch i, j.

```text
a = F(sᵢ,pᵢ,gᵢ)       b = F(sᵢ,pⱼ,gᵢ)
c = F(sⱼ,pᵢ,gᵢ)       d = F(sⱼ,pⱼ,gᵢ)
H = (a − b − c + d)/2
```

H dương khi đúng hai nhóm nét và từ khớp tốt hơn đổi chéo trên cùng photo. H loại mọi số hạng cộng chỉ phụ thuộc nét hoặc chỉ phụ thuộc tên. Trừ J không thay H vì J độc lập với p. Khi hai sketch được vẽ từ cùng photo, có 71.704 / 68.976 cặp có thứ tự với 14.178 / 12.694 sketch có ít nhất một bản vẽ lại. Một sketch không có đối tác trên Ext-1 chỉ thiếu ở thống kê này.

| Đối chứng | H dương, khác nguồn cùng lớp (%) | H dương, cùng nguồn (%) | Ghép đúng hai nguồn trước / sau đổi p, Ext-1 | Ext-2 |
|---|---:|---:|---:|---:|
| Phân bố đã khóa | 50,287 / 50,270 | 50,021 / 50,385 | 76,036 / 75,814 | 76,222 / 75,923 |
| Cả hai dùng CLS gốc, prompt photo | 50,302 / 50,267 | 50,258 / 50,528 | 75,907 / 75,694 | 76,070 / 75,696 |
| Đặt y đều | 49,896 / 49,554 | 49,870 / 49,288 | 78,212 / 78,105 | 78,087 / 77,934 |
| Tráo hướng | 50,081 / 50,138 | 50,383 / 50,324 | 73,264 / 73,180 | 71,647 / 71,541 |

**Dự đoán 2 và 3 đúng về dấu, bằng chứng yếu.** Với hai đầu đọc đã khóa, H thắng quá 50% ở nhóm khác nguồn 0,287 [−0,380, 1,070] / 0,270 [−0,494, 1,158] điểm phần trăm. Cùng nguồn, chênh lệch là 0,021 [−0,816, 0,879] / 0,385 [−0,538, 1,201]. Lợi thế ghép đúng khi dùng phân bố của chính sketch so với đổi p là 0,222 [−0,077, 0,564] / 0,299 [−0,064, 0,704] điểm. Cả sáu khoảng chứa 0. Các điều kiện trong mã chỉ kiểm tra chiều của trung bình. Chưa có kiểm định tương đương hay đủ bằng chứng chứng minh không có liên hệ.

Giữ photo, lấy bản vẽ khác nguồn cùng lớp và chỉ thay p làm T giảm trung bình 0,000565 / 0,000508. Chỉ thay s làm T giảm 0,070640 / 0,070702. Hai con số cùng đơn vị. Chưa thể kết luận bỏ hẳn từ vì so hai vật thể cùng lớp có thể làm giảm khác biệt tên. [Đổi từng kênh giữa các lớp](donors.md) kiểm tra khả năng này.

[Thiết kế](../../../experiments/endpoint_rotation_average/pairs.py) ở `cacc62b7` · [Mã tính](../../../tf_sbir/endpoint_rotation_pairs.py) · [Ext-1](results/pairs-sketchy_1.json) · [Ext-2](results/pairs-sketchy_2.json)

```text
python -m experiments.endpoint_rotation_average.verify_pairs
```
