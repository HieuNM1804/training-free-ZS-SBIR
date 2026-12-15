# Khi sketch làm thay đổi độ tập trung tên của photo

Cho sketch không có thông tin, p đồng đều nên r=y và C=Cᵧ. [So cùng đối thủ](reciprocal.md) cho thấy C−Cᵧ loại một phần thiên lệch theo photo, nhưng chưa giúp nhận diện nguồn cùng lớp. [So ở W gần bằng nhau](README.md) cho thấy log(C/Cᵧ) thấp hơn ở photo đúng. Phép thử kiểm tra hai khả năng ở chính đầu bảng của hệ thống WG.

1. Khi WG gần bằng nhau, photo đúng có H = Cᵧ−C lớn hơn photo sai.
2. Thưởng H giúp vượt đối thủ gần nhất và cho mAP cao hơn phạt H.

Đặt S=WG. Ứng viên S(1+H) và đối chứng đảo dấu S(1−H) đối xứng quanh S. Không chọn hệ số. Vì |H|≤1 nên phép nhân không đảo dấu S. Nếu S âm thì tăng H làm điểm âm hơn. Phép đo lân cận chỉ xét S dương. Tất cả điểm được tính trước khi dùng lớp để lập nhóm hay chấm.

## So cùng mức log S

Ở mỗi ảnh đúng trong top 100 / 200 của S, lấy một photo sai sát dưới và một sát trên hoặc bằng S. Cả hai phải có điểm dương. Xếp hạng ổn định bằng số thực 64 bit cho phép chẩn đoán này. Nội suy H theo log S. Trung bình trong từng truy vấn có đối chứng rồi trung bình các truy vấn. Chênh lệch 95% lấy mẫu lại theo lớp.

| Kết quả đầu bảng | Ext-1 | Ext-2 |
|---|---:|---:|
| Truy vấn có đối chứng | 241 / 800 | 437 / 672 |
| Photo đúng có đối chứng trên tổng photo đúng đầu bảng | 10.995 / 64.948 | 40.640 / 99.365 |
| Khoảng log S giữa hai ảnh sai | 0,166 | 0,187 |
| H đúng trừ H nội suy | +0,079 [0,033, 0,126] | +0,054 [0,016, 0,100] |
| H đúng thắng H nội suy | 66,493% | 60,513% |
| S(1+H) thêm số lần thắng so với S trên hai đối thủ | +0,281 | +0,182 |
| S(1−H) thêm số lần thắng so với S trên hai đối thủ | −0,194 | −0,123 |

Dự đoán 1 đạt ở hai split. Tuy nhiên phép đo chỉ bao phủ 16,9% / 40,9% số photo đúng trong cửa sổ. Với photo đúng phía sau cửa sổ, H chênh +0,003 / +0,031, số lần thắng thêm chỉ +0,020 / +0,071.

## Kiểm tra toàn gallery trên chính pilot

| Điểm | mAP Ext-1 / Ext-2 | P@100 / P@200 | Thắng cùng lớp (%) | Trượt |
|---|---:|---:|---:|---:|
| S | 77,124 / 76,354 | 81,186 / 73,932 | 62,418 / 60,703 | 58 / 35 |
| S(1+H) | 76,847 / 76,399 | 81,805 / 73,877 | 61,588 / 59,659 | 65 / 38 |
| S(1−H) | 76,885 / 75,703 | 80,553 / 73,573 | 62,973 / 61,126 | 50 / 31 |
| S(1−C) | 64,813 / 67,711 | 75,680 / 62,693 | 58,920 / 57,150 | 33 / 16 |
| S(1+Cᵧ) | 75,962 / 76,523 | 80,954 / 73,460 | 61,520 / 59,843 | 64 / 39 |
| C−Cᵧ | 31,146 / 44,210 | 47,913 / 39,378 | 50,598 / 52,949 | 30 / 12 |

So với đảo dấu, mAP thay đổi −0,037 / +0,696 điểm. Dự đoán 2 chỉ đạt đủ hai tiêu chí trên Ext-2. So với S, mAP thay đổi −0,276 [−0,717, 0,122] / +0,045 [−0,834, 1,017]. Trung bình giảm 0,116 điểm, thêm 10 lượt trượt và giảm 0,830 / 1,044 điểm phần trăm thắng cùng lớp. Không chạy đủ, không chọn đối chứng khác và không dùng TU. [Tách AP theo từng hạng và nhóm ảnh](prefix.md) kiểm tra tại sao lợi thế cục bộ không chuyển thành tăng mAP đáng tin cậy.

[Mã chấm](../../../experiments/conditional_noun_concentration/change.py) · [Công thức](../../../tf_sbir/prior_collision_change.py) · [Ext-1](results/change-sketchy_1.json) · [Ext-2](results/change-sketchy_2.json)

```text
python -m experiments.conditional_noun_concentration.verify_change
```
