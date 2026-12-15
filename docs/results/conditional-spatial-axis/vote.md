# Bỏ phần thưởng dùng chung bằng cách cho hai từ cạnh tranh

[Phép thử trục](README.md) cho gần cùng mức tăng hạng nguồn khi mọi từ trùng đều nhận cùng phần thưởng tính từ phân bố photo. Có hai kỳ vọng khác nhau cần tách. Kỳ vọng theo **601 từ đều nhau** kiểm tra tác dụng của việc gắn nhãn từ. Kỳ vọng theo **phân bố photo y** kiểm tra tác dụng của một phần thưởng chung do photo dự đoán.

## Một lần chọn giữa hai ứng viên

Dùng Tᵢ = (sᵀB bᵢ)² trong [0,1]. Rút độc lập hai từ i và j từ cùng một photo. Chọn i với xác suất (1 + Tᵢ − Tⱼ)/2, còn lại chọn j. Khi trùng từ, kết quả không đổi. Lấy kỳ vọng đại số để có phân bố mới, không rút mẫu khi chấm.

```text
Vᵢ  = yᵢ (1 + Tᵢ − Σⱼ yⱼ Tⱼ)
W⁺  = Σᵢ pᵢ Vᵢ = W + Covᵧ(p,T)
S⁺  = G W⁺
```

Mọi Vᵢ không âm và tổng bằng 1. Một photo chỉ có một tên, một sketch có phân bố đều, hay T không phụ thuộc từ đều cho W⁺ = W. So với điều kiện hóa theo xác suất trùng dấu, đây là phép chọn giữa hai đề xuất và không có phép chia cho một sự kiện hiếm. Đổi dấu phần chênh lệch tạo đối chứng đảo. Rút hai lần ở phía sketch cho đối chứng đổi phía.

Đặt hᵢ = yᵢ(pᵢ − W) và π là hoán vị đồng đều trên 601 tên. Vì Σhᵢ = 0, khi tráo T theo π, kỳ vọng thay đổi W bằng 0. Phương sai bằng ‖h‖² ‖T − trung bình(T)‖² / 600. Hai vị trí khác nhau dùng hai giá trị khác nhau theo chỉ số nên hiệp phương sai bằng âm phương sai quần thể chia 600. Kiểm tra trên từ điển giả bốn từ bằng đủ 24 hoán vị.

Với S của phép thử trước, kỳ vọng điểm sau khi tráo là WG nhân [1 + (3 trung bình(T) − E)/2]. Kỳ vọng này có thể khác WG vì các trục từ không phân bố đều trên mặt cầu. Xếp hạng theo kỳ vọng điểm khác lấy trung bình mAP của các bảng xếp hạng sau khi tráo.

## Kết quả trên pilot giữ nguyên

| Cách tính | mAP | Thắng trong lớp (%) | Trúng nguồn | Trượt lớp |
|---|---:|---:|---:|---:|
| WG | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Cạnh tranh hai từ photo | 77,122 / 76,328 | 62,527 / 60,919 | 22 / 20 | 58 / 35 |
| Đảo dấu | 77,118 / 76,355 | 62,294 / 60,509 | 25 / 24 | 58 / 34 |
| Cạnh tranh hai từ sketch | 77,075 / 76,258 | 62,985 / 61,964 | 29 / 25 | 58 / 35 |
| Tráo trước khi chọn, seed 42 | 77,129 / 76,385 | 62,435 / 60,678 | 24 / 20 | 58 / 34 |
| Trừ trung bình đều thay cho kỳ vọng theo y | 77,076 / 76,278 | 62,944 / 62,091 | 33 / 28 | 58 / 34 |
| Kỳ vọng điểm S qua mọi hoán vị | 77,105 / 76,389 | 63,575 / 62,163 | 26 / 29 | 57 / 36 |
| Mọi từ nhận Σⱼ yⱼ Tⱼ | 77,050 / 76,255 | 64,948 / 63,846 | 47 / 44 | 55 / 34 |
| Chỉ thưởng Tᵢ | 77,049 / 76,241 | 65,019 / 63,980 | 49 / 44 | 55 / 35 |

**Dừng ở pilot.** Thay đổi AP so với WG là −0,001 [−0,006, 0,004] / −0,026 [−0,074, 0,008] điểm. Tỷ lệ thắng tăng 0,109 [0,025, 0,190] / 0,216 [0,136, 0,305] điểm phần trăm. Mất tổng hai lần trúng nguồn. Tính trên ảnh mẫu, thay đổi tuyệt đối W trung bình là 0,000655 / 0,000579. Trung bình độ lệch chuẩn dưới đối chứng hoán vị tương ứng là 0,000960 / 0,000792. Hai thống kê này khác đại lượng, chỉ so quy mô và không dùng làm kiểm định.

Khi nhận kỳ vọng theo mọi hoán vị của S, mức tăng tỷ lệ thắng so với WG vẫn còn 1,157 / 1,460 điểm phần trăm. Không chọn đối chứng này làm phương pháp. [Kiểm tra tiếp theo](null.md) hỏi liệu hiệu ứng đó có thể phát sinh từ hình học của chính CLIP khi bỏ danh tính từng từ.

[Thiết kế](../../../experiments/conditional_spatial_axis/vote.py) ở `480ad1b4` · [Mã tính](../../../tf_sbir/spatial_word_vote.py) · [Ext-1](results/vote-pilot-sketchy_1.json) · [Ext-2](results/vote-pilot-sketchy_2.json)

```text
python -m experiments.conditional_spatial_axis.verify_vote
```
