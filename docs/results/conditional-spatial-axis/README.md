# Vị trí có kiểm chứng được từ nào trong hai ảnh đang trùng?

[Phép đổi thứ tự và dãy xác suất](../spatial-evidence-crossover/rank.md) cho thấy mức khớp với không gian ba bản đồ photo dự đoán hạng ảnh nguồn tốt hơn hướng do từ điển chỉ định. Ở đây kiểm tra một hệ quả. Nếu phần khớp chung này đã lớn, chỉ nên ghi nhận một từ khi hướng của nó giải thích được nhiều hơn các hướng vuông góc trong cùng không gian. Bằng chứng đánh giá qua mAP và hạng ảnh nguồn trên pilot.

## Phân rã theo trục

Với mỗi từ i có vector đơn vị bᵢ trong cơ sở B của photo, đặt x = Bᵀs, E = ‖x‖² và Tᵢ = (xᵀbᵢ)². Một cơ sở trực chuẩn của mặt phẳng vuông góc với bᵢ có tổng năng lượng chiếu E − Tᵢ. Lấy trung bình của hai trục thay thế.

```text
Aᵢ = Tᵢ − (E − Tᵢ)/2 = (3 Tᵢ − E)/2
W  = Σᵢ pᵢ yᵢ
S  = G Σᵢ pᵢ yᵢ (1 + Aᵢ)
```

p và y là hai phân bố từ. G và W giữ nguyên như [hệ thống bộ lọc cố định](../static-patch-read/README.md). Nếu trục bằng 0 thì quy ước Aᵢ = 0. Aᵢ nằm trong [−E/2,E]. S không phụ thuộc dấu của từng trục, không đổi khi đổi cơ sở trực chuẩn B cùng tọa độ. Điều này chủ ý bỏ thông tin phân biệt vùng ủng hộ và vùng phản đối một từ. Đó cũng là một hạn chế.

Aᵢ bằng E nhân đa thức Legendre bậc hai của cosine góc giữa hai hướng. Đây là [thước đo định hướng đã có](https://pure.tue.nl/ws/portalfiles/portal/3579666/Metis254194.pdf#page=3). Phần mới cần kiểm định là cách dùng mặt phẳng đối chứng **riêng của mỗi từ** ở từng cặp ảnh. Xác suất trùng dấu có hướng ở [thí nghiệm cũ](../word-spatial-agreement/README.md) không có tính bất biến khi đảo trục. Sử dụng 1 + Aᵢ làm hệ số là giả thuyết chấm điểm cố định, không xem nó là xác suất đã hiệu chuẩn.

## Pilot

Hai T4 trên Kaggle, cùng tập 800 / 672 sketch và 17.100 / 12.552 photo, giữ toàn bộ ảnh trùng. Dùng lại các đặc trưng của [lượt mã hóa đã kiểm chứng](../spatial-evidence-crossover/README.md). Không đổi k, β, prompt, từ điển, checkpoint, mốc hay evaluator. Không có suy luận dựa vào các sketch khác. Mỗi ô ghi Ext-1 / Ext-2. Thắng là phần trăm ảnh mẫu thắng photo khác cùng lớp. Trúng đếm ở top 10, trượt đếm khi lớp không xuất hiện trong top 100 / 200.

| Cách thay đổi WG | mAP | Thắng | Trúng | Trượt |
|---|---:|---:|---:|---:|
| Giữ nguyên | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Theo trục, S | 76,998 / 76,203 | 63,981 / 63,632 | 49 / 40 | 55 / 32 |
| Đảo dấu Aᵢ | 77,004 / 76,175 | 58,010 / 55,512 | 21 / 20 | 58 / 29 |
| Chỉ phần dọc trục Tᵢ | 77,049 / 76,241 | 65,019 / 63,980 | 49 / 44 | 55 / 35 |
| Mọi từ nhận E/3 | 77,109 / 76,299 | 64,131 / 62,248 | 36 / 36 | 59 / 35 |
| Tráo trục giữa các từ | 77,076 / 76,494 | 62,875 / 61,439 | 49 / 36 | 56 / 32 |
| Mọi từ nhận Σᵢ yᵢ Aᵢ | 77,003 / 76,231 | 63,895 / 63,436 | 44 / 40 | 56 / 33 |
| Mọi từ nhận E | 77,017 / 76,328 | 66,168 / 64,087 | 54 / 44 | 53 / 31 |
| Mọi từ nhận E trừ kỳ vọng theo bán kính | 77,051 / 76,305 | 66,401 / 64,306 | 57 / 50 | 54 / 30 |

**Không đạt điều kiện chạy toàn bộ.** S giảm 0,126 [0,050, 0,211] / 0,152 [−0,099, 0,403] điểm mAP so với WG. Tỷ lệ thắng tăng 1,563 [0,610, 2,595] / 2,929 [1,834, 4,171] điểm phần trăm. Trên B1 mạnh nhân xác suất trùng từ gốc, thay đổi mAP là +0,011 / −0,022. Khoảng 95% theo lớp có điều kiện trên gallery, chưa hiệu chỉnh nhiều phép thử.

S tìm mới 36 / 27 lượt và làm mất 10 / 8 lượt đúng nguồn. Trong số mới, **32 / 25 cũng được tìm thấy** nếu cho tất cả các từ cùng một hệ số Σᵢ yᵢ Aᵢ. Tức 57/63 lượt mới cũng có ở đối chứng dùng duy nhất phân bố photo trong phần thưởng. Tráo trục cũng tìm được 16 / 11 lượt trong số đó. Tỷ lệ thắng của S cao hơn đối chứng trung bình theo photo chỉ 0,086 [−0,024, 0,189] / 0,196 [0,107, 0,293] điểm phần trăm. Chưa thể gán phần lớn mức tăng cho việc hai ảnh cùng kiểm chứng đúng từ.

[Giữ tổng xác suất photo bằng 1](vote.md) tách phần này bằng đối chứng giải tích. [Nguồn gốc tín hiệu khi xóa liên hệ từ](null.md) so với phép đo thuần thị giác.

[Thiết kế](../../../experiments/conditional_spatial_axis/study.py) ở `3fe969d2` · [Cách tính](../../../tf_sbir/conditional_spatial_axis.py) · [Ext-1](results/axis-pilot-sketchy_1.json) · [Ext-2](results/axis-pilot-sketchy_2.json)

```text
python -m pytest tests/test_conditional_spatial_axis.py -q
python -m experiments.conditional_spatial_axis.verify
```
