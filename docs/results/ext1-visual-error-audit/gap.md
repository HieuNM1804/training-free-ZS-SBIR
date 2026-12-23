# Khoảng cách giữa sketch và photo có dự báo đúng lỗi xếp hạng?

**Phát hiện chính trên Sketchy Ext‑1.** Với fixed-prefix, phần riêng theo từng lớp của biên cosine giảm 0,12518 khi đổi truy vấn từ photo nguồn sang sketch. Phân rã đối xứng cho thấy **66,31% [55,68, 81,96]** của mức giảm gắn với hướng của vector trung bình lớp, phần còn lại gắn với độ dài. Khi cho mỗi nguồn trọng số bằng nhau, tỷ lệ tương ứng là **67,69% [56,79, 83,82]**. Tỷ lệ này không phải phần trăm số truy vấn sai, điểm mAP mất hay số điểm có thể lấy lại bằng một phép xoay.

[Đối chứng tách nguồn](disjoint.md) kiểm tra lại bằng hai nửa nguồn riêng và bằng nhóm thứ ba gồm 14.600 photo. [Biểu đồ theo tầng](geometry.html) dùng cách chia nguồn này.

## 1. Dịch chuyển chung có đủ không?

[Liang và cộng sự](https://arxiv.org/abs/2203.02053) khảo sát khoảng cách giữa trung tâm hai miền text và ảnh. Ở đây cả sketch và photo đi qua **cùng một encoder ảnh**. Chúng ta so từng sketch với chính photo nguồn. Tính trên 14.179 sketch, 2.500 nguồn, 25 lớp. Giữ toàn bộ 17.100 ảnh trong mọi phép xếp hạng. Phép thử dùng nhãn và chỉ số nguồn để mô tả thứ hạng đã có, không dùng chúng trong thuật toán truy hồi.

Với $d_i=q_i-y_i$ là chênh lệch hai embedding đơn vị của sketch và nguồn, gọi $s_i,c_i,m$ lần lượt là trung bình d theo nguồn, lớp và toàn bộ truy vấn. Ta có

$$
\begin{aligned}
d_i &= (d_i-s_i)+(s_i-c_i)+(c_i-m)+m\\
E\|d_i\|^2 &= E\|d_i-s_i\|^2+E\|s_i-c_i\|^2+E\|c_i-m\|^2+\|m\|^2.
\end{aligned}
$$

Đẳng thức thứ hai đúng sau khi lấy trung bình vì các nhóm lồng nhau và mỗi số dư có trung bình bằng 0 trong nhóm của nó. Không giả sử bốn vector vuông góc cho từng ảnh. Đơn vị mẫu là truy vấn. Nguồn có một bản vẽ được giữ nguyên. Thành phần trong nguồn bằng 0 ở nguồn đó theo định nghĩa.

| Đọc biểu diễn | Bình phương khoảng cách trung bình | Khác bản vẽ | Riêng nguồn | Riêng lớp | Chung |
|---|---:|---:|---:|---:|---:|
| Patch sau MLP 10 | 0,98101 | 26,06% | 44,92% | 18,33% | 10,69% |
| Patch sau attention 11 | 0,99997 | 24,26% | 45,55% | 18,11% | 12,07% |
| Patch sau MLP 11, fixed-prefix | 1,01586 | 27,51% | 45,39% | 17,95% | **9,16%** |
| CLS cuối, CLIP nguyên bản | 0,73369 | 10,49% | 37,28% | 16,16% | **36,07%** |

Phần chung tại fixed-prefix là 9,16% [8,79, 11,22]. Khi chỉ lấy tích vô hướng giữa sai lệch trung bình của **hai lớp khác nhau**, tỷ lệ còn 8,41% [7,45, 9,42]. Kiểm tra này loại các cặp cùng lớp khỏi thống kê phụ. Không thay gallery. Đây là phân rã thực nghiệm, có nhiễu do số bản vẽ hữu hạn và sai khác giữa lớp.

Qua MLP 11, khoảng cách bình phương trung bình thay đổi +0,01589 [−0,02809, +0,06053]. Khoảng này chứa 0. Cùng bước đó, [mAP tăng 7,26 điểm](trajectory.md) [4,53, 9,99]. So sánh ở đầu ra còn rõ hơn. [CLS có 30,161 mAP, fixed-prefix có 69,159](csa-results.md), trong khi khoảng cách tới nguồn của CLS nhỏ hơn. Khoảng cách nhỏ có thể đi cùng độ phân biệt thấp.

## 2. Phần nào ảnh hưởng đến biên cosine?

Với từng truy vấn, biên là tích vô hướng với một chênh lệch photo đã xác định từ thứ hạng gốc. Đối với nhận dạng lớp, lấy ảnh đúng lớp khác nguồn trừ ảnh sai lớp, trung bình đều trong từng nhóm. Đối với lỗi, lấy ảnh sai trừ ảnh đúng ở mọi cặp đảo, nhân trọng số mất AP như [phân tích gốc](README.md). Phân rã $q_i=y_i+d_i$ theo tính tuyến tính. Đơn vị trong bảng là cosine với trọng số tương ứng.

| Biên trên xếp hạng gốc | Từ ảnh nguồn | Khác bản vẽ | Riêng nguồn | Riêng lớp | Chung | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Phân lớp | +0,45162 | 0,00000 | +0,00054 | **−0,12518** | −0,00041 | +0,32657 |
| Đảo hạng | −0,08901 | +0,03781 | +0,01733 | **+0,04617** | +0,00570 | +0,01801 |

Hàng đầu có cột khác bản vẽ bằng 0 do cùng nguồn dùng cùng phép so lớp, làm các sai số theo bản vẽ triệt tiêu. Hàng thứ hai giữ nguyên cặp đảo theo từng sketch nên khác biệt giữa người vẽ vẫn có thể rất lớn.

Trong hàng đảo hạng, riêng phần **thay đổi từ nguồn sang sketch** có tổng +0,10702. Phần chung chiếm 5,33% [4,67, 9,88] của thay đổi này. Hai phần lớn nhất là riêng lớp 43,14% và khác bản vẽ 35,33%. Nếu chia cho biên ròng +0,01801 sau khi cộng lại ảnh nguồn, tỷ lệ của phần chung là 31,67%. Hai tỷ lệ dùng mẫu số khác nhau. Không suy ra lượng AP phục hồi nếu can thiệp từ các tỷ phần này.

## 3. Vì sao gọi là lệch hướng?

Tính trung bình các embedding của mỗi lớp riêng cho sketch và cho photo nguồn, sau đó trừ trung bình toàn bộ của từng miền trong **bảng phân tích**. Gọi hai trung bình đã định tâm của một lớp là $x=r_q u_q$ và $y=r_p u_p$, với u là vector đơn vị. Gọi $t$ là trung bình chênh lệch photo đúng lớp khác nguồn trừ photo sai lớp. Với $b_q=u_q^\top t,\ b_p=u_p^\top t$,

$$
(x-y)^\top t
=\underbrace{(r_q-r_p)(b_q+b_p)/2}_{\text{độ dài}}
+\underbrace{(r_q+r_p)(b_q-b_p)/2}_{\text{hướng}}.
$$

Phép chia đối xứng cho kết quả trung bình của cả hai thứ tự thay độ dài và thay hướng. Tính từng lớp trước khi lấy trung bình. Độ dài trung bình lớp phản ánh độ tập trung quanh hướng chung sau định tâm. Tất cả vector ảnh ban đầu đều có chuẩn 1.

| Cách tính tại fixed-prefix | Tổng thay đổi | Độ dài [95%] | Hướng [95%] | Hướng trừ độ dài [95%] |
|---|---:|---:|---:|---:|
| Mỗi sketch như nhau | −0,12518 | −0,04218 [−0,06816, −0,01614] | −0,08301 [−0,09309, −0,06605] | −0,04083 [−0,06053, −0,01697] |
| Mỗi nguồn như nhau | −0,12350 | −0,03991 [−0,06558, −0,01420] | −0,08359 [−0,09386, −0,06651] | −0,04368 [−0,06335, −0,01996] |

**Diễn giải cho thiết kế.** Một phép xoay trực giao áp giống hệt lên cả hai miền giữ nguyên mọi cosine. Một vector dịch chung chỉ biểu diễn một phần nhỏ độ lệch quan sát được. Phép đo theo lớp không chỉ ra góc xoay hợp lệ cho một sketch chưa biết lớp. Không học phép xoay từ trung bình lớp test, không dùng ảnh nguồn để hiệu chỉnh truy vấn. Giả thuyết nên kiểm tra ở một cơ chế nội tại là liệu nó có làm giảm sai lệch hướng và tăng AP cùng lúc, đồng thời giữ thông tin phân lớp ở gallery.

**Giới hạn.** Đây là chẩn đoán thăm dò. Hướng của trung bình lớp bị ảnh hưởng bởi cách vẽ, phân bố nguồn và số mẫu. Kết quả không xác định nguyên nhân vật lý là nét, texture hay nền. Đối chứng theo nguồn chỉ kiểm soát mức lặp của nguồn. Bootstrap lấy lại 25 lớp có hoàn lại 5.000 lần, seed 42, tính lại tâm chung theo trọng số từng lượt, giữ gallery và các cặp đảo gốc. Các khoảng theo từng phép đo chưa điều chỉnh đa kiểm định. Không dùng tập nào khác để chọn hướng.

## Tái lập

[Giao thức](gap-protocol.md) · [Các tầng và khoảng bootstrap](gap.csv) · [Phân rã từng biên](gap-margins.csv) · [Mẫu số là thay đổi từ nguồn](gap-inversion.csv) · [Phân rã hướng và độ dài](orientation.csv)

[Trích thống kê](../../../experiments/ext1_visual_error_audit/gap.py) · [Tách hai trung bình lớp](../../../experiments/ext1_visual_error_audit/orientation.py) · [Báo cáo khoảng cách](../../../experiments/ext1_visual_error_audit/gap_report.py) · [Báo cáo hướng](../../../experiments/ext1_visual_error_audit/orientation_report.py)

Hai phép kiểm tra độc lập dùng cùng cặp truy vấn và nguồn. Tích vô hướng giữa các tâm được đối chiếu với bảng độ dài theo từng lớp. Giá trị −0,12518 được tái lập từ hai cách tính trên cả 5.000 mẫu bootstrap. Tệp lưu chỉ chứa số liệu tổng hợp, chỉ mục và các biên cũ. Không ghi các vector hiệu chỉnh.
