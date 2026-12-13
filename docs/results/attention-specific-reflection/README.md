# Phần attention nào làm thay đổi truy hồi sketch–photo?

Phản chiếu theo phần được attention chọn và theo trung bình 49 patch tạo chênh lệch lớn khi dùng cosine CLS–CLS. Phần lớn chênh lệch biến mất sau khi đưa B1 vào. Một cách thay thế vector ảnh–ảnh dùng chung vị trí giữa các head tăng mAP trên hai split Sketchy. Khi chuyển sang TU-Berlin, điểm giảm 0,102 so với phương pháp đã khóa trước đó.

## Giao thức và kết quả đầy đủ

Dùng [B1 và phản chiếu CLS](../layernorm-fiber/README.md) với 601 từ, β = 10 cho phân bố và β = 30 cho vector text. Đối chứng chấm lại trùng từng AP và Precision với bản lưu gốc. Cấu hình mới chỉ thay biểu diễn patch cho cosine ảnh–ảnh. Mỗi head giữ tổng trọng số cho các patch. Cả 12 head dùng chung phân bố vị trí bằng trung bình các phân bố có điều kiện của chính ảnh. Mỗi head vẫn có 49 vector value riêng. Tổng qua từng vị trí sau đó đi qua ma trận đầu ra attention, phép chiếu thị giác và chuẩn hóa theo 4.096 photo seen. Các vị trí và vector đều lấy từ một lần mã hóa ảnh gốc.

| Phương pháp | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 |
|---|---:|---:|---:|
| Đối chứng phản chiếu | 76,104 / 80,029 | 75,256 / 73,295 | 74,437 / 78,395 |
| Thay cách chuẩn hóa bằng OAS | 76,110 / 80,103 | 75,497 / 73,518 | Chưa đo |
| Dùng chung vị trí, chuẩn hóa cũ | 76,211 / 80,137 | 75,230 / 73,306 | Chưa đo |
| Dùng chung vị trí và OAS | **76,254 / 80,266** | **75,400 / 73,510** | **74,335 / 78,362** |
| Thay đổi mAP của hàng cuối | +0,150 | +0,144 | −0,102 |
| Khoảng 95% theo lớp, 5.000 lần | [−0,195, +0,490] | [−0,370, +0,675] | [−0,921, +0,555] |
| Số lớp tăng | 14/25 | 13/21 | 19/30 |

Chọn bằng trung bình hai pilot Sketchy, sau đó yêu cầu đạt ít nhất 75 trên hai split đầy đủ và vượt trung bình của đối chứng. Chốt tại `bb7b8f8` trước khi chấm TU. Dùng cả 14.179 / 12.694 / 2.130 sketch, cùng 17.100 / 12.552 / 27.262 photo theo thứ tự chính thức, bao gồm 12 / 47 / 400 dòng trùng. Một ảnh mốc trùng byte với ảnh đánh giá. Giữ nguyên tất cả. TU đã được xem trong nghiên cứu trước, nên đây là kiểm tra chuyển bộ lặp lại. [Quyết định](results/consensus-lock.json) · [Ext-1](results/consensus-sketchy_1.json) · [Ext-2](results/consensus-sketchy_2.json) · [TU](results/consensus-tuberlin.json) · [Mã chấm](../../../experiments/attention_specific_reflection/consensus.py)

### Vì sao kiểm tra chuẩn hóa riêng

Khi ghép vector 512 chiều với một bản sao, giá trị riêng trung bình của ma trận hiệp phương sai tính theo số chiều thay đổi tương đối với các trị riêng khác 0. Dùng trực tiếp trung bình này làm hệ số cộng vào đường chéo có thể tạo lợi ích giả. Trên pilot Ext-2, ghép bản sao làm tăng 0,100 mAP. Giữ tổng trị riêng chia cho 512 làm thay đổi này biến mất. Cùng số chiều, ước lượng OAS dùng độ phân tán phổ của các mốc để đặt mức co về ma trận đẳng hướng. Hệ số ρ là 0,01595 với patch gốc và 0,01454 với phân bố chung. Công thức có sẵn trong [Chen và cộng sự, định lý 3, phương trình 23](https://arxiv.org/pdf/0907.4698). Tính chất tối ưu của ước lượng trong mô hình Gaussian chưa được chứng minh cho truy hồi ở đây. [Mã kiểm soát](../../../experiments/attention_specific_reflection/shrinkage.py) · [Pilot Ext-1](results/shrinkage-sketchy_1.json) · [Pilot Ext-2](results/shrinkage-sketchy_2.json)

## Chẩn đoán hướng ẩn của MLP

Trong mỗi head, gọi t là tổng attention của CLS dành cho 49 patch và p là phân bố có điều kiện trên 49 vị trí. Ở các thông điệp sau, thay p trong phép tính tổng có trọng số, giữ t và value. Gọi m là thông điệp gốc, U dùng phân bố đều, A dùng trung bình p của 12 head và A′ dùng cùng trung bình đã dịch vòng 17 vị trí. Ta có m = U + (A − U) + (m − A).

Lần lượt chọn một phần x của m, chiếu h − x vào không gian ẩn đã bỏ hướng MLP gốc, lấy đó làm trục phản chiếu. Trong phép đo ghép cặp, giữ hướng tiếp tuyến của dịch chuyển mới và đặt chiều dài dây cung bằng đúng chiều dài phản chiếu CLS ban đầu trên cùng ảnh. Kiểm tra hai đầu ra khi cố định MLP và độ dài dây cung tương đối, sai số lớn nhất 5,73 × 10⁻⁶. Khi tính B2 chỉ can thiệp một bên, phía kia giữ CLIP gốc. Khi ghép B1, phía kia giữ phép phản chiếu mặc định. [Công thức](../../../tf_sbir/attention_specific_reflection.py) · [Chấm đủ](../../../experiments/attention_specific_reflection/full.py)

| Phần x khi đổi sketch | B2 Ext-1 | B2 Ext-2 | Có B1 Ext-1 | Có B1 Ext-2 |
|---|---:|---:|---:|---:|
| U, phần đều | 28,075 | 33,024 | 76,130 | 75,145 |
| m − U, phần chọn lọc | 30,484 | 37,071 | 76,122 | 75,342 |
| m − A, phần riêng từng head | 30,817 | 36,979 | 76,129 | 75,373 |
| m − A′, phá tương ứng vị trí | 30,474 | 36,995 | 76,123 | 75,364 |

Với B2, phần chọn lọc so với phần đều cho +2,409 [1,647, 3,221] và +4,047 [2,704, 5,537]. Khi ghép B1, chênh lệch tương ứng là −0,008 [−0,409, 0,422] và +0,197 [−0,422, 0,834]. Khi đổi photo, hai chênh lệch trên B2 chỉ còn +0,166 / +0,795. Đối chứng phá tương ứng vị trí gần bằng phần chọn lọc. Dữ liệu ủng hộ sự nhạy cảm đặc biệt với phần đều của sketch. Chưa đủ bằng chứng để quy lợi ích cho việc định vị đúng vùng đối tượng của từng head. [Đủ Ext-1](results/contrast-full-sketchy_1.json) · [Đủ Ext-2](results/contrast-full-sketchy_2.json)

Đóng góp có thể kiểm tra tiếp là độ nhạy của đường MLP với các phần khác nhau của cùng thông điệp, khi cố định hai đầu ra trực tiếp và góc can thiệp. Phép phân rã token và head có tiền lệ trong [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916). Các kết quả truy hồi chưa chứng minh lợi ích ổn định của cơ chế mới. Chạy lệnh sau để xác minh nguồn, mốc, thứ tự, số liệu từng truy vấn, khoảng ghép cặp và quyết định chọn cấu hình.

```powershell
python -m experiments.attention_specific_reflection.verify
```
