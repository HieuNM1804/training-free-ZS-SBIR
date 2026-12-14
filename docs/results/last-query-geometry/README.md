# CLS có đổi vị trí ưu tiên hay chỉ làm attention sắc hơn?

Khi chặn thông điệp patch của block 11 trên đường tạo **query** của CLS ở block 12, giữ nguyên mọi key và value, vị trí patch có điểm cao nhất đổi ở khoảng 21% số head bên sketch và 33% bên photo. Độ lớn thay đổi hệ số chú ý vào patch của photo cũng cao hơn. Các phép đo bao gồm mọi ảnh ở hai split Sketchy. Thử nghiệm xếp hạng bên dưới là pilot riêng để xem yếu tố nào ảnh hưởng tới mAP.

## Tách độ lớn và hướng

Trong mỗi head, gọi m là tổng attention của CLS dành cho 49 patch. Trừ trung bình của 49 logit so với patch rồi viết vector còn lại thành σu, với σ là căn trung bình bình phương và u có trung bình bình phương bằng 1. Không dùng logit tự chú ý trong σ. Trọng số khôi phục đúng bằng m softmax(σu). Mỗi đại lượng có hai giá trị, lấy từ query ban đầu hoặc query khi chặn thông điệp trước. Kể cả key của CLS vẫn giữ nguyên.

Viết Δ là hiệu hai trạng thái và dấu gạch ngang là trung bình. Đổi logit đã trừ trung bình được tách chính xác thành Δσ ū + σ̄ Δu. Hai số hạng trực giao vì ‖u₀‖ = ‖u₁‖. Như vậy có thể đo lượng dịch chuyển do đổi hướng sau khi tách tác động chỉ thay độ sắc. Nếu một vector phẳng, dùng hướng bên kia với độ lớn 0 ở phía phẳng. Trường hợp cả hai phẳng vẫn cho phân bố đều.

| Thống kê trung bình trên mọi ảnh và head | Sketch Ext-1 / Ext-2 | Photo Ext-1 / Ext-2 |
|---|---:|---:|
| m gốc | 0,516 / 0,514 | 0,502 / 0,496 |
| m sau khi chặn | 0,555 / 0,549 | 0,600 / 0,588 |
| Thay đổi σ | −0,0083 / −0,0082 | −0,0034 / +0,0007 |
| Cosine hai hướng u | 0,984 / 0,985 | 0,945 / 0,945 |
| Đổi patch đứng đầu | 21,58% / 21,26% | 33,08% / 32,51% |
| Phần bình phương dịch chuyển do hướng | 82,43% / 83,07% | 81,17% / 81,81% |

Hàng cuối là tỷ lệ của hai tổng trên các head và ảnh. Không diễn giải nó như tỷ lệ cải thiện mAP. Cosine giữa hai hướng lớn vẫn có thể đi cùng thay đổi ngôi đầu khi nhiều vị trí gần bằng điểm.

So với phân bố vị trí mà CLS vừa đọc ở block 11, cosine sau khi trừ thành phần đều của phân bố ở block 12 thay đổi −0,0058 / −0,0066 trên sketch và +0,0265 / +0,0237 trên photo. Phía block 11 lấy trung bình trọng số mọi head rồi chuẩn hóa, phía block 12 lấy trung bình phân bố có điều kiện trên patch. Phép đo không yêu cầu hai head có cùng số thứ tự đóng vai trò tương ứng. [DeepViT](https://arxiv.org/abs/2103.11886) đã phân tích hiện tượng attention lặp lại giữa các tầng. Dấu thay đổi ở hai miền khác nhau khiến cách lý giải đơn thuần bằng giảm lặp vị trí chưa đủ ở đây.

## Ảnh hưởng tới thứ hạng

Thay lần lượt m, σ và u bằng giá trị khi chặn. Tính đủ tám tổ hợp. Mỗi cấu hình chiếu thông điệp qua phần tuyến tính của đầu đọc cuối, chuẩn hóa theo đúng 4.096 photo seen và lấy cosine. Giữ nguyên mọi siêu tham số. Chỉ đo nhánh ảnh–ảnh. Dấu 1 là lấy thành phần sau khi chặn.

| m σ u | mAP Ext-1 | mAP Ext-2 |
|---|---:|---:|
| 0 0 0 | 65,682 | 65,822 |
| 0 0 1 | 67,132 | 66,199 |
| 0 1 0 | 65,889 | 66,114 |
| 0 1 1 | 67,444 | 66,511 |
| 1 0 0 | 66,390 | 66,326 |
| 1 0 1 | 67,675 | 66,728 |
| 1 1 0 | 66,433 | 66,687 |
| 1 1 1 | 67,824 | 67,046 |

Trung bình đóng góp biên của từng thành phần trên cả sáu thứ tự thay đổi. Các đóng góp trong từng truy vấn cộng đúng bằng chênh lệch AP giữa hai đầu.

| Thành phần | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng attention dành cho patch | +0,543 [−0,401, 1,549] | +0,530 [0,074, 1,024] |
| Độ lớn logit | +0,178 [−0,139, 0,536] | +0,316 [−0,164, 0,967] |
| Hướng của logit theo vị trí | +1,420 [0,463, 2,484] | +0,379 [−0,035, 0,891] |
| Toàn bộ thay đổi query | +2,142 [0,114, 4,342] | +1,224 [0,103, 2,686] |

Thay độ lớn logit không tái hiện hết mức tăng. Vai trò của từng thành phần khác nhau theo split. Các cột trên cũng bao gồm việc ma trận chuẩn hóa theo photo seen thay đổi cùng đầu đọc. Chưa tách vai trò của thay đổi mốc trong bảng này.

[Công thức](../../../tf_sbir/last_query_geometry.py) · [Mã chạy](../../../experiments/last_query_geometry/study.py) · [Ext-1](results/geometry-sketchy_1.json) · [Ext-2](results/geometry-sketchy_2.json). Hai T4 Kaggle, seed 42, ViT-B/32 cố định, không huấn luyện hoặc gradient, không thay pixel. Đo thống kê trên 14.179 / 12.694 sketch và 17.100 / 12.552 photo, gồm mọi bản trùng. Đo mAP trên pilot 800 / 672 sketch và đủ gallery gốc. Khoảng bootstrap 95% lấy mẫu lại theo lớp, 5.000 lần, không hiệu chỉnh lựa chọn. Đây là chẩn đoán trên Sketchy, không dùng kết quả để chọn cấu hình cho TU.

```powershell
python -m experiments.last_query_geometry.verify
python -m pytest tests/test_last_query_geometry.py -q
```
