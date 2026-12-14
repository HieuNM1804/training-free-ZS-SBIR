# Vì sao thay đổi cách đọc patch giúp ảnh–ảnh nhiều hơn khi ghép B1?

[Thay tín hiệu thị giác sau khi chặn lần đọc trước](../early-write-ablation/README.md) làm mAP ảnh–ảnh tăng ở hai split đầy đủ. Hai phép tách dưới đây dùng pilot 800 / 672 sketch với tất cả photo. Mục đích là xác định đường truyền thay đổi thứ hạng. Không chọn cấu hình theo các bảng này.

## 1. Thay riêng ở sketch, photo và mốc

Đối chứng dùng cùng gain của LayerNorm cuối và cùng ma trận chiếu. Ba cột nhị phân cho biết có chặn thông điệp patch trước khi tạo đầu đọc thị giác cho sketch, cho photo hoặc cho 4.096 mốc seen. Trong mỗi hàng, cả sketch và photo dùng chung một hệ tọa độ chuẩn hóa. Cột mốc thay cách mã hóa từng mốc, vẫn giữ nguyên tập mốc. Điểm kết hợp dùng đúng các thành phần khác của phương pháp cục bộ.

| Sketch | Photo | Mốc | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 65,682 / 65,822 | 76,517 / 75,881 |
| 0 | 0 | 1 | 65,139 / 65,715 | 76,630 / 75,895 |
| 0 | 1 | 0 | 68,335 / 66,853 | 76,497 / 75,996 |
| 0 | 1 | 1 | 67,791 / 66,663 | 76,601 / 75,990 |
| 1 | 0 | 0 | 65,351 / 65,595 | 76,449 / 75,862 |
| 1 | 0 | 1 | 64,835 / 65,546 | 76,561 / 75,863 |
| 1 | 1 | 0 | 68,326 / 67,199 | 76,451 / 76,033 |
| 1 | 1 | 1 | 67,835 / 67,025 | 76,545 / 76,049 |

Cosine trung bình trước và sau khi chặn ở cùng hệ tọa độ gốc là 0,987 / 0,988 cho sketch và 0,942 / 0,948 cho photo. Mức tăng ảnh–ảnh tập trung ở thay đổi phía photo. Lấy trung bình đóng góp biên qua sáu thứ tự thay đổi, các thành phần cộng đúng bằng hiệu giữa hàng cuối và hàng đầu.

| Nguồn thay đổi | Δ mAP ảnh–ảnh Ext-1 | Δ mAP ảnh–ảnh Ext-2 | Δ mAP kết hợp Ext-1 / Ext-2 |
|---|---:|---:|---:|
| Sketch | −0,148 [−0,584, 0,259] | +0,075 [−0,468, 0,769] | −0,060 / +0,014 |
| Photo | +2,822 [0,638, 5,261] | +1,262 [0,004, 2,808] | −0,017 / +0,145 |
| Mốc | −0,521 [−1,229, 0,246] | −0,133 [−0,764, 0,452] | +0,105 / +0,009 |

Tương tác giữa hai đầu đọc ảnh–ảnh trên hệ tọa độ cũ là +0,322 [0,029, 0,672] / +0,573 [0,080, 1,255]. Việc thay riêng ở sketch có thể có tác dụng khác khi photo đã được đổi. Nghiên cứu này không cho thấy đổi thống kê mốc là nguyên nhân chính của mức tăng ảnh–ảnh.

[Chương trình](../../../experiments/query_domain_intervention/study.py) · [Ext-1](results/domain-sketchy_1.json) · [Ext-2](results/domain-sketchy_2.json)

## 2. Thành phần nào làm giảm mức tăng khi ghép B1?

Giữ nguyên hai đầu đọc ở hàng đầu và hàng cuối bảng trên. Tại mỗi cấu hình, lấy mAP của đầu đọc mới trừ mAP của đối chứng. Cột B bật trung bình cosine B1 và cosine thị giác, nếu tắt thì chỉ dùng cosine thị giác. W nhân độ trùng từ của hai phân bố. C nhân exp(−KL) của hiệp phương sai. Các thành phần B, W, C lấy từ cùng luồng CLIP gốc. Hai đầu đọc có cùng mọi hệ số khi so trong từng hàng.

| B | W | C | Δ mAP Ext-1 | Δ mAP Ext-2 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | +2,153 | +1,203 |
| 0 | 0 | 1 | +2,212 | +1,091 |
| 0 | 1 | 0 | +0,112 | +0,319 |
| 0 | 1 | 1 | +0,120 | +0,297 |
| 1 | 0 | 0 | +1,075 | +0,677 |
| 1 | 0 | 1 | +1,134 | +0,696 |
| 1 | 1 | 0 | +0,020 | +0,150 |
| 1 | 1 | 1 | +0,028 | +0,168 |

Trung bình trên sáu thứ tự thêm B, W, C, phần giảm mức tăng do W là −1,573 [−3,032, −0,274] / −0,691 [−1,737, 0,089] điểm. Phần B là −0,585 / −0,313. Phần C là +0,034 / −0,032. W làm hai đầu đọc gần nhau hơn về mAP, đồng thời làm mAP của mỗi đầu đọc tăng lên. Ví dụ ở Ext-1, khi chỉ thêm W vào ảnh–ảnh, đối chứng tăng từ 65,682 lên 76,033 và đầu đọc mới tăng từ 67,835 lên 76,145. Cần phân biệt thay đổi **lợi ích biên** của đầu đọc mới với thay đổi **điểm tuyệt đối**.

Không thể kết luận từ bảng này rằng W chắc chắn sử dụng cùng thông tin với nhánh ảnh. Một hệ số nhân mạnh cũng có thể làm nhiều đổi hạng nhỏ ở nhánh ảnh không vượt được biên điểm vốn có. Phép đo tiếp theo cần tác động trực tiếp vào đường đọc từ ở phía photo.

[Chương trình](../../../experiments/query_domain_intervention/attenuation.py) · [Ext-1](results/attenuation-sketchy_1.json) · [Ext-2](results/attenuation-sketchy_2.json)

Hai T4 Kaggle, CLIP ViT-B/32 cố định, 601 từ và 4.096 photo seen. Không huấn luyện, không gradient, không đổi ảnh hay thứ tự gallery. Dùng 32 sketch mỗi lớp theo hash như pilot cũ, đủ 17.100 / 12.552 photo gồm mọi bản sao. Khoảng 95% bootstrap theo lớp 5.000 lần, seed 42, chưa hiệu chỉnh nhiều phép thử. Chỉ chẩn đoán trên hai split Sketchy.

```powershell
python -m experiments.query_domain_intervention.verify
```
