# Chỉ cần co vector về tâm hay phải đổi đúng hướng?

Biến được đo là query 768 chiều mà CLS dùng để đọc các patch trong block 12. Gọi q là query gốc của ảnh. Để tính q′, sao chép CLS vào block 11, bỏ riêng tổng có trọng số của 49 value patch trong lần cập nhật CLS, sau đó đi qua MLP 11 và phép tạo query của block 12. Giữ key và value của luồng gốc. Cả hai query chỉ cần ảnh hiện tại. Không có hướng đến ảnh đích, nhãn lớp hay tâm gallery.

Tính hai tâm a, b từ 4.096 photo seen theo hai đường tương ứng. Viết q = a + r u và q′ = b + s v với u, v là vector đơn vị. Khoảng cách và góc dưới đây dùng r, s và arccos(u·v), không đo góc của embedding retrieval cuối. Thực hiện cả tám tổ hợp thay tâm, bán kính và hướng. Mỗi điều kiện dùng cùng quy tắc chuẩn hóa riêng theo mốc và cosine trên thông điệp patch.

| Nhóm | Trung bình s/r | Góc trung bình | Phân vị 5–95% |
|---|---:|---:|---:|
| Mốc seen | 0,463 | 54,62° | 42,98°–66,37° |
| Sketch Ext-1 | 0,672 | 38,28° | 31,57°–45,45° |
| Sketch Ext-2 | 0,678 | 37,50° | 31,37°–44,53° |
| Photo Ext-1 | 0,467 | 54,40° | 41,15°–65,92° |
| Photo Ext-2 | 0,478 | 53,31° | 40,88°–65,04° |

## Đổi góc bằng nhau nhưng đi theo hướng khác

Đặt c = u·v và t = v − c u. Phép đổi của mạng dùng v = c u + t. Đối chứng ngược dùng c u − t. Đối chứng hoán vị dịch vòng 137 tọa độ của t, loại phần song song với u và t rồi đặt lại độ dài bằng ‖t‖. Cả hai giữ nguyên b, s, góc với u. Không có trường hợp suy biến trong dữ liệu. Sai lệch độ dài đơn vị và cosine dưới 0,000001.

| Query | mAP ảnh–ảnh Ext-1 | Ext-2 |
|---|---:|---:|
| a + r u, gốc | 65,682 | 65,822 |
| b + r u | 65,471 | 66,030 |
| a + s u | 67,458 | 66,238 |
| a + r v | 67,741 | 67,193 |
| b + s u | 67,310 | 66,487 |
| b + r v | 67,680 | 67,411 |
| a + s v | 67,885 | 66,834 |
| b + s v, thay đủ | 67,824 | 67,046 |
| b + 0,454586 r u, hệ số RMS từ mốc | 67,119 | 66,292 |
| Cùng góc, hoán vị | 67,248 | 66,472 |
| Cùng góc, ngược hướng | 66,784 | 65,833 |

So với hoán vị, hướng của mạng hơn 0,576 [0,163, 0,995] / 0,574 [0,077, 1,106] điểm. So với ngược hướng, chênh lệch là +1,040 [0,240, 1,877] / +1,213 [0,314, 2,343]. Giữ u, b và thay tỷ lệ RMS chung bằng s riêng từng ảnh chỉ hơn 0,191 / 0,195 điểm với cả hai khoảng 95% chứa 0.

| Đóng góp trung bình qua 6 thứ tự thay đổi | Ext-1 | Ext-2 |
|---|---:|---:|
| Tâm | −0,126 [−0,499, 0,252] | +0,218 [−0,078, 0,511] |
| Bán kính | +0,971 [0,198, 1,870] | +0,034 [−0,310, 0,397] |
| Hướng | +1,297 [0,004, 2,681] | +0,973 [0,103, 2,091] |

Hai can thiệp chồng lấn. Giữ tâm a, tương tác giữa đổi hướng và đổi độ dài là −1,631 / −0,775 điểm. Không cộng hai mức tăng riêng rẽ. Đổi đúng hướng có ích so với hai đối chứng cùng góc, nhưng chưa chứng minh phải làm đúng phép chặn ở block 11. [Dùng CLS sớm hơn](../last-query-specificity/README.md) cũng có hiệu quả. Tất cả kết quả này là cho nhánh ảnh–ảnh.

[Ext-1](results/radius-sketchy_1.json) · [Ext-2](results/radius-sketchy_2.json) · [Can thiệp](../../../tf_sbir/centered_query_controls.py) · [Chấm](../../../experiments/centered_query_controls/study.py). Pilot cố định 800 / 672 sketch, đủ 17.100 / 12.552 photo gồm mọi bản trùng. CLIP ViT-B/32 đóng băng, seed 42, hai T4 Kaggle. mAP@all / mAP@200. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều phép thử. Không chọn lại cấu hình chuyển giao.

```powershell
python -m experiments.centered_query_controls.verify
python -m pytest tests/test_centered_query_controls.py -q
```
