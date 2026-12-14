# Đầu đọc cố định ưu tiên tâm ảnh đến đâu?

Với cùng 49 patch, đổi query từ CLS cuối sang CLS ban đầu làm khoảng cách trung bình từ vị trí nhận attention tới tâm lưới giảm ở cả 800 / 672 sketch pilot và ở 97,70% / 98,08% photo. Đây là trung bình khoảng cách được gán trọng số theo attention, tính từng head rồi trung bình các head. Đơn vị là khoảng cách giữa hai tâm patch kề nhau.

| Tập | Query CLS cuối Ext-1 / Ext-2 | Query CLS ban đầu Ext-1 / Ext-2 |
|---|---:|---:|
| Sketch | 2,516 / 2,543 | 2,133 / 2,174 |
| Photo | 2,342 / 2,362 | 2,098 / 2,102 |
| 4.096 photo seen | 2,330 | 2,099 |

![Thành phần bán kính chung và các đóng góp của ba thành phần vào mAP](radius.png)

## Dựng đối chứng vị trí từ cùng mốc

Mỗi ảnh và mỗi head có hai phân bố attention chuẩn hóa trên 49 patch. Ở [mỗi bán kính r](../static-spatial-bias/README.md), gọi tổng mới và cũ là m′ᵣ và mᵣ. Gán Δᵢ = log(m′ᵣ / mᵣ) cho mọi patch i ở bán kính này rồi trừ trung bình 49 số. Nếu cộng Δ vào logit cũ và softmax, ta thu đúng tổng mới theo từng bán kính và giữ tỷ lệ cũ giữa các patch cùng bán kính.

1. Gọi A là trung bình Δ theo 4.096 photo seen, riêng cho từng head. Đây là một thay đổi cố định theo vị trí, giống nhau cho mọi ảnh ở cả hai miền.
2. B = Δ − A là phần thay đổi theo bán kính riêng từng ảnh.
3. C bằng chênh lệch logit giữa hai query trừ Δ. C thay phân bố bên trong từng nhóm cùng bán kính. Khi dùng trong softmax, riêng C giữ tổng trọng số cũ của từng nhóm.

Áp dụng đủ tám trường hợp, cộng các số hạng vào logit ban đầu. Tính lại chuẩn hóa theo mốc cho mỗi trường hợp. A chỉ là công cụ phân tích. Đầu đọc cố định đã khóa không cộng bản đồ A, không sử dụng bán kính ở bất kỳ bước tính điểm nào. Các thay đổi vẫn có thể giải thích bằng một xu hướng chung dù công thức không ghi rõ tọa độ.

| Thêm vào logit gốc | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 |
|---|---:|---:|
| Giữ nguyên | 66,835 / 66,080 | 76,662 / 75,984 |
| A | 68,204 / 67,853 | 76,918 / 76,206 |
| B | 67,723 / 66,887 | 76,715 / 76,026 |
| C | 68,225 / 66,575 | 76,814 / 76,053 |
| A + B | 69,150 / 68,602 | 77,006 / 76,291 |
| A + C | 69,449 / 68,139 | 77,074 / 76,263 |
| B + C | 68,314 / 66,795 | 76,825 / 76,154 |
| A + B + C | 69,718 / 68,455 | 77,124 / 76,354 |
| Thay đổi trung bình 49 logit theo vị trí trên mốc | 68,227 / 68,032 | 76,931 / 76,250 |
| Chỉ phần còn lại sau khi trừ trung bình 49 logit | 68,177 / 66,598 | 76,815 / 76,126 |

Hai hàng cuối là phân rã khác, mỗi vị trí có giá trị riêng. Không ép các vị trí cùng bán kính có cùng giá trị. So với chỉ đổi bằng bản đồ trung bình 49 logit, thay toàn bộ query tăng +1,491 [0,292, 2,732] / +0,423 [−1,281, 2,491] điểm ảnh–ảnh và +0,193 [−0,053, 0,456] / +0,105 [−0,168, 0,438] điểm kết hợp.

## Mức tăng và độ phân biệt vị trí

| Thành phần, trung bình qua sáu thứ tự | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 | Chênh lệch khớp nguồn với photo cùng lớp |
|---|---:|---:|---:|
| A, vị trí chung | +1,366 / +1,691 | +0,277 / +0,220 | +0,0003 / +0,0071 |
| B, bán kính riêng | +0,559 / +0,536 | +0,051 / +0,075 | −0,0173 / −0,0197 |
| C, trong cùng bán kính | +0,959 / +0,148 | +0,134 / +0,075 | +0,0108 / +0,0125 |

A đóng góp khoảng 47% / 71% chênh lệch điểm ảnh–ảnh giữa hai query. Khoảng 95% của chính số điểm do A là [0,758, 1,918] / [0,723, 2,739]. Phần B có cả hai khoảng chứa 0. C có khoảng chứa 0 trên Ext-2. Với [độ khớp của attention photo với nét vẽ](../paired-patch-support/README.md), B giảm khả năng phân biệt nguồn, còn C làm tăng khả năng này ở cả hai split. Không dùng tỷ trọng trên để giải thích toàn bộ cải thiện so với B1.

[Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) đã mô tả hạn chế khi vật thể nằm lệch tâm và can thiệp vào cạnh tự chú ý của CLS. Ở đây giữ softmax trên patch ở cả hai đầu so sánh, xác định riêng tác động của query và của phần ưu tiên vị trí chung. Tác dụng lên mAP theo lớp và tác dụng lên độ khớp nét vẽ với ảnh mẫu có thể trái chiều. Không suy ra từ kết quả này rằng tăng ưu tiên tâm là cách làm tổng quát.

[Can thiệp](../../../tf_sbir/spatial_prior_test.py) · [Mã đo](../../../experiments/spatial_prior_test/study.py) · [Ext-1](results/prior-sketchy_1.json) · [Ext-2](results/prior-sketchy_2.json). CLIP ViT-B/32 đóng băng, seed 42, hai T4 Kaggle. 800 / 672 sketch pilot, đủ 17.100 / 12.552 photo gồm các bản trùng. mAP@all / mAP@200. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều phép thử. Chỉ dùng để kiểm tra cơ chế.

```powershell
python -m experiments.spatial_prior_test.verify
python -m experiments.spatial_prior_test.figure
python -m pytest tests/test_spatial_prior_test.py -q
```
