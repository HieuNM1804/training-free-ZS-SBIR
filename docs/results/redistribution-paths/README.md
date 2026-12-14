# Tách hai tác động của việc bỏ tự chú ý ở CLS

[Is CLIP Cross-Eyed?, mục 5.2](https://arxiv.org/html/2604.05971v1) đưa attention của CLS lên chính nó về 0 rồi chuẩn hóa lại trên patch. [Đối chứng toàn tập](../cls-redistribution-control/README.md) cho thấy thao tác này (AR) tăng mạnh mAP ảnh–ảnh. Có hai thay đổi đồng thời. Có thể tắt riêng từng thay đổi và giữ mọi đầu vào khác.

## Can thiệp trên cùng một lần chạy CLIP

Trong block 12, gọi α là khối lượng tự chú ý của một head, c là value của CLS và p là trung bình các value patch theo softmax riêng trên 49 patch. Bỏ bias V ra khỏi cả c lẫn p và cộng lại đúng một lần sau khi ghép head, cùng bias đầu ra và đường residual. Khi đó head gốc ghi αc + (1−α)p. Bỏ tự truyền cho (1−α)p. Chỉ khuếch đại patch cho αc+p. Làm cả hai cho p. Hai điều kiện giữa là can thiệp vào thông điệp, tổng hệ số có thể khác 1.

Lặp bốn điều kiện đó cho query CLS gốc và query cố định, mỗi trường hợp giữ hoặc bỏ MLP cuối. Vẫn áp dụng ln_post, phép chiếu và chuẩn hóa L2. Không text hay mốc. Đã đối chiếu bốn đầu mút có MLP với cách tính attention độc lập ở lần chạy toàn tập. Sai khác AP trung bình tuyệt đối dưới 0,000001 trên thang 0–1.

## mAP cao hơn dù hai tâm xa hơn

Đo mAP trên pilot cố định 32 sketch mỗi lớp (800 / 672) với đầy đủ 17.100 / 12.552 photo. Đo hai đại lượng hình học trên toàn bộ 14.179 / 12.694 sketch và mọi photo. Khoảng cách là chuẩn Euclid giữa trung bình hai miền sau chuẩn hóa từng vector. Tỷ trọng chung là phương sai điểm của truy vấn trung bình trên gallery chia cho trung bình phương sai điểm của từng truy vấn. Đó là phần bình phương chênh lệch điểm do ưu tiên photo chung giữa các sketch. Cả hai chỉ dùng sau khi tính biểu diễn.

| Query, giữ MLP | Thông điệp | mAP Ext-1 / Ext-2 | Khoảng cách hai tâm | Tỷ trọng chung (%) |
|---|---|---:|---:|---:|
| Gốc | Gốc | 30,198 / 36,110 | 0,4910 / 0,4932 | 77,89 / 73,87 |
| Gốc | Bỏ tự truyền | 42,117 / 48,706 | 0,5395 / 0,5466 | 61,73 / 59,14 |
| Gốc | Khuếch đại patch | 40,961 / 47,862 | 0,4494 / 0,4587 | 71,81 / 66,22 |
| Gốc | AR | 48,379 / 55,473 | 0,4905 / 0,5026 | 60,29 / 56,29 |
| Cố định | Gốc | 51,947 / 50,074 | 0,4429 / 0,4657 | 48,15 / 47,55 |
| Cố định | Bỏ tự truyền | 57,889 / 57,810 | 0,4607 / 0,4810 | 42,95 / 41,45 |
| Cố định | Khuếch đại patch | 56,018 / 57,088 | 0,4011 / 0,4216 | 53,54 / 48,80 |
| Cố định | AR | 60,028 / 62,250 | 0,4230 / 0,4415 | 49,28 / 44,69 |

Ở query gốc, trung bình theo hai thứ tự thêm, bỏ tự truyền đóng góp +9,669 [7,840, 11,514] / +10,103 [7,595, 12,632] điểm, khuếch đại patch đóng góp +8,512 [6,552, 10,539] / +9,260 [7,006, 11,497]. Tương tác là −4,501 / −4,985 điểm, nên cộng hai hiệu ứng đơn lẻ sẽ đếm thừa. Khi bỏ MLP, mức tăng tổng của AR vẫn còn +15,950 / +15,839 điểm.

Riêng việc bỏ tự truyền khiến hai tâm cách xa hơn và đồng thời cải thiện mAP ở cả hai query, cả hai split. Với query cố định, khuếch đại patch sau khi đã bỏ tự truyền làm tăng tỷ trọng chung và vẫn tăng mAP. Cả khoảng cách hai tâm lẫn tỷ trọng chung đều không đủ để chọn phép can thiệp. Cần đo xem phần phân biệt đúng tăng thế nào so với ưu thế của photo gây nhiễu.

[Mã phân rã](../../../tf_sbir/redistribution_paths.py) · [Thiết kế](../../../experiments/redistribution_paths/study.py) · [16 điều kiện Ext-1](results/path-sketchy_1.json) · [Ext-2](results/path-sketchy_2.json). Kaggle T4, seed 42, 5.000 lần lấy mẫu lại theo lớp, khoảng 95% chưa hiệu chỉnh. Cùng split, mAP@all / mAP@200 và mọi bản trùng như bộ chấm chính. Không dùng pilot làm kết quả toàn tập.

```powershell
python -m experiments.redistribution_paths.verify
python -m pytest tests/test_redistribution_paths.py -q
```
