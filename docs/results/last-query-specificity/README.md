# Từng ảnh có cần một query CLS riêng ở block cuối?

Chặn thông điệp patch vào CLS ở block 11 làm cho query của block 12 bớt khác nhau giữa các ảnh. Nếu thay đổi chỉ do một dịch chuyển chung, áp dụng một vector cố định cho mọi ảnh phải khôi phục được mức tăng. Hai pilot không ủng hộ giải thích đó. Tuy nhiên đọc thẳng từ CLS trước block 11 cũng hiệu quả, đặt ra câu hỏi liệu có cần đúng phép can thiệp này.

## Tách thay đổi riêng và thay đổi chung

Gọi q là vector query của CLS khi đọc 49 patch ở block cuối, ghép 12 head trước tích vô hướng với key. Gọi q′ là query nếu CLS không nhận tổng thông điệp patch của block 11. Luôn giữ key và value của mọi token gốc, kể cả key CLS. Từ 4.096 mốc photo seen không nhãn tính a = mean(q), b = mean(q′), d = b − a. Các vector so sánh bằng nhau về số chiều. Phân rã thay đổi thành d cố định và r = (q′ − b) − (q − a) riêng theo ảnh. Tất cả các hàng dùng cùng phép chiếu tại đầu ra và cùng quy tắc chuẩn hóa vector thị giác theo mốc. Không dùng trung bình trên tập đánh giá.

| Query dùng tại block 12 | mAP ảnh–ảnh Ext-1 | Ext-2 | Trúng mẫu top 10 Ext-1 / Ext-2 |
|---|---:|---:|---:|
| q gốc | 65,682 | 65,822 | 24 / 14 |
| q′ sau khi chặn | 67,824 | 67,046 | 25 / 19 |
| q + d, chỉ phần chung | 65,471 | 66,030 | 20 / 13 |
| q + r, chỉ phần riêng | 67,885 | 66,834 | 28 / 21 |
| q + d − r, đảo phần riêng | 59,614 | 64,148 | 13 / 13 |
| Dùng cùng query a | 67,234 | 65,758 | 26 / 18 |
| Dùng cùng query b | 67,180 | 66,008 | 26 / 19 |
| Tạo query từ CLS trước block 11 | 67,860 | 67,745 | 30 / 23 |
| Query bằng 0, attention đều trên 50 token | 44,005 | 44,277 | 20 / 11 |

So với dùng b cố định, q′ tăng 0,644 [0,137, 1,242] / 1,038 [0,475, 1,633]. Một query cố định vẫn có thể chọn vị trí khác nhau vì key ở mỗi ảnh khác nhau. Query cố định a tốt hơn phân bố đều ở cả 25 và 21 lớp. So q′ với CLS trước block 11 cho −0,036 [−0,845, 0,764] / −0,698 [−1,678, 0,197]. Chưa có bằng chứng phải chặn đúng thông điệp mới tăng điểm. Kết quả có thể phù hợp với giả thuyết nội dung của CLS quá muộn dẫn đến chọn patch ít phù hợp cho so khớp.

## Thay đổi hình học query trên toàn bộ ảnh

Đặt x = q − a, y = q′ − b. Tỷ số dưới đây là E‖y‖² / E‖x‖². Mẫu số và tử số đo quanh hai tâm mốc khác nhau. Đó không phải tỷ lệ giảm khoảng cách giữa hai miền hoặc phương sai sau khi trừ trung bình của tập test. Tỷ phần hướng kính là trung bình của bình phương cosine giữa r và x, tính theo từng ảnh.

| Miền | E‖x‖ Ext-1 / Ext-2 | E‖y‖ Ext-1 / Ext-2 | Tỷ số bình phương | Tỷ phần hướng kính |
|---|---:|---:|---:|---:|
| Sketch | 8,439 / 8,363 | 5,634 / 5,648 | 0,446 / 0,456 | 0,567 / 0,557 |
| Photo | 9,835 / 9,706 | 4,510 / 4,556 | 0,211 / 0,219 | 0,781 / 0,772 |
| Ảnh mốc | 9,685 | 4,404 | 0,207 | 0,785 |

Mọi ảnh trong các lần chạy này có ‖y‖ < ‖x‖. Bên photo, độ dài sụt mạnh hơn và thay đổi bám sát hướng về tâm hơn. Việc thay đổi chủ yếu theo hướng kính trong không gian query 768 chiều không mâu thuẫn với [thay đổi hướng trên 49 logit đã trừ trung bình](../last-query-geometry/README.md). Bản đồ từ query sang logit phụ thuộc key riêng của ảnh, rồi còn bước trừ trung bình trên các vị trí. Hai tỷ lệ không đo trên cùng một mặt cầu.

[Mã tính](../../../tf_sbir/last_query_specificity.py) · [Mã chấm](../../../experiments/last_query_specificity/study.py) · [Ext-1](results/specificity-sketchy_1.json) · [Ext-2](results/specificity-sketchy_2.json).

Chỉ chẩn đoán, không lấy một hàng để đổi bản khóa. Hai T4 Kaggle, CLIP ViT-B/32 đóng băng, seed 42. Thống kê trên 14.179 / 12.694 sketch và 17.100 / 12.552 photo. mAP trên pilot cố định 800 / 672 sketch với toàn bộ photo bao gồm mọi bản trùng. Khoảng bootstrap 95% lấy mẫu lại theo lớp 5.000 lần, không hiệu chỉnh nhiều phép thử.

```powershell
python -m experiments.last_query_specificity.verify
python -m pytest tests/test_last_query_specificity.py -q
```
