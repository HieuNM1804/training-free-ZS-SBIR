# CLS bắt đầu gây bất lợi cho lần đọc cuối ở đâu?

[Đối chứng trước](../last-query-specificity/README.md) cho thấy chỉ dùng CLS trước block 11 cũng đạt gần mức chặn có chọn lọc tín hiệu patch. Ở đây giữ **cùng bộ key và value** ở đầu block 12, bao gồm key của chính CLS. Thay riêng vector query bằng phép chiếu Q của block 12 áp dụng sau LayerNorm của block 12 lên 23 trạng thái CLS trên cùng một lần chạy ảnh gốc. Mốc 0 lấy CLS đã cộng vị trí và qua ln_pre, trước mọi tương tác với ảnh. Mỗi block 1–11 cho hai mốc, ngay sau attention và ngay sau MLP, cả hai đều đã cộng residual.

Ở mỗi mốc so sánh query của từng ảnh với một query cố định chung cho sketch và photo, lấy trung bình từ 4.096 photo seen đã chốt. Tương tự các [đối chứng trước](../last-query-specificity/README.md), từng trạng thái dùng cùng quy tắc chiếu tín hiệu patch, tính tâm và nghịch căn hiệp phương sai có điều chuẩn riêng bằng 4.096 mốc rồi so cosine. Không đưa trạng thái thử nghiệm trở lại luồng chính. Đo toàn bộ quỹ đạo để kiểm tra thời điểm, không chọn vị trí theo cực đại.

![mAP khi thay thời điểm lấy CLS](timing.png)

| Nguồn CLS | Ext-1 từng ảnh / cố định | Ext-2 từng ảnh / cố định |
|---|---:|---:|
| Đầu vào | 69,069 / 69,069 | 67,811 / 67,811 |
| Sau MLP 9 | 69,250 / 69,076 | 67,981 / 67,797 |
| Sau attention 10 | 69,563 / 69,249 | 68,258 / 68,096 |
| Sau MLP 10 | 67,860 / 67,542 | 67,745 / 67,622 |
| Sau attention 11 | 67,637 / 68,029 | 66,992 / 67,444 |
| Sau MLP 11 | 65,682 / 67,234 | 65,822 / 65,758 |

## Hai kết quả giới hạn cách giải thích

- Đi qua MLP 10 làm mAP giảm 1,703 / 0,513 điểm khi query thay đổi theo từng ảnh, giảm 1,707 / 0,474 điểm khi query cố định. Hiệu hai mức thay đổi là +0,004 [−0,189, 0,201] / −0,040 [−0,205, 0,122]. Như vậy một dịch chuyển chung của query tại bước này cũng tái hiện được phần lớn sụt giảm quan sát được.
- Đi qua MLP 11 làm mAP của query theo từng ảnh giảm 1,954 [−3,692, −0,372] / 1,170 [−2,098, −0,468] điểm. Tác động của cả block 11 vượt phần do đổi query chung trên Ext-1 khoảng 1,870 điểm nhưng trên Ext-2 chỉ 0,059 điểm. Chưa đủ cơ sở quy toàn bộ bất lợi cho việc CLS mang nội dung riêng của ảnh.

Dùng query ở mốc 0 thay cho query gốc sau block 11 tăng 3,387 [0,719, 6,091] / 1,989 [−1,226, 6,180] điểm. So với đọc từ cuối block 10, chênh lệch là +1,209 [0,294, 2,169] / +0,066 [−1,835, 2,262]. **Query giống nhau vẫn cho attention khác nhau theo ảnh** vì các key phụ thuộc nội dung. Những số này chỉ đo đầu đọc thông điệp patch của block 12. Không thể suy ra MLP 10 hoặc 11 làm giảm chất lượng toàn bộ CLIP.

Mỗi split có một truy vấn thay đổi AP do số học float32 giữa hai cách tạo query đầu vào về lý thuyết giống hệt nhau. Chênh lệch AP tối đa 0,000034 trên thang 0–1, precision trùng mọi dòng. Khi đối chiếu ba điểm cuối với lần chạy trước, độ lệch mAP trung bình dưới 0,00001 điểm, P tối đa lệch một ảnh ở ngưỡng.

[Ext-1](results/timing-sketchy_1.json) · [Ext-2](results/timing-sketchy_2.json) · [Hàm đọc](../../../tf_sbir/query_depth_timing.py) · [Chấm](../../../experiments/query_depth_timing/study.py). Pilot 32 sketch mỗi lớp, tổng 800 / 672 và đủ 17.100 / 12.552 photo, giữ mọi dòng trùng. CLIP ViT-B/32 đóng băng, seed 42, Kaggle T4. mAP@all / mAP@200, khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều so sánh. Thăm dò không đổi cấu hình đã khóa.

```powershell
python -m experiments.query_depth_timing.verify
python -m experiments.query_depth_timing.figure
python -m pytest tests/test_query_depth_timing.py -q
```
