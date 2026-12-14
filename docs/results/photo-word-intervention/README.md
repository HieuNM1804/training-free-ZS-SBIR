# Có nên thay cách photo đọc từ cùng lúc với thay đổi thị giác?

[Phép tách theo miền](../query-domain-intervention/README.md) cho thấy phần tăng mAP ảnh–ảnh nằm chủ yếu ở phía photo và giảm khi nhân độ trùng từ. Kiểm tra giả thuyết rằng cách đọc mới ở photo cần được dùng cả khi tính phân bố từ. Kết quả pilot không ủng hộ giả thuyết này.

## Thử nghiệm

Giữ nguyên mọi biểu diễn của sketch. Giữ nguyên điểm hình học của [cấu hình khóa](../early-write-ablation/README.md) trong các so sánh chính. Khi tính từ của photo, chỉ thay query của CLS ở block cuối bằng query được tạo khi chặn thông điệp patch vào CLS ở block trước. Key và value của cả 50 token giữ nguyên. Tính lại tổng attention, phần tự chú ý, phép phản chiếu, MLP và phân bố từ. Không dùng nhãn hay ảnh khác để tạo sự thay đổi. Kiểm tra riêng trường hợp đổi phân bố giữa các vị trí nhưng giữ tổng trọng số cho patch của mỗi head.

| Nguồn xác suất từ photo | mAP Ext-1 / Ext-2 | Trượt Ext-1 / Ext-2 | Trúng mẫu top 10 Ext-1 / Ext-2 |
|---|---:|---:|---:|
| Cũ | 76,545 / 76,049 | 57 / 37 | 20 / 17 |
| Đổi query | 76,328 / 75,931 | 58 / 35 | 20 / 20 |
| Chỉ đổi vị trí | 76,464 / 75,991 | 56 / 36 | 21 / 19 |
| Thứ tự mới, dãy xác suất cũ | 76,400 / 75,848 | 56 / 36 | 20 / 17 |
| Thứ tự cũ, dãy xác suất mới | 76,436 / 76,098 | 58 / 35 | 20 / 20 |

Dùng query mới làm đổi từ đứng đầu ở 8,71% / 8,24% photo. Xác suất lớn nhất trung bình tăng 0,629 → 0,649 / 0,672 → 0,676. Thay riêng thứ tự từ làm mAP giảm 0,146 [0,020, 0,300] / 0,201 [0,025, 0,401]. Thay cả query làm mAP giảm 0,218 [0,021, 0,422] / 0,118 [−0,237, 0,524]. Khi dùng cả cosine thị giác cũ, thay query của nhánh từ cũng làm mAP giảm 0,146 / 0,153. Độ tự tin lớn hơn không chứng minh một photo giải thích tốt hơn cho sketch. Chưa xác định riêng tác động của phép phản chiếu trong phản hồi này.

Không đạt điều kiện tăng mAP trên cả hai split, không đưa sang TU. Thử trên 800 / 672 sketch theo hash dùng trước, đủ 17.100 / 12.552 dòng photo mặc dù có ảnh giống nhau. Hai T4 Kaggle, seed 42, bootstrap 5.000 lần theo lớp trên pilot thăm dò, chưa hiệu chỉnh nhiều phép thử. CLIP ViT-B/32 đóng băng, không gradient, một ảnh gốc. Không đổi 601 từ, B1 hay 4.096 ảnh seen.

[Công thức](../../../tf_sbir/photo_word_intervention.py) · [Thí nghiệm](../../../experiments/photo_word_intervention/study.py) · [Ext-1](results/words-sketchy_1.json) · [Ext-2](results/words-sketchy_2.json)

```powershell
python -m experiments.photo_word_intervention.verify
python -m pytest tests/test_photo_word_intervention.py -q
```
