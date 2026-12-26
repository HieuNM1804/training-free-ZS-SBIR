# P205 · Tương tác giữa hai dịch LayerNorm và độ giãn cách điểm từ

Sketchy Ext‑1 phát triển, Kaggle offline, 14.179 sketch, 17.100 photo kể cả bản trùng, cùng CLIP ViT-B/32. Mỗi ảnh đọc 49 patch với truy vấn cố định. Cùng 32.875 token và hệ số 100. R lấy căn xác suất. U chuẩn L2 xác suất ở sketch, giữ photo R. Khoảng tin cậy 95% ghép theo lớp, 10.000 lượt, seed 42.

## Bật riêng β ở ln_post với đầu đọc R

| Sketch | Photo | mAP@all | mAP@200 |
|---|---|---:|---:|
| Tắt | Tắt | 75,318 | 77,222 |
| Bật | Tắt | 70,367 | 73,408 |
| Tắt | Bật | 75,842 | 78,176 |
| Bật | Bật | 67,846 | 73,897 |

| So sánh | Δ mAP và CI95 | Lớp tăng | Sửa | Hỏng | Vào 200 | Ra 200 |
|---|---:|---:|---:|---:|---:|---:|
| BothL-PL | -7,997 [-11,603 đến -4,889] | 3 | 1179587472 | 6972533286 | 646771 | 806424 |
| PL-RFP | 0,525 [-0,342 đến 1,420] | 13 | 1643616700 | 2568337958 | 672449 | 644928 |
| RL-RFP | -4,951 [-8,101 đến -2,171] | 5 | 1060774531 | 3351319959 | 523408 | 641218 |
| BothL-RL | -2,521 [-4,744 đến -0,297] | 6 | 2796442516 | 7223564160 | 645162 | 659484 |
| PL-RL | 5,476 [2,379 đến 8,870] | 20 | 4086006526 | 2720182356 | 1067810 | 922479 |

RFP bỏ β cả hai phía. RL chỉ bật ở sketch, PL chỉ bật ở photo và BothL bật cả hai. Khi photo bật β, tắt ở sketch tăng 7,997 điểm [4,889 đến 11,603] và tăng ở 22 lớp. Khi sketch đã tắt β, bật ở photo chỉ tăng 0,525 điểm, CI95 qua 0 và số cặp hỏng vượt số cặp sửa. Khi sketch bật β, bật thêm ở photo giảm 2,521 điểm. Tương tác −3,046 [−4,847 đến −1,237]. Bác bỏ kết luận hiệu ứng đối nghịch luôn ổn định theo miền. Tiền tố từ vẫn khác nhau. Chưa tách độ lệch do tiền tố khỏi miền ảnh.

P204 đo lợi 2,803 điểm khi giữ β ở photo có cả nhánh dư CLS và MLP. P205 giữ hai phía cùng đọc 49 patch, khác điều kiện của P204. Không cộng các hiệu ứng. Best202 giữ cấu hình bỏ β ở sketch và bật ở photo, dùng đường đọc khác nhau, đạt 76,763 ở P204. P207 kiểm tra riêng CLIP gốc và hai cấu hình qua từ.

## Khoảng cách điểm từ

Giữ thứ tự từ và tách chuẩn của dãy logit đã trừ trung bình (Scale) khỏi khoảng cách tương đối (Space). Theo phân rã Shapley trên hiệu mAP U trừ R, Space góp +8,367 [6,275 đến 10,791] ở cả 25 lớp và Scale góp −3,030 [−3,999 đến −2,213]. Riêng R giảm 6,278 và U tăng 2,089 do Space. Đây là hiệu ứng chẩn đoán trên chênh lệch hai cách đọc. Phần Space của sửa lỗi sâu chung có CI95 [−0,011 đến 0,439], chưa rõ hiệu quả. Bác bỏ giả thuyết nhiệt độ chi phối. Không chỉnh nhiệt độ.

## Kiểm chứng

Hai worker thoát thành công. Toàn bộ 142 đoạn và bằng chứng đã đối chiếu. Chạy lại finish.py khớp decision.json. Giữa 11 cấu hình chung với P204, bốn chỉ số có sai lệch tối đa 0. 16 đối chứng thứ tự có vị trí top 200 đổi khi hòa, thành viên top 200 và mAP giữ nguyên. Xem plan.md, paired.json, interaction.json, factorial.json và validation.json. Chưa đánh giá chuyển giao.
