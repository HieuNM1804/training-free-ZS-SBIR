# Vì sao mức tăng toàn gallery biến mất ở 200 ảnh đầu?

19/12/2026 · Ext‑1 phát triển · `research/depth-attribution` trên `4922e206` · Kaggle T4 · ViT‑B/32 khóa · 14.179 sketch và 17.100 photo, giữ tất cả bản trùng. [Kế hoạch](role_headtail-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_headtail.py) · [CPU](../../../experiments/ext1_pair_replay/role_headtail_report.py) · [Bảng](role_headtail.txt).

So sánh z với U dùng cùng 33.121 từ, U đặt prior đều. Tách tử AP ở hạng 200 với cùng mẫu số toàn gallery. Tính riêng AP@200 chính thức theo số ảnh đúng trong 200 ảnh đầu. Hai lần topk có thể phá hòa khác nhau. CI95 ghép 25 lớp, 5.000 lượt seed 42, giữ gallery cố định.

| z trừ U | Điểm | CI95 |
|---|---:|---:|
| AP toàn gallery |+2,824|[0,616, 4,946]|
| Phần 1–200 của AP toàn gallery |+0,175|[−0,531, 0,839]|
| Phần 201 trở đi |+2,649|[1,076, 4,284]|
| AP@200 |+0,101|[−1,497, 1,608]|
| Tử AP@200 chia 200 |+0,680|[−1,675, 2,879]|
| Tỷ lệ không có ảnh đúng @200 |+2,356|[1,408, 3,342]|

Phần sau lớn hơn phần đầu 2,474 [1,377, 3,742]. Không đủ bằng chứng quy cho mẫu số. [Phép thử mất ảnh đúng](role_vanish-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_vanish.py) · [CPU](../../../experiments/ext1_pair_replay/role_vanish_report.py) · [Bảng](role_vanish.txt). 470 truy vấn mất hết ảnh đúng trong top 200, 136 được cứu. Trung vị số ảnh đúng trước khi mất là 5. Trên 12.872 truy vấn còn ảnh đúng ở cả hai cấu hình, đóng góp tăng ròng +2,778 toàn gallery và +0,407 ở 200. Đây là phân tích sau khi chấm.
## Tách tên đứng đầu khỏi 600 tên khác

[Kế hoạch](role_priorlead-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_priorlead.py) · [CPU](../../../experiments/ext1_pair_replay/role_priorlead_report.py) · [Bảng](role_priorlead.txt) · [Kiểm tra cả hai thứ tự](role_priororder.txt).

Gọi L là thay prior ở tên có logit cao nhất trong nhóm 601 của truy vấn, H là thay 600 tên còn lại. Khi làm L trước H, thay đổi mAP@200 là −4,218. Khi làm L sau H, hiệu là −0,154 [−0,772, 0,543]. Tương tác +4,064 [3,122, 5,040] dương ở 24 lớp. Tên đứng đầu chiếm 2,319 trong 2,675 điểm mất ở nhóm truy vấn giảm điểm nếu bình quân hai thứ tự. Tuy vậy, hoàn tác L khi H còn nguyên chỉ cứu 20,21% [10,78, 31,17] trong 470 truy vấn mất hết ảnh đúng. Hai phép thử cho câu trả lời khác nhau do hiệu ứng tương tác. Không quy lỗi riêng cho tên này.

## Hai tên gần nhau có nên dùng chung một tọa độ?

`research/cross-prompt-coarsening` trên cùng nền. [Kế hoạch](role_coarse-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_coarse.py) · [CPU](../../../experiments/ext1_pair_replay/role_coarse_report.py) · [Bảng](role_coarse.txt). Chọn 290 cặp tên thuộc hai nhóm gần nhau nhất theo cả hai chiều và cả hai prompt. Cộng posterior rồi chia căn prior cộng gộp như một từ duy nhất. Giữ nguyên mọi photo. Không suy ra các cặp là đồng nghĩa. Phép thử đầu lỗi biến chỉ số dùng chung với vòng lặp chấm. Đã sửa, kiểm tra chỉ số và chấm lại cả ba điều kiện từ đầu.

Loại phép gộp. Δ mAP +0,004 [−0,014, 0,025], Δ mAP@200 −0,014 [−0,041, 0,008]. Chỉ cứu 2/470 trường hợp so với 8 khi ghép ngẫu nhiên cùng tập tên. Đây là một phép ghép ngẫu nhiên, chưa phải kiểm định hoán vị.
