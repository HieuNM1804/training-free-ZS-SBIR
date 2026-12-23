# Tách phép mũ khỏi hình học chữ

22/12/2026 · research/causal-name-state · [Kế hoạch](role_expcontrast-plan.md) · [Đối chứng chọn bản vẽ](role_namecollision.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bexpcomp.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nexpcomp.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_expcontrast_report.py) · [Bảng](role_expcontrast.txt).

F là một bản vẽ khác, P là photo của cùng đối tượng. Đo thay đổi P−F của tỷ lệ thắng cặp khi đổi biểu diễn. Cùng truy vấn và đối tượng qua mọi phép so. Phân rã tuần tự theo điểm phần trăm. Các khoảng là bootstrap ghép 25 lớp 5.000 lần seed 42.

| Thay biểu diễn | 601 | 32.875 |
|---|---:|---:|
| CLS sang cosine logit trừ trung bình | +5,54 [1,65, 10,13] | +4,78 [−1,51, 11,92] |
| Cosine logit sang cosine softmax | +10,48 [6,94, 14,19] | +11,26 [6,96, 15,61] |
| Cosine softmax sang tích vô hướng | −0,49 [−2,58, 1,60] | +0,37 [−2,03, 2,86] |

Tác dụng rõ giữa hai miền nằm ở bước chuyển qua mũ. L2 loại bỏ hằng chuẩn hóa softmax. Thay đổi này gồm cả việc bỏ dấu của tọa độ và thay trọng số tương đối. Chia tương tác đều hai phía, phần thay ứng viên trong chênh kép là +10,12 và +13,72. Riêng chiều sketch → photo, phần thay ứng viên chỉ +3,60 và +3,35. Ở Z phần thay truy vấn lại lớn hơn, +7,85. Không đồng nhất hiệu ứng miền với phần tăng mAP hoặc doanh lợi cho một phương pháp. Ở B1 dùng đầu đọc sketch chuẩn và photo CLIP 100 cosine làm đối chứng. Ở Z giữ từ điển thuần. Số liệu dùng lại cùng 25 lớp, không phải đánh giá độc lập.
