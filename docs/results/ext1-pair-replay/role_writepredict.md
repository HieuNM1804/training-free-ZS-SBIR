# Phần thay đổi qua MLP cuối không dự báo tốt hơn logit gốc

22/12/2026 · Ext‑1 phát triển · [Kế hoạch](role_writepredict-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bwritepredict.py) · [CPU](../../../experiments/ext1_pair_replay/role_writepredict_report.py) · [Bảng](role_writepredict.txt)

Đo mức giảm AP khi bỏ nhóm dự báo quan trọng hơn trong hai nhóm đầu, lấy hiệu giữa quy tắc MLP và quy tắc theo logit. Hiệu dương mới ủng hộ giả thuyết. Cột thứ hai dùng cả 14.179 sketch. Cột cuối chỉ tính các lần hai nhóm có tỷ lệ xác suất từ đứng đầu không vượt hai. Cân đều theo sketch, bootstrap lớp 5.000 lần seed 42.

| Baseline | Hiệu và khoảng 95% | Số sketch gần nhau | Hiệu khi gần nhau |
|---|---:|---:|---:|
| B1 |−4,14 [−8,40, −0,84]|8.615|−1,12 [−2,54, 0,21]|
| W₀ |−7,31 [−11,70, −3,28]|6.905|−2,04 [−4,46, 0,36]|
| Z |−1,33 [−2,79, −0,33]|10.216|−0,29 [−0,87, 0,22]|

Bác bỏ dự báo theo phần dư đã đăng ký. Đây là khác biệt giữa các phép bỏ nhóm. Không coi là mAP của phương pháp. Mã kiểm tra đúng thứ tự từ thắng, hash trạng thái, checkpoint và đầu ra CLS gốc ở cả hai GPU.
