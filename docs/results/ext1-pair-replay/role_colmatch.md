# Lợi thế còn lại khi hai hướng làm attention thay đổi ngang nhau

22/12/2026 · Ext‑1 phát triển, 14.179 sketch và 17.100 photo gồm cả bản trùng · [Kế hoạch](role_colmatch-plan.md) · [Trước khi ghép](role_colmean.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_bcolmatch.py) · [Mã Z](../../../experiments/ext1_pair_replay/role_ncolmatch.py) · [Kiểm chứng](../../../experiments/ext1_pair_replay/role_colmatch_report.py) · [Số liệu](role_colmatch.txt).

Mỗi head của mỗi sketch đi từ attention CLS gốc tới một trong hai đích. D hướng tới phần riêng của CLS sau khi trừ logit trung bình của 49 query patch. B hướng tới chính phần trung bình đó. Cả hai dừng ở cùng phân kỳ Jensen–Shannon so gốc trên phân bố có điều kiện trên patch. Trung vị sau khi lấy trung bình qua head là 0,013203 nat mỗi bên. Sai số lớn nhất so với đích trước ép kiểu là 3,59e−13 trở xuống. Gốc tái lập đúng từng AP. Dùng bootstrap ghép theo 25 lớp, 5.000 lượt.

| Hệ | Gốc | D | B | D−B khi chưa ghép | D−B sau ghép, CI95 | D−gốc sau ghép, CI95 |
|---|---:|---:|---:|---:|---:|---:|
|B1|68,803|68,878|67,940|11,215|0,937 [0,282, 1,834]|+0,075 [−0,263, 0,433]|
|Z|75,101|75,060|74,354|11,281|0,706 [0,091, 1,407]|−0,041 [−0,340, 0,261]|

D tốt hơn B ở cùng độ dịch trên cả hai hệ. Bất lợi khi dịch về phía trung bình còn đo được. Chỉ với Z thì toàn khoảng D−B nằm trong ±1,5. Chưa loại được ảnh hưởng lớn hơn ở B1. Không có bằng chứng D giúp hơn gốc. Việc cân bằng độ dịch làm thay đổi điểm cuối trên đường đi, chưa tách được ảnh hưởng phi tuyến của các value và MLP. Không quy 11 điểm cho lỗi CLS hoặc cho riêng miền sketch. Bác bỏ can thiệp này theo tiêu chí tăng mAP so gốc. [Can thiệp hiệp phương sai](role_pcp.md) cũng đã bị loại độc lập.
