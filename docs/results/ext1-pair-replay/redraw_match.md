# Khi nào hai bản vẽ khác nhau vì vector value?

[Kế hoạch](redraw_match-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/redraw_match.py) · [Số liệu](redraw_match.npz) · [Mã thống kê](../../../experiments/ext1_pair_replay/redraw_match_report.py) · [Bootstrap](redraw_match.txt)

Ext‑1 phát triển, Tesla T4, `research/redraw-routing-factorial` gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Tách tiếp 25,51 điểm của [R](redraw_sort.md), với cùng 10.360 cặp, cùng gallery và trọng số theo nguồn. Giữ U và A riêng. H giảm 16,78% tổng bình phương sai khác giữa các value so với I.

| Ghép | Value đã trừ trung bình V | Thứ tự K | V trừ K [95%] | Chỉ thay K từ bản thiếu từ |
|---|---:|---:|---:|---:|
| I theo vị trí |21,63|3,89|17,74 [15,01, 20,65]|−4,24 [−5,51, −2,89]|
| H theo value |21,39|4,12|17,27 [14,69, 19,98]|+1,91 [0,78, 3,14]|

Chênh V trừ K dương ở 25/25 lớp với cả hai cách ghép và vẫn dương khi giữ cùng số ô phẳng. Cộng U và V thì phần liên quan tới nội dung là 32,72/37,51 điểm với H, khoảng 87%. Tác động của việc chỉ thay K trên nền ban đầu đổi dấu nên không thể khẳng định ưu tiên không gian của hình có từ sẽ giúp được hình còn lại. Ghép H không có nhãn vị trí bộ phận. Sự khác nhau về nội dung có thể phát sinh từ attention các block trước. Không quy kết lỗi riêng cho ma trận chiếu value hay khẳng định 87% tổng lỗi của CLIP.
