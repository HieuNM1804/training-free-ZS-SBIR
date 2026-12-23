# Biên ở ô có nét trước và sau hai MLP

[Kế hoạch](redraw_depth-plan.md) · [Mã phân tích](../../../experiments/ext1_pair_replay/redraw_depth_report.py) · [Số liệu T4](ink_depth.npz) · [Kết quả](redraw_depth.txt)

Ext‑1 phát triển, `research/redraw-routing-factorial`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Dùng cùng 10.360 cặp trên 1.501 nguồn như [phép tách value](redraw_match.md). Biên cosine trung bình giữa lớp đúng bỏ ảnh nguồn và 24 lớp còn lại ở ô có nét, chuẩn riêng từng trạng thái.

| Sau block | Thiếu từ | Có từ | Chênh |
|---|---:|---:|---:|
| 9 |0,05779|0,08505|0,02726|
| 10 |0,08349|0,15956|0,07607|
| 11 |0,08967|0,18002|0,09035|

Qua MLP10 và MLP11, chênh tăng 0,06889 [0,04829, 0,09629]. Hai attention giảm chênh 0,00580. Hai MLP đóng góp quá nửa chênh cuối dù dùng mẫu số riêng hay mẫu số cuối và khi giữ số ô phẳng. Trong nhóm thiếu từ, biên dương ở cả hai đầu trên 88,27% [81,85%, 93,71%], chuyển dương sang âm trên 4,51% và âm sang dương trên 4,14%. Các tỷ lệ theo trọng số nguồn. Không thể từ đây kết luận MLP làm mất thông tin. Cần đối chiếu lớp gây nhầm mạnh nhất và AP thực.
