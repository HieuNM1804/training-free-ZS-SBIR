# Mức tăng theo lớp và độ nhạy của phép phân bổ

[Đề cương](mass_switch-plan.md) · [Lần đầu](../../../experiments/ext1_pair_replay/mass_switch.py) · [Dữ liệu đầu](mass_switch.npz) · [Đối chứng có chặn](mass_bounded-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_bounded.py) · [Bản ghi](mass_bounded.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/mass_bounded_report.py) · [Toàn bộ kết quả](mass_bounded.txt)

17/12/2026. `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4. Chỉ Sketchy Ext‑1 phát triển, 14.179 sketch và 17.100 photo. Đầu mút của cả hai lần khớp AP đã lưu với sai số tối đa 1,93 × 10⁻⁷. Khoảng 95% dùng 5.000 mẫu ghép từ 25 lớp, seed 42, giữ cố định gallery và đối chứng ngoài cặp. Không có điểm phương pháp mới.

Phép nhân chênh số cặp với hệ số hai đầu cho phần chung +105,05 và phần riêng −102,29 điểm với thang hạng. Hai số triệt tiêu, không diễn giải. Tính lại precision trên tám tổ hợp và chia đóng góp đều qua sáu thứ tự. Trạng thái trung gian là đối chứng dùng nhãn, có thể không tạo thứ tự toàn cục. Bảng ghi số điểm AP phân bổ cho phần riêng và khoảng 95%.

| Từ baseline tới moment | Thang hạng | Thang cosine | Thay đổi tỷ lệ nguồn thắng trong lớp, điểm % |
|---|---:|---:|---:|
| F | −3,314 [−7,782, 1,095] | −5,111 [−6,917, −3,322] | −0,414 [−1,151, 0,247] |
| Gram | +7,380 [3,560, 11,077] | +0,662 [0,216, 1,126] | +0,360 [0,147, 0,578] |

Trên thang hạng, riêng F dao động từ −25,75 đến +19,25 giữa các thứ tự. Chưa thể quy +2,474 mAP so với F cho thông tin riêng. Phần tăng 0,449 so với Gram chưa ổn định. Thắng trong lớp là tỷ lệ ảnh cùng lớp bị ảnh nguồn vượt qua, dễ chịu ảnh hưởng của mức ưu tiên cố định cho từng photo. Cần kiểm tra hoán đổi ghép cặp.
