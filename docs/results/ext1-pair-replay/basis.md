# Đổi hệ trục chung trước căn có dấu

[Kế hoạch](basis-plan.md) · [GPU](../../../experiments/ext1_pair_replay/basis.py) · [CPU](../../../experiments/ext1_pair_replay/basis_report.py) · [Số liệu](basis.npz) · [Bootstrap](basis.txt)

Sketchy Ext‑1 phát triển, nhánh `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. ViT‑B/32 đóng băng, 49 ô, 14.179 sketch và 17.100 photo, T4. Bản gốc khớp từng truy vấn với lần trước, sai lệch tối đa 2,99 × 10⁻⁷. Sai lệch cosine trước căn khi đổi hệ trục dưới 10⁻⁶. Dùng b là cosine bình phương của tổng, g là cosine bình phương sau căn có dấu của tổng, A thay riêng sketch bằng moment căn có dấu. b đạt 69,155 mAP, thấp hơn cosine gốc 0,004. Khoảng 95% ghép cặp từ 5.000 bootstrap lớp seed 42.

| Cơ sở | mAP g | mAP A | g trừ b | A trừ g |
|---|---:|---:|---:|---:|
| Gốc |70,196|71,183|+1,040 [0,434, 1,588]|+0,988 [−0,222, 2,180]|
| Hadamard |68,675|70,142|−0,480 [−0,853, −0,068]|+1,467 [0,101, 2,864]|
| QR |68,620|70,218|−0,535 [−0,862, −0,243]|+1,597 [0,321, 2,909]|

Lợi ích của g đổi dấu trên 56,5% và 50,9% sketch, trong khi A trừ g đổi dấu trên 13,5% và 12,6%. Tương tác của A trừ g giữa gốc và hai đối chứng là −0,479 [−0,808, −0,152] và −0,610 [−0,875, −0,341]. Chưa thể gán phần tăng riêng của moment cho hệ trục gốc. Căn có dấu trên tổng phụ thuộc mạnh vào hệ trục. Kết quả giới hạn ở hai phép đổi trục này. A vẫn đạt mAP cao nhất trong hệ gốc. Không dùng các phép xoay làm phương pháp.
