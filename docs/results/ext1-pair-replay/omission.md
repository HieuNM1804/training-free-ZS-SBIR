# Bỏ một head khỏi cả F và vị trí đang xét

[Kế hoạch và tài liệu gốc](omission-plan.md) · [T4](../../../experiments/ext1_pair_replay/omission.py) · [Dữ liệu](omission.npz) · [CPU](../../../experiments/ext1_pair_replay/omission_report.py) · [Kết quả](omission.txt)

Sketchy Ext‑1 phát triển, T4, `research/head-omission-risk`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Một lượt CLIP. Tính đại số sau trích xuất. Chi phí khớp lần chạy cũ tới sai số dưới 4 × 10⁻¹⁴ điểm trước lưu float32. Cảnh báo CuPy ExternalStream.

Với 181.401 cặp tại 11.641 sketch, chọn phía ít nhạy hơn làm tăng chi phí cặp mới sai 0,242 [0,074, 0,514], AP giảm 0,217 [0,057, 0,487]. Chỉ xét 8.133 cặp cả hai ô có nét ở 3.784 sketch, mức tăng chi phí 0,359 [−0,435, 0,951]. Ưu tiên attention lớn cũng tăng chi phí 1,315 [0,860, 1,745] ở tập này. Mọi so sánh dùng 5.000 bootstrap ghép theo 25 lớp, seed 42. Chọn vị trí ít nhạy nhất trên cả ảnh chỉ đạt 66,267. Bác bỏ giả thuyết. Chưa suy ra nên đảo dấu vì hiệu ứng có thể do chọn tập khớp.
