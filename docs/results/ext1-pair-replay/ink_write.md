# Tín hiệu lớp của MLP10 và MLP11 khác nhau chủ yếu theo hướng

[Kế hoạch](ink_write-plan.md) · [GPU](../../../experiments/ext1_pair_replay/ink_write.py) · [CPU](../../../experiments/ext1_pair_replay/ink_write_report.py) · [Dữ liệu](ink_write.npz) · [Kết quả](ink_write.txt)

Sketchy Ext‑1 phát triển, ViT‑B/32, T4. Trên ô có nét, trong 35.852 cặp cùng nguồn, chênh biên lớp giữa phía tỷ lệ chung cao và thấp là −0,04665. Nếu lấy trung bình chuẩn từng ô làm độ lớn, hướng đóng góp −0,04454 và độ lớn −0,00212. Nếu lấy chuẩn của vector trung bình, hai phần là −0,04160 và −0,00506. Chênh hướng trừ độ lớn lần lượt −0,04242 [−0,05543, −0,03133] và −0,03654 [−0,04667, −0,02763]. Biên sau chuẩn hóa từng vector cũng thấp hơn 0,07244. Cả hai phép phân rã qua kiểm định khi giữ cùng số ô phẳng. Sai số phục hồi biên tối đa 7,46 × 10⁻⁸.

Khoảng 89–95% là tỷ trọng của chênh biên lớp trên những vector được đọc ở mẫu số cuối, không phải phần mAP bị mất. Kết luận không phân biệt hàm kích hoạt gây lỗi hay chỉ chuyển tiếp đầu vào vốn đã yếu. [Quỹ đạo](ink_depth.md) cho thấy ở cả hai phía, MLP vẫn tăng biên lớp.
