# Các từ xung quanh có giúp phân biệt sự trùng hợp sai?

22/12/2026 · `research/word-support-orthogonal` trên `4922e206` · Chỉ Ext‑1 phát triển. [Kế hoạch](role_zsupport-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_zsupport.py) · [Dữ liệu](role_zsupport.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_zsupport_report.py) · [Bảng đầy đủ](role_zsupport.txt)

**Loại cả hai giả thuyết về H.** Xét từ tạo tích cao nhất ở mỗi cặp của z. Với mỗi hình, H là cosine giữa hướng của từ đó và trung bình các hướng từ còn lại theo p. Trước khi đo, trừ tâm văn bản theo μ và lấy phần vuông góc với vector ảnh. Như vậy việc hai từ đều có cosine cao với cùng ảnh không trực tiếp xuất hiện trong H. Nếu chỉ thay xác suất của từ đang đo, giữ mọi tỷ lệ còn lại, H không đổi.

Giữ cả 14.179 truy vấn và 17.100 photo gồm mọi ảnh trùng khi chấm. Trong thứ hạng của mỗi truy vấn, so một ảnh đúng với hai ảnh sai kẹp sát hai phía. Nội suy thống kê của hai ảnh sai về cùng log điểm. Có 3.661.125 vị trí ảnh đúng đủ hai phía và không hòa, chiếm 37,29% khi cân đều truy vấn rồi các ảnh đúng trong từng truy vấn. Chúng chỉ mang **24,08% tổng tổn thất AP**, nên kết luận có điều kiện. Mỗi vị trí đúng được cân theo số ảnh sai đứng trên chia cho hạng và số ảnh đúng. Tỷ lệ thắng tính dấu dương của hiệu sau nội suy, hòa nửa phiếu.

| Phạm vi | Số vị trí | Tỷ trọng mất AP | Hiệu H sketch | Hiệu H photo |
|---|---:|---:|---:|---:|
| Mọi cặp kẹp được |3.661.125|24,08%|−0,0375 [−0,0554, −0,0215]|+0,0357 [−0,0146, 0,0792]|
| Cùng từ dẫn đầu ở cả ba |967.500|1,33%|0 theo định nghĩa|−0,0309 [−0,1180, 0,0485]|
| Cả hai đối thủ khác từ với ảnh đúng, ba từ cùng prior |1.855.842|17,90%|−0,0390 [−0,0580, −0,0229]|+0,0555 [0,0040, 0,0961]|

Trong nhóm cuối, H phía sketch chỉ thắng 39,47% [33,95, 45,04]. Khi cân đều vị trí đúng thay vì theo mất AP, hiệu trung bình là −0,0178 [−0,0401, 0,0041]. Không có cơ sở đảo dấu H để chấm. Phía photo cho hiệu dương ở nhóm này nhưng không đạt điều kiện ở cả tập kẹp được hay nhóm trùng từ. Đối chứng không khử trục cho hiệu tương tự.

## Một chênh lệch cần kiểm tra bằng can thiệp

Vẫn trong nhóm cuối, logit phía sketch của từ dẫn đầu ảnh đúng thấp hơn đối chứng −0,634 [−0,803, −0,426], chỉ thắng 27,88% [22,23, 34,92]. Trên photo, log xác suất của từ đó cao hơn +0,697 [0,424, 0,930], thắng 71,05% [62,69, 77,96]. Khi chỉ giữ khoảng kẹp ≤0,1 log điểm, logit sketch thắng 28,47%. Cân đều vị trí đúng trong truy vấn cho 28,14% trên nhóm không giới hạn khoảng. Trong nhóm cùng từ, log xác suất photo chỉ thắng 37,23% [27,80, 45,27].

Điều kiện cùng điểm gần như buộc các thành phần tích bù nhau khi một từ chiếm ưu thế. Vì thế đây không phải hai bằng chứng độc lập hay bằng chứng rằng phải tăng trọng số photo. Phép thử tiếp theo là [giả thuyết sketch xác định một tập khả năng](role_zset-plan.md). H không tham gia phép thử đó.

Sai số tái lập 1−AP tối đa 1,85 × 10⁻⁷, AP khớp từng truy vấn của [lần chạy trước](role_zwinner.md). CuPy cảnh báo API ExternalStream sẽ ngừng hỗ trợ. Đã đối chiếu argmax và tổng GPU với tính trực tiếp trên mẫu. CI95 bootstrap 5.000 lần theo 25 lớp truy vấn seed 42, gallery cố định.
