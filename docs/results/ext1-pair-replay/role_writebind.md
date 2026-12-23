# Điều gì còn lại khi bỏ liên hệ riêng giữa patch nhận và patch gửi?

19/12/2026 · Sketchy Ext‑1 phát triển · `research/spatial-write-coupling` trên `4922e206` · Kaggle T4 · [Thiết kế](role_writebind-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_writebind.py) · [Tách đường](../../../experiments/ext1_pair_replay/role_writebind_paths.py) · [Đối chứng CPU](../../../experiments/ext1_pair_replay/role_writebind_report.py) · [Bảng](role_writebind.txt) · [NPZ](role_writebind.npz) · [NPZ tách đường](role_writebind_paths.npz).

**Chưa có bằng chứng về ích lợi chung cho mAP của liên kết cụ thể ở block 11.** Các tương tác trước khi đọc R có thể đổi khác ở hai miền nhưng việc thay chúng không giúp nhiều. Việc này giới hạn khả năng giải thích kết quả [đổi địa chỉ giữa các head](role_crossindex.md). Hai phép thử thay đổi hai bộ phận khác nhau.

## Hai biên cố định

A là ma trận con 49 × 49 của attention gốc của từng head sau softmax ở block 11. Ma trận P có cùng tổng hàng, cùng tổng cột và độc lập giữa địa chỉ gửi và nhận. Giữ nguyên mọi cạnh liên quan tới CLS. Chỉ chuyển phần thông điệp (A − P)V trước khi cộng residual rồi tính lại các phép biến đổi còn lại cho đúng điều kiện. Không tạo ảnh mới hoặc thay trọng số. Ở block 12 đọc bằng fixed-prefix query, có thể lấy xác suất đọc và value từ hai trạng thái khác nhau của cùng ảnh để kiểm tra tác động từng đường. Mỗi ô là một lần xếp hạng độc lập trên đủ gallery 17.100 photo, gồm mọi bản trùng, cho 14.179 sketch.

| Nguồn xác suất đọc | Nguồn value | mAP@all | P@100 | mAP@200 | P@200 |
|---|---|---:|---:|---:|---:|
| P | P |72,506|78,130|78,599|77,511|
| P | A |72,820|78,267|78,743|77,716|
| A | P |72,334|78,013|78,463|77,392|
| A | A |72,526|78,078|78,559|77,528|

Khôi phục A đồng thời tăng 0,019 [−0,742, 0,808] mAP@all và giảm 0,040 [−0,728, 0,688] mAP@200. Lấy trung bình qua hai thứ tự khôi phục cho +0,253 [−0,437, 0,977] từ value và −0,234 [−0,385, −0,086] từ chọn vị trí. Chênh hai đường là +0,487 [−0,154, 1,164]. Tương tác −0,122 [−0,170, −0,079], âm ở 23/25 lớp. Phép cô lập đổi duy nhất đường chọn vị trí từ gốc về P giúp +0,295 [0,144, 0,443] và +0,184 [0,023, 0,371] theo hai độ sâu. Mức này nhỏ. Loại phương án thay đường chọn vị trí. Không chọn lớp hoặc tăng cường can thiệp theo điểm.

## Giữ nguyên từng cạnh tự đọc

[Kế hoạch](role_writeoff-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_writeoff.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_writeoff_report.py) · [NPZ](role_writeoff.npz) · [Bảng](role_writeoff.txt).

Khối lượng tự chú ý trong luồng giữa các patch thay đổi từ 4,83% xuống 2,03% trên sketch và 9,01% xuống 2,24% trên photo khi dùng P. Đối chứng H dùng bảng entropy lớn nhất giữ nguyên cả hai biên và từng ô đường chéo. KL từ gốc tới H còn 79,1% và 77,9% của KL tới P. Hiệu H trừ P là +0,278 [0,093, 0,490] mAP@all và +0,184 [0,009, 0,405] mAP@200. H đạt 72,784 mAP@all, 78,783 mAP@200. So với A chỉ +0,258 [−0,365, 0,905] và +0,224 [−0,320, 0,784]. Loại H. Không bác bỏ được khả năng tác dụng của các quan hệ này phụ thuộc lớp.

## Kiểm chứng và giới hạn

- Tái tạo bảng xác suất và value gốc từng phần tử, CLS ở block 11 không đổi. Sai số tối đa của tổng hàng hoặc cột dưới 5,2 × 10⁻¹⁵, của tổng thay đổi do các vector attention ghi vào residual dưới 1,53 × 10⁻¹⁴ ở phép tính double. Đối chiếu với đầu ra attention float32 trực tiếp có sai lệch tối đa 3,06 × 10⁻⁶. Bảo toàn tổng ở riêng bước tuyến tính, không bảo toàn qua MLP.
- Mỗi điều kiện kiểm tra một truy vấn mỗi batch ở hai độ sâu với evaluator gốc. Sai số tối đa 2,99 × 10⁻⁷. R khớp lại theo lớp. [Kiểm tra hai biên](../../../experiments/ext1_pair_replay/check_role_writebind.py) và [kiểm tra giữ đường chéo](../../../experiments/ext1_pair_replay/check_role_writeoff.py) dùng tensor giả. Khoảng 95% bootstrap ghép 25 lớp, 5.000 lần seed 42, cố định gallery. Không hiệu chỉnh nhiều phép thử.
- Lượng thông tin tương hỗ nói ở đây chỉ là liên hệ giữa hai **chỉ số patch trong một bảng attention** theo phân bố chuẩn hóa. Không phải lượng thông tin về nhãn lớp hay điểm AP. Phép đo khác ở [12 block](role_bindingdepth.txt) ghép theo nguồn và tách ảnh hưởng của chuẩn hóa.
