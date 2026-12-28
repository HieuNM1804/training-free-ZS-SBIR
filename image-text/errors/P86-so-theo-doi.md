# P86–P88 · Z viết hoa làm chuẩn

- [P86](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/pilot86.md): tách lỗi chung CLIP/Z khỏi lỗi Z, giữ điểm hòa riêng; ba đối chứng cùng mẫu cho mọi lớp. Trạng thái: [log kiểm tra](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/track86.log).
- [P87](P87-status.md): 8 mẫu sketch × 5 mẫu ảnh, gồm Z gốc, cùng một cặp áp dụng cho tất cả truy vấn. Hai nhánh GPU dùng Z chung để kiểm tra tái lập.
- [P88](P88-status.md): đổi cách ghép hai chiều dịch để kiểm tra lỗi còn tồn tại khi chấm ảnh trực tiếp. Không diễn giải tăng điểm do lấy trung bình như xác nhận cơ chế.

Trước khi xem điểm P87: [family.py](p86-evaluator/family.py) đo Δ so với Z cho mỗi cặp, hiệu ứng riêng từng phía khi lấy trung bình qua phía còn lại, và tương tác so với thay từng phía. Giữ đủ lớp trong mỗi khối, bootstrap 10.000 lần seed 42. Báo khoảng riêng và dải đồng thời xấp xỉ trong từng nhóm bằng phân vị 95% của sai số tuyệt đối lớn nhất qua cấu hình. Đối chiếu bỏ từng lớp. Tất cả đều thăm dò. Chỉ tổng hợp ngoài evaluator, không đưa kết quả trở lại truy hồi.

[Kiểm tra trên P08](p86-evaluator/old08.txt) theo thứ tự short, shape, plain, light phía ảnh và short, shape, plain, ink phía sketch. Mỗi hàng: Δ mAP (điểm), hai cận đơn, hai cận đồng thời, min/max bỏ một lớp, số lớp tăng. Dòng chuẩn trừ chính nó có Δ bằng 0 theo định nghĩa. Không chọn prompt riêng theo lớp.

2026-12-24T12:55:18.986778

### Kiểm tra lượt chẩn đoán 24/12/2026

P87 có 387 phép kiểm. Ở gallery cố định A/ABA/BA cho kết quả như nhau. Có thay đổi do thứ tự khi hòa KD ở top 200 (Q6P0 và Q5P4). Không trừ hay cộng bù vào số liệu. [Đối chiếu sketch đầu trên cả hai GPU](../.method-worktrees/paired-context-prompts/docs/results/one-sketch/P87/first-confirm.json): điểm và hạng của Z, CLIP trực tiếp khớp nhau. Cần đối chiếu trên đủ truy vấn. P88: 90 phép kiểm, không đổi thành viên top 100/200, kiểm tra hạng tuyệt đối thất bại. P86, P87, P88 chỉ dùng chẩn đoán.

Sau khi có tệp, từ gốc dùng `python -B ket-qua/p86-evaluator/class86.py`, `python -B ket-qua/p86-evaluator/merge87.py`, `python -B ket-qua/p88-stats/p88.py`. Hai bảng P87 chỉ ghép khi khớp mức từng sketch cho cả hai mốc. Khoảng theo lớp dùng các mẫu giống nhau, không dùng chọn riêng theo lớp.
