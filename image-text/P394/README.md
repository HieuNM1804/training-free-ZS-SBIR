# P394 · Độ ổn định của biên khi đổi vùng đọc

Loại. Với sketch DD có tên ngoài 512, AUC dự đoán thứ tự DD đúng giữa các cặp liền hạng sau chuẩn hóa bằng độ lệch chuẩn cục bộ là 51,314% [49,107, 53,590] / 49,764% [47,406, 52,044]. So với biên thô −0,396 / +0,615 điểm phần trăm, so với tráo kênh −0,549 / +0,087, mọi CI tương ứng đều chứa 0. Giữ 132/132 và 159/160 sketch có cả cặp đúng lẫn sai với hai nửa photo cùng xác nhận. Trên toàn mẫu đủ điều kiện AUC là 51,398% / 51,101%. Không dùng tín hiệu này trong phương pháp truy hồi.

Chạy launch.py, fetch.py, report.py với cache P383, P350, P302 và P376. Seed 42, bootstrap ghép cặp 10.000 lần theo lớp. AUC trong mỗi sketch là chỉ số chẩn đoán, không phải mAP.
