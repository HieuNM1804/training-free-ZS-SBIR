# P295 · Bỏ riêng một kênh có phục hồi từ bị chìm?

Loại. Mỗi lớp 40 sketch, giữ toàn bộ photo DD. Ext‑1 có 1.000 sketch, Ext‑2 có 840. DD đạt 76,423 và 74,508. Đọc cực đại theo từng từ khi bỏ một trong 3.072 kênh MLP hoặc giữ nguyên đạt 76,504 và 73,561. Chênh +0,081 [−0,540, +0,676] và −0,947 [−2,314, +0,094]. Không đạt mức tăng đã đăng ký. Trong số sketch có tên chuẩn hạng ngoài 512 ở DD, chỉ 1/132 và 0/160 lên top 32. Kết quả bác bỏ phép đọc này, không loại trừ hiệu ứng phối hợp của nhiều kênh. Chưa tuyên bố tính mới.

Dùng chung RGB, CLIP B/32, từ điển, β=90 và dot. Xem `plan.md`, `scores.csv`, `tail.csv`, `class_ap.csv` và `vs.csv`. Chạy lại bằng `start295.py` với tên thư mục mới, rồi `report295.py` cùng tên. Kiểm tra A-B-A, đổi thứ tự, khởi động lại, đổi thứ tự và kích thước gallery đều giữ xếp hạng trên ca kiểm tra. Thống kê theo hạng tên chỉ tính sau chấm. Hai split đều thuộc giai đoạn phát triển. Không chạy TU.
