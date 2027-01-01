# Mã hóa bất đối xứng có vai trò gì?

[Giao thức daea20ff](ADDRESS_CONTROLS_PROTOCOL.md) · [Mã 47ff2093](patchstudy/address_controls.py) · [Ext-1](patchstudy/address_controls_1.json) · [Ext-2](patchstudy/address_controls_2.json)

**Đổi phía photo sang 256 tâm cụm vẫn giữ được điểm khi sketch chọn bảng theo tương quan.** Khi áp dụng quy tắc chọn tâm Euclid của photo cho cả sketch, kết quả thấp hơn nhiều. Tuy nhiên chỉ cần đổi cách chọn tâm sketch sang cosine thì khoảng cách đã hẹp hơn. Cần so cả với đường chéo của ma trận tương quan trước khi kết luận.

| Mã sketch | Mã photo | Điểm | Ext-1 | Ext-2 |
|---|---|---|---:|---:|
| FP liên tục | FP liên tục | Cosine | 69,159 | 64,692 |
| 8 bit SVD và QR | 8 bit | Hamming | 42,263 | 50,098 |
| 8 bit có trừ tâm | 8 bit | Hamming | 41,601 | 39,716 |
| Tâm Euclid | Tâm Euclid | Tích vô hướng | 70,598 | 57,349 |
| Tâm theo cosine | Tâm Euclid | Tích vô hướng | 80,754 | 72,234 |
| Tâm theo cosine | Tâm Euclid | Cosine hai tâm | 79,457 | 71,284 |
| Tâm Euclid | Nhóm trung vị | Tích vô hướng | 70,418 | 57,293 |
| Tâm theo cosine | Nhóm trung vị | Tích vô hướng | 80,535 | 72,280 |
| Từ mạnh nhất | Nhóm trung vị | Bảng tra | 76,865 | 69,004 |
| Chỉ đường chéo | Nhóm trung vị | Bảng tra | 80,762 | 75,777 |
| Tương quan | Nhóm trung vị | Bảng tra | 81,945 | 76,238 |
| Tương quan | Tâm Euclid | Bảng tra | 82,153 | 76,767 |
| Liên tục SVD và QR | 8 bit | Hamming bất đối xứng | 44,332 | 51,086 |
| Liên tục có trừ tâm | 8 bit | Hamming bất đối xứng | 43,528 | 40,576 |
| Liên tục 256 | Tâm Euclid | Tích vô hướng | 83,180 | 77,112 |
| Liên tục 256 | Nhóm trung vị | Tích vô hướng | 82,890 | 76,430 |

Giữ nhóm photo tách ở trung vị, thay từ mạnh nhất bằng địa chỉ theo tương quan cho +5,08 [2,19, 8,25] và +7,23 [2,40, 12,08]. So với chọn tâm theo cosine cùng nhóm, chênh +1,41 [−0,26, 3,25] và +3,96 [−0,06, 9,32]. So với chỉ đường chéo, +1,18 [0,13, 2,29] và +0,46 [−1,57, 2,44]. Khi dùng cùng địa chỉ sketch theo tương quan, nhóm trung vị kém tâm cụm 0,21 / 0,53. Chưa xác định được lợi ích riêng đáng kể của cách phân nhóm hoặc hiệp phương sai ngoài đường chéo. So với FP, bản trung vị hơn +12,79 [9,30, 16,59] và +11,55 [7,01, 16,15].

Mỗi ID trong các dòng hai đầu rời rạc tốn một byte, cần thêm bộ chiếu và bảng dùng chung riêng của từng cách. Hamming có ít mức điểm và không cần bảng 256 × 256. Không suy ra thứ tự theo tổng chi phí hay kết quả bài báo gốc. [Hashing-Baseline](https://arxiv.org/pdf/2509.14427) được chuyển sang đặc trưng của nghiên cứu này và dùng gallery không nhãn để tính SVD. Trường hợp hai phía 8 bit là đối chứng bổ sung. Các dòng giữ sketch liên tục được phép dùng nhiều thông tin hơn.

Nhánh research/sketch-address-controls, [chuẩn bị như trước](PREFIX_REGRET_RESULTS.md), chạy address_controls.py qua training-free.ipynb trên A100-SXM4-40GB. Với k-means++ và QR, trung bình ba seed 42–44, các phép còn lại xác định. Năm hoán vị phá hòa 42–46. Ext-1 dùng đủ 30 lượt Lloyd, Ext-2 dùng 28, 25, 29. Mọi lần đều sử dụng đủ 256 tâm phía photo. Khoảng 95% bootstrap ghép theo lớp trên AP trung bình từng sketch, 10.000 lượt seed 42. Chưa bao gồm sai khác do chọn thuật toán hay hiệu chỉnh thử nhiều lần. Chưa dùng TU-Berlin.
