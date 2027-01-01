# Một bảng, hai địa chỉ và CLIP gốc

[Giao thức 66b348ec](SHARED_TABLE_PROTOCOL.md) · [Mã 1eb2b40b](patchstudy/shared_table.py) · [Ext-1](patchstudy/shared_table_1.json) · [Ext-2](patchstudy/shared_table_2.json)

**Bỏ thay đổi attention, đồ thị lân cận và ngưỡng chia nhóm vẫn đạt 79,63 / 74,13.** So với FP, chênh +10,47 [6,44, 14,83] và +9,43 [4,64, 14,18]. Trên các nửa photo đích được loại khi tạo bảng, chênh +9,87 [5,86, 14,18] và +10,78 [6,28, 15,14]. Mỗi ảnh đầu vào dùng một địa chỉ 8 bit, tra bảng B. B dùng chung cho cả hai phía. Cần thêm số lượng theo hàng và 256 vector từ. Bảng được tạo từ một tập photo có cùng phân bố lớp. Hai nửa không đo chuyển miền hay chuyển lớp.

| Quy tắc | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| CLIP cosine | 30,16 | 36,18 | 30,27 | 35,37 |
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| Hai vector xác suất đầy đủ 256 chiều | 80,43 | 75,27 | 80,48 | 75,29 |
| Một bảng với CLS gốc | 79,63 | 74,13 | 79,07 | 74,08 |
| Chỉ dùng từ có nhóm photo | 79,66 | 74,33 | 79,15 | 74,40 |
| Chọn từ nguyên bản của sketch | 76,17 | 68,82 | 75,58 | 68,45 |
| Chỉ dùng đường chéo | 78,48 | 74,58 | 77,97 | 74,36 |
| Theo đóng góp tổng | 78,61 | 73,55 | 78,10 | 73,41 |
| Trọng số các hàng bằng nhau | 78,24 | 70,94 | 77,64 | 70,49 |
| Tính tương quan trước khi gộp photo | 79,67 | 74,36 | 79,17 | 74,25 |
| Nhóm có tích vô hướng lớn nhất, tra theo ID | 77,73 | 72,18 | 77,16 | 72,01 |
| Nhóm có tích vô hướng lớn nhất, so hai tâm | 78,90 | 72,52 | 78,57 | 72,80 |
| Tâm theo cosine, so hai tâm | 76,59 | 68,44 | 76,41 | 68,96 |
| Đảo bảng với ID hoạt động | 78,45 | 74,19 | 78,54 | 74,10 |
| Giữ sketch liên tục | 79,24 | 73,92 | 79,03 | 74,56 |
| Đổi cách đọc sketch sang Q | 79,97 | 75,11 | 79,52 | 74,95 |

Điểm chính hơn từ mạnh nhất +3,46 [2,22, 4,78] và +5,30 [3,25, 7,43]. Bỏ tần suất khi chiếu lên hàng B làm giảm 1,40 [0,05, 2,91] và 3,18 [0,64, 5,94]. Tuy nhiên, so với chỉ đường chéo của phép chiếu, chênh +1,15 [−0,21, 2,51] và −0,45 [−2,84, 1,75]. So với P376, chênh +3,19 [0,43, 6,30] và −1,20 [−3,84, 1,15]. Không nhận đóng góp tăng điểm từ từng cơ chế phụ.

Ở Ext-2 có 995 sketch chọn cột chưa bao giờ đứng đầu ở photo. Đảo bảng bằng đệm 0 với các ID này sẽ gây hòa toàn bộ, vì vậy chỉ so chiều thuận và đảo ở tập ID hoạt động. Tập này có 250 / 236 từ. Xếp theo chiều thuận đạt 79,66 / 74,33 và chiều ngược đạt 78,45 / 74,19. Chưa có bằng chứng mạnh cho chiều tra ở cả hai split. Lưu ý việc khớp ID không định nghĩa Hamming.

Nhánh research/sketch-shared-table, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị tương tự](INDEPENDENT_ADDRESS_RESULTS.md), chạy shared_table.py. Công thức tương quan ghép theo số photo khớp với cộng qua mọi cặp nhóm ở 32 sketch đầu mỗi lần lập bảng. Sai số cực đại của giá trị được chọn bằng 0. Năm hoán vị hòa 42–46, khoảng 95% bootstrap lớp theo trung bình mỗi sketch, 10.000 lượt seed 42, chưa hiệu chỉnh nhiều phép thử. Hai split phát triển. Chưa đo TU-Berlin.
