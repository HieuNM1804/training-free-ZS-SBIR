# Thử nghiệm chẩn đoán về danh tính ảnh lân cận

Đã biết QG đạt 84,05 / 77,65 với nhóm 200 ảnh. Kết quả này chưa giải thích vai trò của quan hệ gần trong cùng lớp. Không thay mô hình, điểm truy vấn, quy tắc chuẩn hóa hay kích thước nhóm. Chỉ dùng nhãn cho can thiệp chẩn đoán ngoại tuyến. Không được dùng con số sau can thiệp làm thành tích truy hồi.

Đặt N_i là danh sách 200 ảnh gần photo i theo CLIP gốc, loại i. Đặt n_ic là số ảnh lớp c trong danh sách. Nếu chỉ cần thành phần lớp, một mẫu ngẫu nhiên không hoàn lại từ mỗi lớp c với đúng n_ic ảnh, loại i, cung cấp một nhóm có cùng thành phần. Nếu ảnh gần mang thêm thông tin quan trọng trong từng lớp, thay chúng theo cách này sẽ làm giảm điểm. Nếu các ảnh gần có lỗi từ vựng tương quan, lấy mẫu có thể tăng điểm. Thử năm seed 42 đến 46 trên cả hai split, mỗi lần hoán vị chung trong từng lớp trước khi lấy các hàng của danh sách cũ. Nếu i xuất hiện thì đổi với ảnh ban đầu được ánh xạ từ i để loại tự đóng góp. Giữ cả các ảnh thuộc lớp sai và tỉ lệ từng lớp. Mỗi ứng viên dùng đúng 200 ảnh khác nhau.

Đại lượng chính là AP gốc trừ trung bình AP sau can thiệp, ghép cặp theo sketch. Báo toàn bộ seed, khoảng bootstrap 95% theo lớp, 10.000 lần seed 42. Chỉ coi tính gần trong lớp là lợi thế lớn nếu cận dưới lớn hơn một điểm trên cả hai split. Nếu cận trên dưới âm một điểm, ưu tiên nghiên cứu dư thừa trong nhóm. Nếu kết quả lẫn lộn hoặc khoảng rộng, chưa khẳng định. Mốc một điểm là quy ước sàng lọc nghiên cứu. Không kết luận tương đương chỉ vì thiếu ý nghĩa thống kê. Đọc thêm AP toàn gallery và AP@200 trên cả hai split để kiểm tra khác biệt do độ sâu.

## Kết quả

Kế hoạch nằm ở `b46417af`. Dấu trong bảng là gốc trừ hoán đổi. Số âm nghĩa là hoán đổi có điểm cao hơn. Phép hoán đổi cần nhãn gallery. Đây là chẩn đoán, không phải kết quả của phương pháp training-free.

| Split | Chỉ số | Gốc | Sau hoán đổi, 5 seed | Chênh lệch [95%] |
|---|---|---:|---:|---:|
| Ext-1 | mAP toàn gallery | 84.05 | 85.90 | -1.86 [-2.95, -1.04] |
| Ext-1 | mAP@200 | 83.98 | 84.32 | -0.34 [-0.81, +0.16] |
| Ext-1 | P@200 | 83.62 | 84.14 | -0.52 [-0.91, -0.10] |
| Ext-2 | mAP toàn gallery | 78.54 | 80.30 | -1.76 [-3.02, -0.84] |
| Ext-2 | mAP@200 | 77.65 | 77.38 | +0.27 [-1.00, +2.11] |
| Ext-2 | P@200 | 76.90 | 77.11 | -0.21 [-1.00, +0.78] |

Khoảng 25,53% và 27,08% ảnh lân cận vẫn trùng sau hoán đổi. Mã kiểm tra từng vị trí giữ lớp, không trùng ảnh trong mỗi hàng và không chứa chính ảnh đích. Từng seed nằm trong [Ext-1](patchstudy/ce_identity_1.json) và [Ext-2](patchstudy/ce_identity_2.json).

**Không đạt tiêu chí đã đặt.** Ext-1 có bằng chứng rằng chỉ giữ các ảnh gần nhất làm giảm mAP toàn gallery so với đối chứng có nhãn. Trên Ext-2, khoảng cho mAP@200 trải qua 0. Chưa thể quy mức tăng toàn gallery cho lỗi từ vựng tương quan. Thay ảnh cũng làm thay đổi góc nhìn, nền và độ điển hình của đối tượng. Khoảng theo lớp chỉ phản ánh năm hoán vị đã chạy.
