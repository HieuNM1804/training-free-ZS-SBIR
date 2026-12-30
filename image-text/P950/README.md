# P950–951 · Khi đổi một cặp từ, ảnh nào đổi hạng?

Chẩn đoán trên mẫu P947. Mỗi tập 40 sketch mỗi lớp, 1.000 / 840 sketch, 17.100 / 12.552 photo. Cặp DD sát điểm không chứa tên thật. Nhãn chỉ dùng sau khi tính điểm. Các tỷ lệ có trọng số theo độ lớn thay đổi AP, không phải mAP. Cụm lớp bootstrap 10.000 lần seed 42.

P950. Dùng dấu chênh AP từng từ trên nửa gallery kia. Theo lớp đúng là 80,69 / 89,39%, trung bình lớp sai 49,44 / 47,74%, lớp sai có tổng AP hai từ cao nhất 16,80 / 9,82%. Hiệu ứng phụ thuộc lớp chấm. Không suy ra làm sao dự đoán lớp, chưa kiểm soát lợi thế chọn đối thủ. Nhóm tổng AP dưới 0,02 không có trọng số ở Ext-1. [Thiết kế](plan.md) · [Bảng](effects950.csv).

P951. L và R là AP sau khi dồn khối lượng sang trái và phải. U lấy điểm L cho ảnh đúng và R cho ảnh sai, V đảo lại. Đóng góp ảnh đúng (L−R+U−V)/2. Ảnh sai nhận phần còn lại. Tỷ trọng tuyệt đối ảnh đúng trên toàn gallery 47,64% [41,45, 53,68] / 49,28% [45,39, 53,35]. Khi thay mẫu số @200 bằng hằng số để kiểm tra độ nhạy, còn 49,82%. Hai phía triệt tiêu 19,46 / 17,90% tổng độ lớn. Không đạt điều kiện ưu tiên một phía. [Thiết kế](plan951.md) · [Bảng](effects951.csv).

Trên từng T4, thời gian P950 là 25,0 / 14,7 giây, P951 là 202,7 / 41,8 giây. Chạy transfer.py abd630 MÃ launch rồi fetch.py MÃ cho p950, p951 sau P948c. Chạy report950.py và report951.py. Các điểm ở hai đầu khớp P947b và P948. Không dùng U,V để suy luận.
