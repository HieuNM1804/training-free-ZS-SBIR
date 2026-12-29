# P744–748 · Tín hiệu nằm ở phần nào của biểu diễn?

## P744 · Cùng hình học, đảo dấu logit

Với cùng vector ảnh, đảo dấu toàn bộ logit của cả sketch và photo giữ nguyên mọi moment đồng thời có tổng bậc chẵn. Qua 32.875 từ, β = 90, điểm KD trên mẫu 2.558 / 2.123 sketch và toàn bộ gallery từ 76,95 / 74,47 xuống 16,03 / 20,19. Ánh xạ dãy xác suất ban đầu lên thứ tự đảo cho 13,38 / 19,25. Các thống kê chẵn chưa đủ giải thích thứ hạng. Phép đo không xác định riêng tác dụng của moment bậc ba. [Kết quả](orientation.csv) · [Kiểm tra](verify744.csv).

## P745–748 · 83 lớp tham chiếu D

Tách 49 vector value của photo trước khi gộp ở block cuối, loại hướng thông điệp chung. Đo đáp ứng bằng hướng thị giác và hướng kỳ vọng từ của một sketch. Hai bản vẽ cùng nguồn chỉ tham gia chẩn đoán. Với 24 vùng attention thấp, tín hiệu lặp lại giữa hai bản vẽ không hơn đối chứng tráo. [P745](results745.csv).

P746 chỉ ghép được 14.911/39.840 cặp khác nguồn trong khoảng 5%. Độ phủ 37,43% dưới ngưỡng 50%. Chênh giữa vùng attention cao và vùng tráo cùng kích thước cho đáp ứng dương dùng text là +0,01561, có 52/83 lớp đúng chiều, dưới ngưỡng 60. [P746](results746.csv).

P747 đo trên mọi cặp khác nguồn. Ở 24 vùng attention cao, ảnh đúng thắng 54,77% khi so với ảnh sai gần điểm nhất, cao hơn vùng tráo 1,34 điểm phần trăm [−1,51, +4,15]. Với 25.446 ảnh đúng còn có ảnh sai đứng trên, tỷ lệ thắng khi so với ảnh sai ngay trên là 53,34%, chênh +0,86 [−1,27, +3,00]. P748 kiểm tra vét cạn 1.312 ảnh sai mỗi lượt và xác nhận không có sai khác ở biên. [P747](results747.csv) · [P748](checks748.csv).

Không đạt tiêu chí thử trên Sketchy. Các phép so đều hậu kiểm, không phải cải thiện mAP. Chạy report.py rồi report745.py đến report748.py từ thư mục này với dữ liệu P376, P715, P726. Khoảng tin cậy bootstrap theo lớp 10.000 lượt, seed 42.
