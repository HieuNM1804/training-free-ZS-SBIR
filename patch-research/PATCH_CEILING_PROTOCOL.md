# Chi phí của việc chỉ tìm tên yếu trong các patch sketch

[Trùng vị trí](LOCATION_TEST_RESULTS.md) bị loại. Khoảng 2/3 tên đúng ngoài 32 của Q có mặt trong 32 từ đầu của ít nhất một ô mực. Nhưng danh sách này giữ lại trung bình 236 / 230 từ, đủ để danh sách chủ yếu là từ toàn hình cũng đã xếp khá cao. [Tăng riêng tên đúng](PROPOSAL_BOUNDS_RESULTS.md) có thể đạt 81,20 / 82,63 nếu biết đáp án. Trước khi đầu tư vào một bộ chọn khác cần kiểm tra phần AP được phục hồi với thông tin từng patch.

## Hậu kiểm

Cố định Q gốc, P376, B, 32 đề cử mỗi photo, phép nâng tới q hạng 32. Tạo danh sách ứng viên ngoài 32 cho từng sketch độc lập. So sánh các miền sau cùng một số lượng tên theo từng truy vấn.

- Hợp các top 32 của ô có mực. Mực theo đúng stroke_erase. Đối chứng nhận đúng số tên ngoài 32 từ thứ tự Q gốc, thêm đối chứng cùng số từ theo FP toàn hình bỏ 32 của Q.
- Giữ các tên đã qua kiểm tra trùng vị trí. So cùng số lượng từ Q và đối chứng chỉ lấy từ ô chứng kiến rồi xếp theo Q như lần trước. Dùng lại đúng quy tắc đã dừng, không thay đổi tiêu chí.
- Đối chứng lý tưởng không hạn chế từ yếu phía sketch.

Sau khi tạo đầy đủ danh sách, chỉ evaluator mới nhìn tên. Nếu danh sách chứa tên đúng y và y trong 32 từ của photo, nâng hạng tử y của sketch lên mức q hạng 32 khi so với photo đó, cả đúng và sai. Thiếu ánh xạ, y ở sẵn trong 32 hoặc không vượt điều kiện thì giữ điểm gốc. Đo AP khi buộc dùng trên mọi truy vấn đủ điều kiện, và trần lựa chọn theo AP thật giữa chính thứ hạng này với gốc. Đó chỉ là trần chọn hoặc không chọn đúng tên, không phải trần chọn mọi từ hay phép chấm khác.

Tách hạng 33–512 và ngoài 512, dùng điểm đóng góp vào mAP toàn bộ. Đo phần lợi riêng khi đúng tên chỉ có trong hợp các ô và vắng ở danh sách Q cùng số lượng, chiều ngược lại, số sketch. Cùng cách cho FP. So với hai bản và P376 trên toàn bộ ảnh. Không triển khai bộ chọn mới nếu hợp patch kém hoặc không khác rõ đối chứng cùng số lượng ở một trong hai split, hoặc nếu lợi thế dựa phần lớn trên các tên Q cũng đã tìm ra. Không dùng nhãn tạo ứng viên hay thay đổi thuật toán. Không mở TU-Berlin.

Chạy trên training-free.ipynb, A100. Giữ cùng hoán vị và bootstrap 10.000 lượt theo lớp seed 42. Đối chiếu KD-SBIR cả hai bảng gốc và các thứ hạng hậu kiểm. Tái hiện số tên, tỷ lệ phủ và điểm cũ, chấm bổ sung P@K, trắng top 200 và hạng ảnh đúng đầu. Đây là chẩn đoán, không có phương pháp truy hồi mới.
