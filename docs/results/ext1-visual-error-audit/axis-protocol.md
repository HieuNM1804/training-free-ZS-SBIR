# Các chiều có biên độ lớn đóng góp bao nhiêu vào lỗi?

Phân tích tiếp sau [đối chứng cơ sở](coordinates-protocol.md). Không chọn hoặc xóa chiều, không đổi cosine hay thứ hạng. Cố định toàn bộ dữ liệu Ext‑1 ở cả ba cơ sở. Không dùng kết quả so sánh để suy ngược hệ tọa độ có điểm tốt nhất. [APE](https://arxiv.org/abs/2304.01195) phân tích độ phân biệt của kênh theo lớp với ví dụ hỗ trợ. Ở đây phân biệt hai nguồn ưu thế của một chiều, dựa vào giá trị hiện tại của riêng một ảnh hoặc độ lớn đáp ứng từ trọng số cố định của mạng.

## Định nghĩa không có ngưỡng chọn kênh

Gọi r là hạng tăng của một chiều trong 512 chiều, lấy trung bình khi bằng nhau. Với mỗi cặp sketch q và photo g, hệ số tải của chiều i là $w_i=(r_i-0,5)/512$. Trung bình đều 512 hệ số bằng 0,5. Xét ba cách gán hạng

1. Độ lớn tuyệt đối tọa độ của q trong ảnh hiện tại.
2. Độ lớn tuyệt đối tọa độ của g trong ảnh hiện tại.
3. Độ dài cột của phép chiếu tuyến tính M từ 768 chiều sang 512 chiều ở đầu đọc gốc, như [đáp ứng dịch chuyển](shift.md). Khi chuyển cơ sở theo U, dùng MU. Không sử dụng dữ liệu để xây dựng cách gán hạng này.

Với mỗi cách, tính phần đóng góp chẩn đoán $\sum_i w_i q_i g_i$. Xét hai tổng có dấu cho mỗi truy vấn. Tổng thứ nhất là trung bình trên photo đúng trừ trung bình trên photo sai. Tổng thứ hai là phần điểm nghiêng về photo sai trên tất cả cặp đảo, nhân trọng số mất AP $1/(P r_j)$ [đã xác định](burden.md). Kiểm tra tổng không trọng số chiều trong mọi cơ sở phải bằng nhau và dùng đúng cùng cặp đảo lấy từ cosine gốc. Không diễn giải một phần có dấu là xác suất.

Chỉ số là tỷ số tổng có tải trên tổng không tải, lấy trên đủ các truy vấn. Đo T bằng chỉ số của lỗi trừ chỉ số phân biệt lớp. T dương nghĩa là các chiều xếp cao chiếm phần lớn hơn ở lỗi so với ở tín hiệu nhận dạng. T âm chỉ hướng ngược lại. Đối chứng thay cơ sở cho biết điều này có còn vượt hiệu ứng của việc xếp hạng độ lớn trong một hệ trực chuẩn chung hay không.

## Điều kiện diễn giải

Với từng cách gán hạng, đo T trên trục gốc và hai chênh lệch T gốc trừ T ở hai cơ sở đối chứng [Hadamard và Haar đã khóa](coordinates-protocol.md). Khoảng đồng thời 95% Bonferroni cho chín phép thử, 50.000 bootstrap ghép cụm 25 lớp, seed 42. Tính lại tỷ số trong từng mẫu, kiểm tra mọi mẫu có mẫu số dương. Chỉ gọi ưu thế của kênh lớn trong lỗi là đặc thù của trục gốc nếu cả ba khoảng cùng dương. Báo cả chiều ngược nếu cả ba cùng âm. Nếu không, không đề xuất triệt kênh theo quy tắc đó. Các số đo chỉ phục vụ phân tích sau khi đã có điểm. Chưa có tuyên bố về quan hệ nhân quả.
