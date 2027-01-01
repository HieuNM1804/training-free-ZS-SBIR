# Cho phép nhiều tên ngoài C cùng tranh quyền mô tả một photo

[Phép đề xuất một tên](OPTIONAL_NAMES_RESULTS.md) có khối lượng trung vị ngoài C chỉ 5,8% / 6,6%, tăng mAP@all nhưng giảm mAP@200. [Dùng thang của sketch](LEXICAL_FALLBACK_RESULTS.md) cũng không vượt cách trộn đơn giản. Giữ sketch Q và mọi tên của P376. Thử một mô hình xác suất ở photo, trong đó thời điểm kết thúc phụ thuộc vào sự tập trung của chính phân bố p.

Trong chuỗi mẫu độc lập theo p, dừng ở tên trong C đầu tiên hoặc khi một tên ngoài C xuất hiện lần thứ hai, tùy sự kiện nào đến trước. Mục đích là giảm tác dụng cộng dồn của hàng chục nghìn tên ít liên quan, vẫn để mọi tên ngoài C cạnh tranh bằng tín hiệu riêng. Một ảnh duy nhất tạo ra p. Lặp mẫu từ p chỉ là mô hình toán học, không cung cấp quan sát mới về vật. Tiền lệ gồm [thời gian lặp khi xác suất khác nhau](https://statistics.berkeley.edu/tech-reports/524) và [First-to-Repeat Sampling](https://arxiv.org/abs/2612.08857). Chưa khẳng định novelty của quy tắc bất đối xứng cho SBIR.

Nhúng chuỗi vào quá trình Poisson cường độ 1. Với b là tổng xác suất C và D là phần ngoài, xác suất chưa dừng ở thời điểm t là

$$S(t)=\exp(-t)\prod_{i\in D}(1+p_i t).$$

Mật độ kết thúc bởi tên trong C là S(t)pᵢ và ngoài C là S(t)pᵢ²t/(1+pᵢt). Tích phân riêng từng tên cho phân bố r. Chấm q·r. Tính tất định trong double bằng Gauss–Legendre trên thời gian đã chia thang với độ dài chọn sao cho S ở đầu cuối dưới 1e−11. Kiểm tra sai số tổng, lặp lại với số điểm gấp đôi trên mẫu, so với liệt kê chuỗi không lặp trên ví dụ nhỏ và kiểm tra tính độc lập của từng cặp. Không suy ra tên từ gallery.

Đối chứng chính gồm P376, FP, chỉ C, mô hình một tên, giữ tổng khối lượng ngoài C rồi chia theo p hoặc p², đảo quy tắc hai tập, yêu cầu mọi từ đều lặp, tập ngẫu nhiên cùng số lượng và một mô hình đơn giản cho phép tên ngoài thắng qua hai lần liên tiếp (khởi động lại khi hai tên khác nhau và không có tên trong C). Phân bố cuối của đối chứng liên tiếp được tính theo các khối độc lập tối đa hai lượt. Chấm hai split, mAP, P@K, tỷ lệ trắng, hạng đầu, độ sâu, CI ghép lớp 10.000 lần seed 42. Chỉ theo đuổi nếu đủ +5 so FP, vượt P376 ở cả hai split và phân biệt được với đối chứng cùng khối lượng. Không mở TU.
