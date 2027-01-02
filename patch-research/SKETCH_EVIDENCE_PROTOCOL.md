# Giữ hay bỏ hướng khai thác ngữ nghĩa từ hai bản của cùng sketch?

[Đối chứng vị trí](OPEN_DISTANCE_RESULTS.md) không cho lợi thế rõ so cách tô đơn giản. [Bản tô và bản gốc](FILL_CHOICE_RESULTS.md) khi dùng riêng và trung bình cho các nhóm được cứu khác nhau. Cần giải thích lợi ích của bản thứ hai trước khi tiếp tục. [P749–754](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P749/README.md) đã chỉ ra thứ tự từ quan trọng khi so hai bản do người vẽ. Ở đây chỉ dùng một sketch.

## Phép thử đã khóa

Gọi q, z là phân bố từ Q của bản gốc và bản biến đổi, p là B của photo, đều ở hệ số 90. Đi từ q·p tới (q+z)·p/2 bằng ba thay đổi cộng được theo Δ=(z−q)/2.

1. Nâng xác suất từ nằm ngoài 16 từ đầu của q. Đây là từ yếu ở bản gốc, không gọi là chưa từng xuất hiện.
2. Nâng xác suất từ thuộc 16 từ đầu của q.
3. Hạ các xác suất giảm ở mọi vị trí.

Đo đủ tám tổ hợp trên toàn tập. Chia đóng góp bằng trung bình sáu thứ tự thêm, cả mAP lẫn xác suất trắng top 200. Tổng thay đổi phải khớp. Không cần chuẩn hóa lại ở bước trung gian vì chỉ nhân điểm một sketch với hằng số dương. So với tráo cùng lượng tăng trên các ID ngoài 16, và thay riêng phần tăng ngoài 16 bằng cách ưu tiên các ID sẵn có theo thứ tự q ngoài 16, giữ phổ tăng. So thêm tác dụng của lật ngang và đĩa cố định, không chọn phép tô mới.

Giả thuyết là tô giúp đưa thêm bằng chứng đúng từ các từ yếu của sketch gốc. Chỉ phát triển hướng này nếu phần tăng ngoài 16 góp dương qua hai split, có bằng chứng vượt trả theo thứ tự cũ, và hiệu ứng lớn hơn cách tăng số bản bằng lật đơn thuần. Phân biệt đóng góp trung bình trên mọi thứ tự với độ giảm khi bỏ riêng thành phần đó khỏi điểm cuối. Không xem các đối chứng được thiết kế để phá danh tính như giải pháp thực tế.

Chấm KD-SBIR toàn tập, ảnh trùng giữ nguyên, hoán vị cố định seed 42, báo P@K, trắng, hạng đầu. CI 95% ghép lớp, 10.000 lượt seed 42. Không dùng TU-Berlin hay nhãn cho hàm điểm. Kiểm tra trùng số các đầu mút với lần chạy trước và thêm, bớt, đảo, lặp ảnh ở cả hai phía từ vector CLIP. Không dùng ảnh truy vấn hay photo nào khác để quyết định đóng góp.
