# Dấu âm của CLS hay phần được trả về patch?

Phân tích phụ của [thử nghiệm 19](repel-protocol.md). Đặt sau khi biết điểm trung bình của các trạng thái gốc, phản chiếu, ngắt, đặt 0 và đảo dấu, trước khi đo khoảng các hiệu thành phần dưới đây. Không trích xuất hay chấm thêm cấu hình.

Ký hiệu $p=a_{i0}$ là khối lượng nhận từ CLS, $z=\sum_{j>0}a_{ij}v_j$ là thông điệp ngoài CLS. Vẫn dùng xác suất gốc trong z. So bốn hiệu mAP ở cùng vị trí attention, đều thay cả hai miền. Chúng không phải bốn thành phần cộng được với nhau.

| So sánh | Thay đổi thông điệp khi giữ nguyên phần khác |
|---|---|
| Đặt 0 trừ gốc | $-p v_0$ |
| Đảo dấu trừ đặt 0 | $-p v_0$ |
| Ngắt trừ đặt 0 | $+p v_i$ |
| Phản chiếu trừ đảo dấu | $+2p v_i$ |

Dùng 50.000 bootstrap ghép 25 lớp với Bonferroni đồng thời 95% cho bốn hiệu. Không xem so sánh với p và 2p là quan hệ liều đáp ứng vì trạng thái CLS của hai cặp cũng khác nhau. Chỉ kết luận việc trả thêm value của patch nhận gây hại trong hai cặp khi cả hai cận trên đều âm. Không thử lại tỷ lệ khác và không dùng bảng này để chọn ứng viên.
