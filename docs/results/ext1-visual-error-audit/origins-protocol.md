# Tín hiệu đọc đều đến từ đâu trong ViT?

## Giao thức chẩn đoán định trước

[Phép đo trước](readout.md) cho thấy U chiếm 60,18% biên ở các cặp xếp ngược phía sketch, so với 32,31% biên phân lớp. [Can thiệp trực tiếp](dc-results.md) không vượt ngưỡng giữ lại. Không chỉnh tiếp hệ số DC. Mục tiêu mới là phân biệt lỗi gắn với đầu vào, thành phần hằng và thông điệp phụ thuộc ảnh được ghi vào residual stream.

[RepDecompose](https://arxiv.org/abs/2406.01583) phân rã tín hiệu qua các phép biến đổi của ViT. [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) cho thấy vùng ít thông tin vẫn có thể dùng làm vùng nhớ nội bộ. Vì thế không mặc định ô trống tương đương nhiễu. Dùng cùng ảnh và cùng trọng số. Phân tích chỉ trên Sketchy Ext‑1 sau khi xếp hạng.

## Đồng nhất thức

Gọi $P$ là phép trừ trung bình trên kênh. Tại LayerNorm bất kỳ đặt $L_i(x)=\gamma P x/s_i$ với $s_i$ lấy từ đầu vào thật ở patch i và có epsilon. Khi đó $\mathrm{LN}(x_i)=L_i(x_i)+\beta$ đúng tại điểm đang phân tích. Nếu thay đổi ảnh, các mẫu số phải được tính lại.

Mỗi nhánh residual có dạng $F(\mathrm{LN}(X))$. Tách $F(\beta)$ khi mọi token cùng nhận vector bias khỏi phần còn lại. Với attention không mask, đó là phép chiếu output của cùng value hằng vì tổng xác suất bằng 1. Với MLP dùng đầy đủ hai lớp tuyến tính và QuickGELU ở đầu vào bias. Đây là một quy ước quy trách nhiệm. Thay gốc khai triển có thể thay đổi cách phân bổ.

Ở đầu vào, dùng tính tuyến tính của convolution không bias để tách response của màu RGB trung bình trong mỗi patch và phần biến thiên quanh trung bình. Tách riêng embedding vị trí. Áp $L_i$ ban đầu với mẫu số gốc. Cộng tất cả 22 thông điệp phụ thuộc ảnh và phần hằng, sau đó dùng $L_i$ trước readout, phép chiếu value, phép chiếu đầu ra và cùng chuẩn của embedding gốc. Chỉ tính trên đường U. Đầu vào thật của encoder giữ nguyên.

## Phép đo khóa

- Bảy nhóm trước khi xem kết quả gồm màu trung bình, biến thiên trong ô, vị trí, hằng trong residual stream, attention phụ thuộc ảnh, MLP phụ thuộc ảnh và bias LayerNorm ngay trước readout. Hằng trong residual gồm bias sau nhúng patch cùng các đáp ứng hằng từ 22 nhánh. Sau khi nhân hệ số LN và chuẩn đầu ra, phần hằng này vẫn thay đổi theo ảnh.
- Tính chênh tỷ trọng giữa biên cặp đảo và biên phân lớp ở phía sketch như [giao thức trước](readout-protocol.md). Tính đóng góp vào độ lệch hướng hai miền khi tham chiếu là 14.600 photo ngoài danh sách nguồn. Đối chiếu tổng của từng phép tính với U bằng xếp hạng và vector cũ, gồm cả 5.000 mẫu bootstrap theo 25 lớp, seed 42. Tỷ trọng chia cho biên toàn mô hình. Không đổi mẫu số sang riêng U.
- Chỉ ưu tiên nhóm có chênh tỷ trọng dương và mức đóng góp vào biên hướng âm với khoảng đồng thời Bonferroni cho 14 kiểm tra. Dùng thêm 50.000 lượt lấy mẫu cho cận đuôi. Báo riêng từng lớp mạng như mô tả thăm dò, không chọn lớp mạng bằng cách lấy cực trị. Không suy ra xóa cả nhóm sẽ cải thiện mAP. Không xây biến đổi từ các trung bình test.
