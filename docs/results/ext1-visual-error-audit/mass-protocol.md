# Xác suất đọc CLS điều khiển cường độ ở mức nào?

Phân tích sau [thử nghiệm phản chiếu](repel-results.md) đã bị loại. Đặt trước khi chấm các đối chứng trung gian. Nhánh research/cls-attention-mass. Giữ nguyên Ext‑1, OpenAI CLIP ViT‑B/32, seed 42, từng ảnh độc lập và evaluator. Không có ứng viên thứ 20 ở đây. Không đổi dấu, dò trọng số, sửa điểm hay chọn lại cấu hình đối chứng.

[When Attention Sink Emerges in Language Models, ICLR 2025](https://arxiv.org/abs/2410.10781) chỉ ra rằng token nhận nhiều attention đôi khi chủ yếu giữ khối lượng xác suất. [Gated Attention, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/904e89bb4e632e75fb47f093b620b257-Paper-Conference.pdf) nghiên cứu cổng phụ thuộc truy vấn và từng head trên đầu ra attention. Các kết quả này thuộc mô hình ngôn ngữ. Cần kiểm tra có phải khối lượng CLS trong CLIP cũng giúp điều khiển việc truyền value khi CLS không trực tiếp gửi thông tin.

## Đẳng thức và đối chứng

Tại block 11, với truy vấn của patch i và head h, gọi p là xác suất softmax của nguồn CLS. Điều kiện hóa trên các patch cho thông điệp m. Khi đặt value CLS bằng 0, thông điệp đúng bằng g nhân m. Khi xóa cạnh rồi chuẩn hóa lại, thông điệp bằng m. Cả hai phép đã có từ lần trước. Cổng g được tính trên từng ảnh.

$$
g_{ih}=1-p_{ih}=\mathrm{sigmoid}\Big(\mathrm{logsumexp}_{j>0}\ell_{ihj}-\ell_{ih0}\Big),\quad
m_{ih}=\sum_{j>0}\mathrm{softmax}_{j>0}(\ell_{ihj})v^h_j.
$$

Giữ m và đầu chiếu gốc, thay g lần lượt bằng trung bình toàn bảng 49 × 12 của ảnh, trung bình mỗi hàng i hoặc trung bình mỗi cột h. Cả ba là các phép chiếu bình phương tối thiểu, không chọn nhiệt độ hay mức giảm cố định từ dữ liệu. Đo riêng thay cổng chung của ảnh bằng bảng đầy đủ ở một trong hai miền, đối tác dùng cổng chung. Các lượt chấm lại cổng g gốc, xóa cạnh và CLIP gốc phải trùng dữ liệu trước.

## Phân tích

Gọi B là mAP khi xóa cạnh, I dùng cổng chung của ảnh, P riêng vị trí, H riêng head và F dùng đủ bảng g ở hai miền. Đo F trừ B, I trừ B, F trừ I. Trung bình hai thứ tự để phân bổ phần F trừ I cho vị trí và head. Báo thêm tương tác F trừ P trừ H cộng I. Đây là so sánh các phép giữ thông tin, tương tác gồm cả thay đổi của bảng g lẫn tác động của mạng phi tuyến. Dùng Bonferroni đồng thời 95% cho sáu đại lượng bằng 50.000 bootstrap lớp ghép, seed 42. Báo thêm hiệu chính thay cổng theo miền, hiệu hai miền và tương tác với bốn khoảng đồng thời riêng.

Chỉ theo đuổi nội dung thay đổi theo vị trí hoặc head nếu F trừ I có cận dưới dương và phân bổ cho thành phần tương ứng cũng có cận dưới dương. Khi phần lớn điểm được trả lại nhờ I, chưa thể suy ra một hệ số cố định dùng cho mọi ảnh là đủ. Không dùng thống kê ảnh khác để thử giả thuyết đó. Đo phân rã phương sai g theo hàng, cột và phần còn lại riêng từng ảnh trước khi tổng hợp. Không so độ lớn phương sai và mức tăng AP như các số cùng đơn vị.
