# Tên tốt hơn hay nhiều tên giúp nhau xếp hạng?

22/12/2026 · `research/b1-single-name-explanation` · Nền `4922e206`. [Thứ tự tên và dãy đáp ứng](role_b1spectrum.md) đo tương tác +1,929 [0,943, 3,057] giữa thay thứ tự tên phía sketch và thay dãy photo. Nếu từng tên đơn lẻ nghe theo thứ tự mới đã xếp hạng tốt, cơ chế cần chú ý là khả năng chọn tên của sketch. Nếu lợi ích chỉ có khi cùng đọc nhiều tên, câu hỏi cần thiết là cách các tên tự xác nhận hoặc triệt tiêu nhau qua nhiều photo. Đổi cả hai cách đọc liên tục không phân biệt được hai giả thuyết đó.

Đối với mỗi trong bốn cách đọc photo j, chấm **tất cả** 601 truy vấn một tên eᵢ lên đủ 17.100 photo giữ trùng. Tên lấy từ Open Images của B1, không dùng danh sách lớp test. B1 với eᵢ dùng Aᵢ/‖Aᵢ‖. Gọi a(c,i,j) là AP khi đo thứ tự này bằng lớp c, chỉ gán sau khi đã có điểm. Với mỗi trong bốn p phía sketch và từng j, kỳ vọng AP khi lấy đúng một tên theo p là E=Σᵢ pᵢ a(c,i,j). Tính trực tiếp, không lấy mẫu. Ký hiệu D là AP của truy vấn đầy đủ đã lưu ở mỗi ô, H là AP nếu chỉ giữ tên đầu, U là AP cao nhất của một tên trong 601 với lớp c. Khi đó

$$ D = U - (U-E) + (D-E) = H + (D-H). $$

U chỉ là cận của truy vấn một tên, dùng nhãn trên cùng gallery nên thiên lạc quan. Mọi phân tích đều làm trên Ext‑1 phát triển. Truy vấn đủ có thể vượt U. D−E đo tác dụng lấy trung bình **trước** khi xếp hạng so với trung bình AP khi chọn một tên, kể cả hiệu ứng làm nhọn của p. Không gọi đó là tương tác ngữ nghĩa thuần. D−H kiểm soát khác biệt độ phân tán khi so với chọn tên có xác suất cao nhất.

Dùng tính tuyến tính của phân rã bốn yếu tố để tách đúng tương tác +1,929 và chênh W₀ trừ B1 trên E và D−E, sau đó kiểm tra lại với H và D−H. Chỉ quy lợi ích cho việc từng tên riêng tốt hơn nếu phần E lớn hơn D−E và phần H lớn hơn D−H với CI95 dương ở cả @all và @200. Chỉ quy theo chiều ngược lại khi cùng thỏa điều kiện đối xứng. Báo có bao nhiêu lớp D lớn hơn U. Tính AP bằng evaluator hiện hành, kiểm tra trên hàng đối chiếu, bootstrap ghép cụm 25 lớp 5.000 lần seed 42. Không chọn từ theo U, không đưa nhãn hoặc AP của bất cứ từ nào vào thuật toán. Phép tách không tạo ra điểm method.
