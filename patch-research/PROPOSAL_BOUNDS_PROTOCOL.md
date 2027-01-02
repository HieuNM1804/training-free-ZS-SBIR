# Có thể giữ nguyên mọi tên mạnh và nâng một từ yếu do từng photo đề xuất không?

## Phạm vi và quyết định

[Nhóm lệch phía photo](INVERSION_TERMS_RESULTS.md) chiếm 5,12 / 3,88 điểm mất. [Tám hướng](TILE_ORIENTATION_RESULTS.md) làm hại nặng khi tên mạnh cả hai phía. Cần biết có đáng giữ nguyên các từ đứng đầu và chỉ kiểm định một tên mới cho từng cặp. [P464ap](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P464ap/README.md) chia lại tổng xác suất giữa hai tên biết trước trên sketch. [P465](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P465/README.md) thêm xác suất vào tên thật của sketch. Ở đây miền kiểm tra phụ thuộc từng photo, cho phép chọn tên và cường độ riêng cho từng cặp. Không dùng nhãn để sinh đề xuất, chỉ để đo trần sau khi khóa mọi điểm và cận trên từng cặp.

## Điểm trong khoảng

Cho q là phân bố sketch, p của photo, s = q·p, A gồm 32 từ đầu theo p nằm ngoài 32 từ đầu q (lấy hiệu hai danh sách 32). Mỗi cặp được giữ s hoặc chỉ tăng một hạng tử q[w] p[w] với w thuộc A. Giữ các hạng tử khác, không chuẩn hóa lại, không thay thứ tự hay giá trị các từ đầu trong vector q gốc. Tính U = s + max_{w thuộc A} p[w](c−q[w]), max rỗng bằng 0. Khi c bằng q hạng 32, không tên yếu nào vượt tên mạnh. Khi c bằng q hạng 1 cho phép cạnh tranh với tên mạnh nhất. Đo thêm khi mọi từ A cùng được nâng tới q hạng 32, tức cộng các mức tối đa. Hệ số là mức thay thế, không phải lượng cộng thêm. Đây là họ hàm điểm, không yêu cầu q sau tăng vẫn có tổng 1. Chấm hàng U như một đối chứng không nhãn thiên về tăng mạnh, không chọn làm đề xuất sau khi xem kết quả.

Dùng cùng ba miền này với P376 gốc và trung bình hai bản P376. Cả hai lấy 32 vị trí theo q đang dùng, p không đổi. K là 32 cố định theo phân tích trước, không dò K. Phá hòa ổn định seed 42. Tính U trực tiếp bằng CUDA double, kiểm tra bằng liệt kê PyTorch. Giữ toàn bộ gallery, không tên lớp hay gallery khác trong bất kỳ cận điểm từng cặp nào.

## Cận AP và đối chứng hậu kiểm

Đặt mọi photo đúng ở U và sai ở s. Khi ép thứ tự phá hòa, số ảnh sai vượt ảnh đúng đứng thứ j theo điểm trong nhóm đúng không thể nhỏ hơn ở dãy lạc quan này. Bởi vậy hạng r_j ở dãy lạc quan là cận dưới, và AP@all đạt cận trên chính xác trong họ chọn độc lập có đáp án. Với mAP@200 của KD, mẫu số là số trúng h. Tính cận trên bằng max trung bình tiền tố j/r_j với h từ số trúng **bi quan** đến số trúng lạc quan. Dãy bi quan đặt ảnh đúng ở s, sai ở U. Nếu không trúng cho 0. Bỏ qua ràng buộc đồng thời khác của các tiền tố nên coi là cận trên. Báo cả điểm ở chính dãy lạc quan, vốn có thể không tối ưu. Xác minh cận bằng vét cạn trên ví dụ nhỏ, kiểm tất cả điểm gốc và hàng U. Kiểm chứng KD-SBIR, P@K, trắng, hạng đầu cho các hàng thực. Không gán chỉ số phụ cho cận lỏng.

Hiệu đính trước khi chạy. Bản 8095294d dùng h gốc ở đầu dưới. Khi cho phép tăng cả điểm ảnh sai thì h có thể thấp hơn h gốc. Lấy h bi quan để bao toàn bộ họ. Kiểm tra ví dụ nhỏ cả khi ảnh sai cũng được nâng và khi hòa điểm.

Đo thêm lựa chọn có nhãn hẹp hơn ở pha đánh giá. Chỉ tăng hạng tử tên đúng của sketch khi nó thuộc A theo cùng quy tắc cho cả ảnh đúng và sai. Thiếu ánh xạ thì giữ nguyên. Không chọn mức theo kết quả. So với trần, hàng tăng đồng loạt, mốc P376, mốc hai bản, chênh ghép lớp bootstrap 10.000 lượt seed 42. Thử tính lại các khoảng từ pixel khi đổi gallery và sketch cùng lô. Không chạy TU-Berlin.

Nếu cận lý tưởng giữ thứ tự của P376 gốc không thể vượt trung bình hai bản trên một split, loại cơ chế này làm hướng thay thế hai bản. Nếu đủ trần nhưng biết chính tên vẫn không thắng, đừng mặc định chọn đúng một tên phụ đã giải quyết được. Khi mở trần cần báo riêng chi phí mất bảo toàn. Các hàng có nhãn chỉ là chẩn đoán, không thể nhận kết quả.
