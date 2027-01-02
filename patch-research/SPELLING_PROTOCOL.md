# Cùng chữ nhưng khác cách tách token có thay đổi từ mà sketch cần?

## Chọn hướng

Dừng xóa nét vì [lợi thế so xoay](INK_GEOMETRY_RESULTS.md) chưa chuyển thành điểm cạnh tranh với [hai bản](SKETCH_CLOSURE_RESULTS.md). Dừng chọn một cặp từ vì [dư địa dưới 0,2 điểm](STROKE_WITNESS_RESULTS.md). [P1091](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1091/README.md) cho thấy photo đã mang thông tin mạnh ở tọa độ tên lớp mà sketch xếp thấp. [P505](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P505/README.md) cũng cho thấy có từ thay thế hữu ích. Các kết quả oracle dùng đáp án không cho biết CLIP có tự tìm đúng từ hay không. Lần này chuyển sang cách mã hóa nghĩa trên toàn bộ từ vựng, giữ ảnh cố định. Không thêm chuỗi như [thử nghiệm THINGS](VOCABULARY_CROSS_RESULTS.md).

## Giả thuyết được chốt trước khi chạy

Hình vẽ trừu tượng dễ cho nhiều cách gọi gần điểm. Nếu xác suất sai lớn do phụ thuộc cách biểu diễn một chữ, tên đúng có thể bền hơn khi thay cách ghép subword. Dùng 32.875 chuỗi và đúng câu của P376. Với mỗi token, hoàn tác đúng lần ghép BPE cuối dẫn tới token đó. Giữ nguyên 26 chữ cái đơn. Kiểm tra giải mã ra đúng byte và không thêm khoảng trắng. Trên sketch Q, gọi q và r là phân bố 90 qua bảng thường và bảng tách. Dùng nghiệm tối thiểu trung bình KL(x||q) và KL(x||r) trên simplex, tức x tỷ lệ căn bậc hai của qr. Đây cũng chính xác là softmax trung bình hai logit. Photo B và phân bố p gốc giữ nguyên. Chấm x·p. Không nhận trung bình logit là kỹ thuật mới.

## Đối chứng và dừng

- FP cosine, P376, hai bản gốc và tô. So với chỉ dùng r, trung bình số học q và r, đổi cách tách ở photo hoặc cả hai, hoán vị ID toàn bảng r, và tráo thành phần thứ hai của từ tách với seed 42. Dùng thêm chuẩn hóa vector chữ trung bình để kiểm tra tác động suy giảm chuẩn. Cận chọn q hoặc r theo AP thật từng sketch chỉ sau khi chấm.
- Theo dõi hạng tên chính xác nếu có một ID đơn sau chấm. Nhóm tên ngoài 32 xác định bằng q gốc. Báo số vào và rời, đóng góp vào chênh mAP toàn tập. Nhãn không chọn chuỗi, thứ tự hay tham số. Kiểm tra độc lập từ pixel khi bớt, thêm, nhân bản, đảo, chèn ứng viên mạnh, thay query khác với sai số dưới 0,0002.
- Chấm KD-SBIR, P@K, trắng và hạng đầu, giữ ảnh trùng, CI ghép lớp 10.000 lần seed 42. Không dùng TU-Berlin. Một lượt duy nhất. Dừng nếu không vượt P376 và hai bản, hoặc nếu không phân biệt được tác động của việc giữ chữ với đối chứng cùng độ dài. Không dò lại vị trí tách, độ sâu hay trọng số.
- [BPE-Dropout](https://aclanthology.org/2020.acl-main.170/) đã tạo các cách tách cùng chuỗi trong huấn luyện dịch máy. Dùng ở đây là phép kiểm tra độ nhạy trên CLIP đóng băng, chưa có bằng chứng về đóng góp riêng cho truy hồi.
