# Có nên phát triển tín hiệu FP thắng mọi patch?

## Tiêu chí trước khi chấm

Ở [lần trước](FP_CROSS_CHECK_RESULTS.md), trên 31,29% / 26,99% photo đúng, FP thắng cả 49 patch ở cả hai hướng. Với photo sai, tỷ lệ là 3,46% / 4,37%. Có thể FP vốn đã cho ảnh đúng điểm cao. Kiểm tra trong các cặp ảnh đúng và sai liền kề khi xếp theo chính điểm FP hai hướng, toàn danh sách và trong 200 hạng đầu. Cân đều chiều ảnh đúng đứng trước và sau. Nếu chỉ một ảnh có tín hiệu, tính tỷ lệ ảnh có tín hiệu là ảnh đúng. Báo thêm tỷ lệ mọi cặp khi chia đôi các ca không phân biệt được, số lượng cặp, khoảng cách cosine.

Không tạo thêm cách chấm ảnh. Đây là hậu kiểm có nhãn và kiểm toán dư địa cho một lớp phương pháp. Giữ FP gốc làm mốc tổng, FP hai hướng là mốc ngay trước khi thêm tín hiệu. Mỗi photo gắn một bit, bằng 1 khi FP thắng ở cả hai hướng so với toàn bộ 49 patch. Điểm gốc để sắp bên trong từng nhóm là trung bình hai cosine FP. Đóng băng điểm, bit, quy tắc phá hòa trước khi dùng nhãn. Giữ đủ ảnh, kể cả trùng.

## Câu hỏi có thể loại được cả lớp phương pháp

Cho phép evaluator biết mọi nhãn và chọn tùy ý cách xen kẽ hai danh sách cho từng sketch. Tuyệt đối không đổi thứ tự FP trong mỗi nhóm. Phạm vi này chứa mọi phép điều chỉnh điểm FP theo bit miễn giữ thứ tự trong nhóm và thứ tự phá hòa. Nó cũng chứa các cách không hợp lệ khi suy luận. Tính AP cao nhất chính xác. Chạy đối chứng thay bit thật bằng hoán vị bit trong mỗi sketch, seed 42, giữ nguyên kích thước hai nhóm để so phần tăng do riêng việc có quyền xen kẽ. Đối chứng này chỉ nằm trong evaluator.

Nếu ngay cả cận có nhãn thấp hơn FP gốc cộng 5 ở ít nhất một split thì dừng mọi cách chỉ sắp lại theo bit đã định. Nếu cận cao, chỉ cân nhắc tiếp khi bit thắng có ý nghĩa trong cặp liền hạng tại cả hai phép cắt và phần hơn hoán vị có CI 95% nằm trên 0 ở cả hai split. Không coi việc vượt kiểm tra là thành công của phương pháp. Không khái quát sang các phép chấm thay cả thứ tự bên trong.

## Lập trình động

Sau i ảnh đúng trong nhóm 0 và j ảnh đúng trong nhóm 1, hạng sớm nhất có thể là R = r₀(i)+r₁(j) với r là vị trí ảnh đúng trong nhóm, r(0)=0. Với thứ tự các ảnh đúng cho trước, trì hoãn ảnh sai trong mỗi nhóm đến ngay trước ảnh đúng buộc phải lấy nó. Mọi ảnh đúng khi đó đứng sớm nhất đồng thời. Tổng precision tốt nhất F(i,j) = max(F(i−1,j),F(i,j−1)) + (i+j)/R, chỉ xét trạng thái tồn tại, F(0,0)=0. Ext-1 lấy hết ảnh đúng chia cho tổng số đúng. Ext-2 lấy tối đa F(i,j)/(i+j) trên các trạng thái có R ≤ 200 và có đủ số ảnh sai nối tiếp để lấp đến 200 mà không gặp ảnh đúng kế. Giá trị bằng 0 khi không có ảnh đúng. Cách này giữ đúng mẫu số AP@200 của KD-SBIR. Kiểm chứng bằng liệt kê vét cạn trên chuỗi ngắn. Phục hồi đường đi đạt cực đại cho từng sketch rồi chấm lại qua KD-SBIR.

Chạy A100 qua training-free.ipynb, dùng đặc trưng và kiểm tra từ pixel của [hai hướng](FP_CROSS_CHECK_PROTOCOL.md), xác nhận lại điểm. Phần lập trình động dùng CPU song song. Báo cả P@100, P@200, truy vấn trắng top 200, hạng đầu của một đường đạt cận, các chỉ số phụ này không được tối ưu riêng. Xác nhận thứ tự trong hai nhóm. Ext-1 mAP@all và Ext-2 mAP@200. Hai split phát triển, bootstrap ghép lớp 10.000 lần seed 42, không dùng TU-Berlin.
