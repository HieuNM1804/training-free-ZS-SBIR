# Cùng màu và vị trí ở đầu vào, ô phẳng có cho biết thông tin lớp không?

**Có, nhưng chưa đủ để đọc riêng các ô đó.** Sau khi giữ cố định vị trí và màu, hệ số đồng thuận của các ô phẳng lặp màu với photo cùng lớp từ nửa nguồn khác đạt 0,1083 [0,0796, 0,1345]. Khi cân bằng số ô, hệ số của nhóm phẳng thấp hơn phần còn lại 0,3099 [0,2541, 0,3554]. Theo [tiêu chí đã chốt](canvas-protocol.md), dừng hướng dùng riêng các ô phẳng trước khi thử phương pháp truy hồi.

## Đối chiếu trong cùng sketch

Trên 14.179 sketch, trung vị là 33 ô phẳng lặp màu trên 49 ô. Ít nhất hai và nhiều nhất 48 ô, nên cả hai nhóm đều có dữ liệu ở mọi ảnh. N là các ô còn lại, có thể bao gồm cả nền. Đặc trưng được đo là value đã chiếu qua ma trận đầu ra của attention 11, trước khi tính tổng theo attention. Về phía đối tác, dùng trung bình 50 token của 50 nguồn khác trong cùng lớp ở nửa còn lại. Các phép lấy trung bình theo nguồn và lớp chỉ phục vụ phân tích sau mã hóa.

| Nhóm đầu vào phía sketch | r với sketch khác nguồn | r với photo khác nguồn |
|---|---:|---:|
| R, ô phẳng lặp màu | 0,2790 | 0,1080 |
| R sau khi trừ mức chung theo vị trí và màu | 0,2794 | 0,1083 |
| N, các ô còn lại | 0,6098 | 0,4041 |
| R cân bằng số ô | 0,2413 | 0,0934 |
| N cân bằng số ô | 0,6086 | 0,4033 |
| Cả 49 patch | 0,6016 | 0,3669 |
| Cả 50 token gồm CLS | 0,6013 | 0,3668 |
| CLS riêng | −0,1473 | −0,0852 |

[Đầy đủ từng chiều tách nguồn](canvas.csv) · [Sáu khoảng đồng thời](canvas-tests.csv). Mỗi chiều đo r bằng tích vô hướng sau khi trừ trung bình, chuẩn hóa theo năng lượng hai phía. r dùng trung bình theo nguồn, không phải phần trăm ảnh được truy hồi đúng. Cân bằng số ô bằng kỳ vọng giải tích của moment bậc hai, không lấy mẫu thêm khi chạy mô hình. Các khoảng 95% hiệu chỉnh Bonferroni với 50.000 lần bootstrap theo lớp, seed 42.

## Thông tin nào được truyền?

Trong mỗi nửa nguồn, gom các quan sát có cùng vị trí trong lưới và cùng màu. Có 98 nhóm tính trên hai nửa. Mỗi nhóm chứa từ 757 đến 6.943 quan sát. Sau ln_pre trước attention, sai lệch lớn nhất trong nhóm bằng 0. Sau mười block, vẫn thấy tín hiệu cùng lớp với sketch ở nguồn khác, r = 0,2794 [0,2371, 0,3144], và với photo như trên. Do các vị trí khởi đầu giống hệt, sự phân biệt phải đi qua phần tương tác với ngữ cảnh. Không thể suy từ đó các ô này mã hóa đúng hình dạng hay từ khóa lớp.

[Darcet và cộng sự](https://arxiv.org/abs/2309.16588) kiểm tra thông tin toàn ảnh ở token có chuẩn lớn bằng bộ phân loại học trên đặc trưng. Ở đây nhóm ô được định nghĩa bằng dữ liệu RGB đầu vào và đánh giá qua nguồn khác, giữ nguyên CLIP. Không tuyên bố phát hiện register mới, cũng không coi chuẩn lớn là đồng nghĩa với ô phẳng. Việc đọc từ những ô phẳng lặp màu có r thấp hơn cả 49 ô phía photo 0,2589 [0,2087, 0,2994].

Một quan sát ngoài giả thuyết chính là r âm của CLS riêng ở cả hai cột. [Marouani và cộng sự, ICLR 2026](https://arxiv.org/abs/2602.08626) đã quan sát sự tách biệt giữa CLS và patch qua LayerNorm trong ViT. Bảng này đo sau khi trừ trung bình và đối chiếu qua nguồn, nên cần tách các phép biến đổi để biết nơi xuất hiện dấu âm. Chưa có căn cứ đảo dấu CLS, xóa CLS hay chọn N chỉ từ bảng trên.

[Kiểm tra và tái lập](reproduce-canvas.md) · [Bản kê](canvas-sha256.txt)
