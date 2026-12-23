# Phần ưu tiên của mô hình khi chưa có thông tin hình ảnh

[Phép kiểm tra độ khuếch đại](response-protocol.md) dùng một mô hình có tâm bằng 0, đo phương sai và không đạt điều kiện theo đuổi. Một khả năng khác là sai lệch có hướng, đã xuất hiện từ những thành phần cố định của CLIP. Khóa một giả thuyết về trung bình trước khi tính. Đây là phân tích lỗi riêng. Không sửa điểm, không xếp hạng lại và không mở thêm tập dữ liệu.

[Calibrate Before Use](https://arxiv.org/abs/2102.09690) đo thiên lệch mô hình với một đầu vào không có nội dung. Chuyển câu hỏi này sang đầu đọc thị giác. Không học bộ hiệu chỉnh, không dùng text, không cấp pixel trắng, ảnh tổng hợp, ảnh biến đổi hoặc dữ liệu đầu vào. Thay vì cung cấp bảng nội dung từ conv1, khởi tạo trực tiếp từ tham số của CLIP

$$
T_0=\mathrm{LN}_{pre}\big([c,0,\ldots,0]+P\big),\quad
b=F_{\rm fixed}\big(B_{11}\circ\cdots\circ B_1(T_0)\big),\quad
h(g)=g^\top b.
$$

c là class embedding học sẵn, P là positional embedding, $B_\ell$ là từng residual block và $F_{\rm fixed}$ là đầu đọc 49 patch đã chuẩn hóa. Vector b chỉ tính một lần từ checkpoint, không tùy miền, không phụ thuộc thứ tự hoặc số ảnh. Giả thuyết này chỉ xét một cấu hình có vị trí đầy đủ. Không dò tầng. Ghi riêng b để kiểm tra khả năng tái tạo. Cả hai GPU tính cùng b độc lập từ trọng số. Mỗi GPU gắn b với một miền đã mã hóa, không dùng đối tác khi tính h.

## Kiểm tra chính trên photo

Dùng nguyên cách phân tích cùng lớp và ghép theo độ dài, lượng cạnh của [thí nghiệm trước](response-protocol.md). Giữ mọi điều kiện về độ lớn và chiều, gồm ngưỡng $T_N\ge0,10$, cận dưới dương của $T_N$ và $T_N+T_P$ và cùng dấu ở hai nửa lớp truy vấn khác nhau. Kiểm tra thêm $T_N$ trong các nhóm photo phân theo **cả độ dài, lượng cạnh và đáp ứng phương sai R**. Mỗi đặc trưng năm nhóm theo hạng trong lớp. Không tiếp tục nếu cận dưới đã hiệu chỉnh của T sau khi kiểm soát thêm R không dương. Báo kết quả về P dù không có ý nghĩa.

## Kiểm tra hướng bằng các hình vẽ

Ở bước chẩn đoán sau khi chấm, lấy trung bình đơn vị u theo mọi lớp sketch trừ lớp photo đang xét. Mỗi nguồn một trọng số, mỗi lớp một trọng số. Dùng hai nửa nguồn đã khóa riêng rẽ. So cos giữa b và u với 0, đồng thời kiểm tra dấu theo từng nửa. Kiểm tra tỷ lệ tổng chênh lệch điểm nghiêng về photo sai có trọng số AP của từng lớp có thể gán cho thành phần dọc trục b. Với mỗi cặp đảo, phần đóng góp là $h(q)[h(g_-)-h(g_+)]$. Tính chênh lệch giữa tỷ phần này và tỷ phần của b trong biên đúng trừ sai để biết thành phần theo trục này có gắn nhiều với lỗi hơn với phân biệt lớp hay không. Dùng tổng điểm gốc chưa biến đổi ở mẫu số, cùng quy trình với [phân tích trục](axis-protocol.md).

Cả sáu kiểm tra gồm $T_N,T_P,T_N+T_P$, $T_N$ đã ghép bổ sung, cos b với các trung bình nửa nguồn và chênh lệch tỷ phần, dùng Bonferroni 95% trên 50.000 lần lấy mẫu lại 25 lớp, seed 42. Với cos, mỗi lớp bị bỏ ra cho một giá trị trung bình hai nửa, không coi 25 phép bỏ một lớp là 25 quan sát độc lập. Để ước lượng khoảng cho cos, lấy mẫu lại các lớp ban đầu, tính lại trung bình hai miền nguồn theo số lần xuất hiện rồi bỏ lần lượt từng lớp khác nhau đang xuất hiện, lấy trung bình có trọng số. Các nhóm so sánh photo lấy mẫu theo lớp photo. Tỷ phần điểm theo lớp truy vấn. Cần cả hai cận dưới của bước kiểm tra hướng dương trước khi xem xét ứng viên. Không dùng h(q), trung bình lớp, hay kết quả có nhãn để hiệu chỉnh điểm.
