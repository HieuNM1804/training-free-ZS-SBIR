# Một thay đổi điểm chung có giải thích được các cặp đảo?

Đặt sau khi biết các năng lượng trên cặp sai–sai, trước khi đo đảo hạng đúng–sai. Chỉ phân tích sau chấm trên Ext‑1. Dùng lại bốn chuyển đổi, thứ tự đầu vào và các vector đóng băng của [phân tích dịch chuyển](gain-protocol.md). Mọi điểm và hạng lấy riêng cho từng ảnh, không tạo bộ truy hồi phụ và không chỉnh điểm.

## Cận từ hai chiều sửa lỗi

Với cùng hai hàng gallery i và j thuộc hai lớp khác nhau, nếu điểm thay đổi bằng cách cộng một số cố định cho mỗi photo thì dấu của thay đổi biên i trừ j không thể phụ thuộc vào truy vấn. Điều này bao gồm cộng một vector chung **sau khi** đã tạo đặc trưng truy vấn, rồi dùng tích vô hướng hoặc chuẩn hóa truy vấn bằng một hệ số dương. Nhận định chỉ áp dụng khi phía gallery giữ nguyên.

Xét các cặp đảo được sửa khi i đúng và j sai. Cộng chi phí cũ $1/(P r_i)$ theo mọi truy vấn của lớp i để được $C_{ij}$. Với chiều ngược lại tính $C_{ji}$. P là số ảnh đúng của từng truy vấn. Tương tự tính $N_{ij}$ cho cặp mới sai bằng chi phí **mới**. Các cận sau chỉ tính khi hai điểm phân biệt rõ ở cả hai lần chấm, theo đúng thang điểm của evaluator.

$$
L_c=\frac{\sum_{i<j}\min(C_{ij},C_{ji})}{\sum_{i\ne j} C_{ij}}\\
L_a=\frac{\sum_{i<j}\min(C_{ij}+N_{ji},C_{ji}+N_{ij})}{\sum_{i\ne j}(C_{ij}+N_{ij})}.
$$

$L_c$ là phần nhỏ nhất của khối lượng cặp sửa đúng mà một hướng duy nhất cho mỗi cặp không thể giải thích. $L_a$ đo tương tự cho mọi thay đổi đúng–sai. Cho phép tự chọn hướng cho từng cặp còn rộng hơn dùng một điểm cho mỗi photo. Đây là cận dưới. Cận nhỏ không chứng minh chỉ cần một offset chung. Cận không phải phần trăm thay đổi mAP ròng.

## Đối chiếu

- Dùng đủ dữ liệu, bao gồm mọi chỉ số trùng. Tách riêng cặp có hòa điểm ở ít nhất một lần chấm khi tính cận. Kiểm tra trên các truy vấn thật với một cách đếm trực tiếp độc lập.
- Kiểm kê cả những cặp hòa theo đúng cách sắp xếp của evaluator khi kiểm tra AP. Tổng chi phí cũ của cặp sửa đúng trừ chi phí mới của cặp mới sai cộng thay đổi chi phí của cặp luôn sai phải bằng chênh lệch AP. So mỗi truy vấn với bản ghi đã khóa. Kiểm tra lại ở từng lớp.
- Đo trên tập phát triển hữu hạn. Báo cận toàn tập và khoảng nhỏ nhất đến lớn nhất khi lần lượt bỏ khỏi phép tổng hợp các cặp liên quan đến từng lớp. Vẫn giữ thứ hạng và trọng số của gallery đầy đủ. Không diễn giải đây là khoảng tin cậy. Không chọn lại phương pháp hay dùng kết quả làm đầu vào của truy hồi.
