# Từ nào thực sự làm ảnh đúng tăng hạng?

Phép thử trước thay sáu tương phản của bảy danh từ đứng sau từ đầu rồi tái dựng vector CLIP. Bước tái dựng có thể thay đổi toàn bộ 601 xác suất. Mức tăng khi thay sáu tương phản chưa đủ để kết luận nguyên nhân là điểm truy hồi của chính bảy danh từ đó. Kiểm tra giả thuyết trên đủ hai split Sketchy với seed 42, từng sketch độc lập, gallery và evaluator KD-SBIR như cũ.

Với mỗi sketch, giữ nguyên từ đầu $h$, tập bảy đối thủ $R$ và 593 từ còn lại $O$. Sau khi gộp hai lượt nhìn như baseline, một phân bố được xác định duy nhất bởi ba phần. Phần thứ nhất là ba khối lượng $G=(q_h,q(R),q(O))$. Phần thứ hai là tỷ lệ tương đối $U=q(\cdot\mid R)$ trong bảy từ. Phần cuối là tỷ lệ $V=q(\cdot\mid O)$ trong phần từ điển còn lại. Lấy độc lập từng phần từ baseline hoặc kết quả của bộ giải mã. Chấm đủ tám góc, so từng metric theo sketch. Tính đóng góp của mỗi phần bằng trung bình chênh điểm khi thay nó trong sáu thứ tự thay thế. Tổng ba phần phải đúng bằng mức tăng đã lưu. Phân rã này áp dụng cho các can thiệp đã định nghĩa.

Tách tiếp $U$ thành thứ tự bảy danh từ và bảy giá trị xác suất sắp giảm. Có thể lấy thứ tự từ một nguồn và dãy giá trị từ nguồn khác. So cả bốn trường hợp khi giữ $G,V$ của baseline, rồi lặp lại khi giữ $G,V$ từ kết quả đã sửa. Nếu việc đổi thứ tự tên theo ảnh đúng lớp vẫn có ích khi giữ nguyên bảy giá trị cùng entropy, điều đó cho thấy danh tính từ được cấp thêm xác suất thực sự quan trọng. Nếu phần tăng chủ yếu nằm ở $G$ hoặc $V$, phải xem lại lý do chọn bảy từ làm mục tiêu đo.

Có một đối chứng bỏ bước tái dựng vector ảnh. Trên từng lượt nhìn, lấy phân bố của bảy từ từ logit photo rồi dùng nó làm xác suất có điều kiện mới trong $R$, giữ nguyên tổng xác suất $q(R)$ và giữ đúng các tọa độ ngoài $R$. Theo quy tắc chuỗi của KL, đây là nghiệm của $\min_p D_{\rm KL}(q\Vert p)$ khi đã ấn định $p(\cdot\mid R)$. Gộp hai lượt sau bước cập nhật. Chấm ba nguồn như nhau gồm chính sketch dưới template photo, nhóm ảnh không nhãn do tên đầu đề cử, và trung bình các ảnh vật thể khác cùng lớp. Chỉ nguồn cuối có nhãn. Không dùng trộn pixel.

## Kết quả trên toàn bộ sketch unseen

| Nguồn cho bảy từ | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75,34 / 77,10 | 72,67 / 71,10 |
| Chỉ thay bảy tỷ lệ, đọc template photo trên chính sketch | 74,82 / 76,41 | 71,84 / 70,46 |
| Chỉ thay bảy tỷ lệ, ảnh được chọn theo tên công khai đầu tiên | 73,32 / 74,89 | 68,91 / 67,83 |
| Chỉ thay bảy tỷ lệ, biết nhóm ảnh khác vật thể cùng lớp | 79,60 / 83,21 | 78,77 / 76,66 |
| Bộ giải mã đủ ba phần, biết nhóm ảnh khác vật thể cùng lớp | 80,68 / 83,94 | 78,42 / 77,04 |

Trong phép thay đủ ba phần bằng nguồn biết lớp, tổng mức tăng mAP là +5,34 và +5,74. Đóng góp trung bình qua sáu thứ tự thay thế của tỷ lệ **bên trong bảy từ** là +4,20 và +5,71 điểm. Đóng góp của ba khối lượng là −0,28 và −0,97. Các từ còn lại đóng góp +1,42 và +1,01. Đây là phân bổ mức thay đổi của can thiệp có nhãn đã định nghĩa. Khi giữ nguyên các xác suất ngoài nhóm và hoán đổi riêng thứ tự tên hoặc riêng dãy xác suất trong nhóm, đóng góp trung bình của thành phần thứ tự đạt +5,69 và +7,08 mAP. Thành phần dãy giá trị đạt −1,43 và −0,98. Hai con số sau là phân rã qua hai thứ tự thay của thí nghiệm bên trong nhóm. Hai split có lớp và sketch trùng nhau.

[Từng cấu hình và khoảng bootstrap Ext-1](rival-attribution-sketchy_1.json) · [Ext-2](rival-attribution-sketchy_2.json) · [Kết quả từng sketch và checksum](rival-attribution-full-kd.zip)
