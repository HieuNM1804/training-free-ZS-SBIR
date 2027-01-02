# Đến ảnh đúng sớm hơn nhờ nhận ra lớp hay nhờ gặp nhiều lớp?

[Phần dư của hai lần phá pha](COHERENT_SHIFT_RESULTS.md) làm hạng ảnh đúng đầu trung bình tốt hơn nhiều trong khi mAP giảm. [Ẩn vị trí](LAYOUT_RECOVERY_RESULTS.md) và [FP](DIRECT_GAP_RESULTS.md) cũng giảm trắng nhưng có thay đổi số lớp xuất hiện. Không phát triển phép phá pha. Dùng trường hợp này để xác định giá trị của tiêu chí hạng đầu và trắng cho quyết định nghiên cứu.

## Phân rã theo thứ tự xuất hiện

Cho thứ hạng đã cố định, đánh số các lớp theo lần xuất hiện đầu. v(k) là vị trí lần đầu gặp lớp thứ k, J là số thứ tự của lớp đúng. Hạng đầu bằng v(J). Giữ J mà đổi v đo tác động của độ dày các lần gặp lớp mới. Giữ v mà đổi J đo vị trí lớp đích giữa các lớp đã gặp. So hai cách chấm, tính trung bình đóng góp biên theo cả hai thứ tự thay. Áp dụng cho cả v(J) và chỉ báo v(J)>200. Giao chéo là phân rã đại số sau đánh giá, không phải khả năng tạo danh sách lai thực. J=1 đồng nghĩa top 1 đúng. Nếu thay đổi chính do v, cần tránh kết luận cải thiện nhận dạng chỉ từ hạng đầu.

Dùng P376 làm mốc, đối chiếu FP, P376 trên hai bản, bản dịch, bản D và phần dư D so D′. Hậu kiểm thêm số lớp trong 200 ảnh, R@1, R@10 (có ít nhất một ảnh đúng), tỷ lệ vượt mốc số kết quả đúng ở phân vị 95% siêu bội, số mới đạt và mất trong nhóm P376 trượt và nhóm mạnh, trần nếu biết AP để chọn một trong hai thứ hạng theo sketch. Nếu trần thấp hoặc phần cải thiện do v đi kèm J xấu đi trên cả hai split, không theo đuổi nhánh cứu ảnh đầu bằng cách làm nhiễu photo.

Chấm điểm độc lập như các nhánh trước rồi mới dùng nhãn. Kiểm tra khớp với kết quả KD-SBIR đầy đủ của lần chấm [trước](COHERENT_SHIFT_RESULTS.md) trên cả hai split. Giữ tất cả ảnh, kể cả bản trùng. Bootstrap ghép 10.000 lượt theo lớp seed 42, cùng hoán vị 42. Trên A100 qua training-free.ipynb. Không mở TU-Berlin. Không thay đổi điểm hay tạo phương pháp mới.
