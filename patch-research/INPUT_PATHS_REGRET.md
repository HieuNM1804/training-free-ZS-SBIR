# Phân rã hậu kiểm sai số chọn vị trí

Ghi sau khi thấy bộ chọn ưu tiên ô trắng ở 10.980/14.179 sketch Ext-1, trước khi đọc điểm truy hồi của nó. Trên cùng split, [kết quả trước](INK_ORDER_RESULTS.md) ghi 1.345 lần ô trắng thắng nghiêm ngặt mọi ô có nét. Câu hỏi là sai lệch về nhóm ô giải thích được bao nhiêu trong khoảng cách đến trần AP. Không sửa bộ chọn đã khóa.

Mỗi sketch có AP cao nhất A trong 49 ô, vị trí đã chọn i có AP a, và trần G trong các ô cùng trạng thái trắng / có nét với i. Khi đó A − a = (A − G) + (G − a). Hai số hạng lần lượt cho biết tổn thất do chọn nhóm không chứa vị trí tốt nhất và phần do chọn một vị trí dưới trần trong chính nhóm đã chọn. Đây là một thứ tự phân rã mô tả, không coi là đóng góp nhân quả hoặc có thể thu hồi bằng một thuật toán.

Xét thêm các vị trí đứng đầu theo điểm đã lưu trong từng nhóm. Dùng nhãn hậu kiểm để cho phép chọn tốt hơn giữa hai vị trí đó. Khi không có ô trắng thì chỉ có một ứng viên. Nếu hai vị trí vẫn kém FP, chỉ quyết định lại trắng hay nét mà giữ nguyên thứ tự nội nhóm sẽ không đủ. Báo cho cùng bộ chọn, giao thô, ghép lệch và cosine với FP. Trong từng loại ô đủ hai vị trí, báo xác suất vị trí có điểm cao hơn đánh bại một ô chọn đều khác trong nhóm về AP, hòa AP tính nửa. Vị trí đứng đầu hòa điểm chọn chỉ số nhỏ nhất như cũ. Báo thêm khoảng ghép theo lớp của các hiệu chính, seed 42, 10.000 lần.

Dùng toàn gallery và nhóm trượt QG đã có. Mọi kết quả chỉ lấy từ các chỉ số, điểm và AP lưu sẵn. Không tạo hoặc thử quy tắc chọn mới. Không chọn ngưỡng, điều chỉnh K hoặc xem TU-Berlin.
