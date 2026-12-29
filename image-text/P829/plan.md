# P829 · Chỉ đưa tên lại gần có đủ?

Phân tích hậu kiểm theo cặp trên toàn P376. P406 và P828 đã có trần, P415–418 đã có dư địa khi chọn từ bằng nhãn. Giữ toàn bộ ca có tên nhưng cả bốn cách đọc trượt top 32. Cùng một sketch, đổi DD sang natural49. Trên những ca AP và hạng tên đều thay đổi, đo tỷ lệ thay đổi cùng chiều. Đối chiếu thêm biến thiên AP trung bình nếu luôn chọn hạng tên tốt hơn so với chọn đều giữa hai cách, và so với luôn dùng P376. Gặp hòa hạng tên thì lấy kỳ vọng chọn đều. Báo phần lợi ích so với trần theo AP, tỷ trọng đóng góp toàn tập và chi phí chọn sai. Kiểm tra sáu cặp. Giả thuyết nếu sửa hạng tên thực sự là mục tiêu thay thế mạnh, chọn bằng hạng sẽ lấy lại ít nhất 50% dư địa trên chọn đều, cận dưới CI 95% vượt 50% cả hai split. Bootstrap 10.000 lượt ghép cụm lớp seed 42. Báo thêm @200 trên Ext‑1, @all trên Ext‑2. Không chọn mẫu theo AP, không suy luận bằng nhãn.
2026-12-29T07:18:34.0166608+07:00
## P830 · Cùng truy vấn, thay độ sâu chấm
Trên nhóm P829 trượt tên ở cả bốn đầu, giữ nguyên hai cách đọc DD và natural49. So tỷ lệ dư địa mà chọn theo hạng tên thu được khi thay @all bằng @200. Dùng trọng số là độ lớn đổi AP của từng cách chấm và dấu là hướng đồng thuận AP với hạng tên, hòa ghi 0. Phân rã Shapley hai yếu tố, tách riêng trường hợp về hòa ở một độ sâu. Dự đoán tỷ lệ giảm khi đổi từ @all sang @200 ở cả hai split, CI lớp ghép cặp 10000 seed 42. Không quy nguyên nhân cho split khi chưa so cùng độ sâu.
2026-12-29T07:19:37.4003853+07:00
## P831 · Độ sâu và chia cho số trúng
Từ P376 tính B = AP@200 nhân P@200, tức tổng precision tại vị trí đúng trong 200 chia cho 200. Hướng đổi B trùng hướng đổi khi mẫu số là tổng số positive cố định mỗi truy vấn. Giữ khối lượng tuyệt đối của AP@all và AP@200 ở hai đường đo P830, lấy trung bình. Phân rã thành phần hướng thành @all tới B và B tới @200. Dự đoán phần giảm lớn hơn ở bước cắt + thứ tự đồng điểm. Đây là phân rã theo đường cố định. Kiểm tra mức ảnh hưởng làm tròn với ngưỡng 2e−6. CI ghép cụm lớp 10.000 seed 42.
2026-12-29T07:20:53.4319637+07:00
## P832 · Từ đi kèm có dự báo phần thiếu?
D sử dụng thống kê đóng của 83 lớp tham chiếu. P823 đã khớp tần suất trở lại trung bình theo nhóm khoảng cách nhưng không trả lời từ nào. P824–826 cho thấy giá trị từ đi kèm. P520 trừ tín hiệu từ đầu. Ở đây xác định ngữ cảnh từng từ từ toàn bộ tọa độ khác và kiểm tra điều kiện hóa thay vì loại tín hiệu. Đặt C_j bằng tích vector text trừ tâm với kỳ vọng vector text của sketch sau khi loại chính j và chuẩn hóa lại. Với u log xác suất, m biên so với hạng 32, tính các moment Gaussian của (m,C,m′,u′−u) trên cặp tham chiếu đối xứng. Dự báo E[(u′−u) 1{m′≥0} | m,C] cho m<0. Chuẩn hóa đúng một lần và giữ photo DD. So với P823 (bỏ C), hoán vị từ khi tính C, ghép khác nguồn trong lớp và kiểm tra trực tiếp retrieval so DD/P376. Chỉ giữ nếu Δ mAP >1,5 điểm so cả hai và hơn đối chứng với CI95 dương ở cả hai split. P833 kiểm tra xác nhận top 32 trên lớp tham chiếu tách rời. Không dùng kết quả thật khi suy luận, không chỉnh hệ số. Mỗi split giữ nguyên 1000/840 sketch P630, 17100/12552 photo. Bootstrap ghép cụm lớp 10000 seed 42.
2026-12-29T07:22:40.3184668+07:00
## P834 · Giá trị truy hồi của những từ được dự báo đúng
P832 bị loại. Để phân biệt lỗi dự báo với lỗi gán trọng số, kiểm tra P825 trên cùng mẫu P767. Với 32 ứng viên P832 dự đoán ngoài top 32, chỉ cho phép lấy trọng số của bản còn lại tại giao giữa ứng viên và các từ đầu của bản kia. Đo riêng phần còn lại và đủ hai phần. So với bỏ ngữ cảnh, hạng 33–64 và oracle chuyển toàn bộ. Lấy cả hai chiều. CI95 theo lớp 10.000 seed 42. Nếu với trọng số của bản kia, cận dưới mức tăng vẫn dưới 1,5 ở một split hoặc không hơn bỏ ngữ cảnh thì bỏ hướng này. Chỉ evaluator có cặp. Cấm công nhận là kết quả phương pháp.
2026-12-29T07:25:59.2262872+07:00
## P835–836 · Khớp số từ và khối lượng
P835 chia theo số từ được bản kia xác nhận, đã thấy trung bình thô, chỉ hậu kiểm. P836 trong cùng sketch, giữ số từ đúng tối thiểu giữa bộ dự báo C và hạng 33–64, ưu tiên từ dự báo cao hơn trong từng bộ. Hai phép đo là sao chép xác suất của bản cho và đặt cùng dãy trọng số lên từ của hai bộ. Can thiệp thứ hai lấy hiệu xác suất dương đã sắp giảm của từng bộ, lấy trung bình hai dãy và cộng cùng lượng này theo thứ tự xác suất bản cho. Giữ truy vấn không giao ở mức 0. Dự đoán độ lệch C trừ hạng âm ngay cả sau hai bước, CI95 cụm lớp 10000 seed 42. Giữ cả hai chiều và kiểm tra full AP P834. Đây là chẩn đoán dùng cặp, cấm suy luận. Chỉ xác nhận lệch nếu cả hai CI âm.
2026-12-29T07:30:01.6724413+07:00

## P836b · Sửa kiểm tra khối lượng
Bản P836 có chênh lệch âm khi thứ hạng tăng nhưng xác suất giảm. Bỏ hai cột cuối can thiệp của P836. Giữ nguyên chọn từ, xếp theo xác suất bản cho, lấy trung bình hai phần dương max(r−q,0) tại mỗi vị trí. Giữ toàn bộ mẫu, kể cả khi mức tăng bằng 0. Kiểm tra không âm và tổng khối lượng. Dùng cùng số từ được chọn, không nhất thiết cùng số từ thay đổi. Đây là đối chứng điều chỉnh sau khi phát hiện lỗi.
## P837 · Lợi ích nằm ở nhóm nào?
Phân hoạch P826, đối chiếu P834 với phần bổ sung đầy đủ. Xét nhóm tên chỉ có ở top 32 của bản cho, phân nhóm theo tên, không chọn AP. Giữ mẫu số toàn tập. Đo phần mAP bị lỡ và thay đổi số từ xác nhận so với bỏ ngữ cảnh. Bootstrap 10000 theo lớp seed 42. Chỉ hậu kiểm.
2026-12-29T07:45:58.9957508+07:00

## P838 · So sánh trực tiếp hai nhóm sau P837
Hậu kiểm. Chênh lệch có điều kiện nhóm tên chỉ ở bản cho trừ phần còn lại. Bootstrap lớp ghép 10000 seed 42, không chọn ngưỡng hay phương pháp. Đo lợi ích bị lỡ và thay đổi số từ trúng.
