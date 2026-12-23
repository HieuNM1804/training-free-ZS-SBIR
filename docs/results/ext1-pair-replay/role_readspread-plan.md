# Độ phân tán ở các patch có thực sự làm sai cách chọn vị trí?

19/12/2026 · Nền `4922e206` · nhánh `research/spatial-write-coupling` · Kaggle T4 · chỉ Ext‑1 phát triển. [Đo đủ 12 block](role_bindingdepth.txt) cho thấy độ phân tán token giải thích phần dương 0,913 trên chênh 1,253 ở log năng lượng tương tác tại block 11. Nhưng query để đọc R là CLS cố định ở block 12. Độ phân tán của thông tin qua một hướng đọc có thể khác hẳn trung bình qua mọi cặp patch.

Dùng X gồm 49 token sau ln₁ của block cuối, H trừ trung bình theo vị trí, l là logit của fixed-prefix qua từng head. Đo

$$v = \|HX\|^2_F/49,\qquad s_h^2=\|Hl_h\|^2/49,\qquad \log s_h^2=\log v+\log(s_h^2/v).$$

Trên cùng mỗi ảnh, tính trung bình log theo 12 head. Đo thêm độ phủ hiệu dụng bằng 1/Σᵢaᵢ² của từng head và của attention trung bình, và KL so với đều. Phân biệt nồng độ bằng năng lượng logit, nồng độ sau softmax và mức đồng thuận giữa các head. So với độ phân tán sau chuẩn hóa token chưa nhân gain và chưa cộng bias, tỷ lệ phương sai vị trí của V, độ lệch tương đối của giá trị quanh trung bình. Không chấm lại thứ hạng. Mọi thống kê có liên quan AP dùng R đã lưu. Kiểm tra lại V, a và độ phân tán từ lần trước.

Phép thử chính xem tín hiệu thay đổi theo miền có xuất hiện trên **cùng ảnh nguồn** hay không. Cân nguồn trước khi cân lớp. Đo Δlog s² giữa photo và sketch, Δlog v và Δ phần dư hướng. Kiểm tra đường truyền của chênh lệch bằng cách đặt tổng 12 log s² bằng tổng của photo nguồn nhưng giữ tỷ lệ độ lệch chuẩn giữa head và mọi hướng logit gốc của sketch. Đây là phép biến đổi số đo giải tích dùng nhãn chỉ để kiểm tra độ phủ, tuyệt đối không dùng photo hay điểm này để truy hồi. Đo riêng khi thay v duy nhất. Dự báo trước là Δ log s² dương và Δ log v chiếm hơn nửa. Nếu hiệu logit ngược dấu, phép quy lỗi cho suy yếu do co hẹp phân tán bị bác bỏ.

Đo dư địa thực tế trên mọi cặp bản vẽ tự nhiên cùng nguồn, cân đều nguồn rồi lớp. Với đặc trưng t, lấy AP của bản có t lớn trừ bản có t nhỏ, hòa cho 0. Dùng hiệu này cho v, s², phần hướng, đồng thuận và độ phủ. Đối chứng ghép cùng nguồn cho cùng tổng số vị trí lặp hệt ở đầu vào, dùng số lượng đã đo sau mã hóa. Không coi liên hệ với AP là nhân quả. Chỉ cân nhắc MVP sửa co hẹp khi điều kiện logit trên đạt và AP trên cặp v lớn hơn tăng qua CI95. Giữ bootstrap ghép 25 lớp, 5.000 lần seed 42. Không chọn head theo số liệu.
