# P257 · Bằng chứng chỉ thuộc về một từ

Ghi trước 04h37 ngày 27/12/2026. P254 Ext-2 mất 17,45 điểm trung bình ở 7 lớp thiếu tên nguyên văn khi cắt từ, trong khi 14 lớp kia tăng 5,52 điểm. P255 không phân biệt được hai nhóm bằng khối lượng xác suất toàn sketch. Cạnh tranh giữa từ gần nghĩa có thể đã che phần bằng chứng dành riêng cho chi tiết hình ảnh. Đối thuyết là chỉ cần bớt số từ có quyền bỏ phiếu.

Chỉ dùng 20.931 tên của Open Images và thuộc tính boxable gốc. Với mỗi tên không boxable u, lấy b có văn bản gần nhất trong tập boxable sau trừ tâm và chuẩn hóa. Tên gần không mặc nhiên là cấp cha. Trên sketch thay q_u bằng max(q_u−q_b,0), giữ các q_b. Đây là độ dài khoảng ngưỡng t sao cho q_b < t ≤ q_u. Photo giữ nguyên phân phối trên tất cả từ. Tích vô hướng gốc, một lượt RGB, beta cũ 90, không tham số mới. Bộ chấm chẩn đoán riêng mới dùng nhãn để phân nhóm.

Pilot seed 42, 40 sketch/lớp, toàn gallery trên từng split. Dự đoán sửa nhiều cặp hơn phá ở hợp top 200, tăng AP nhóm có tên và tránh mất AP ở nhóm thiếu tên so với cắt cứng. Bác bỏ nếu tăng dưới 1,5 điểm, cận dưới CI ghép theo lớp không dương, không hơn tráo liên kết giữ histogram hoặc không hơn chỉ giữ q_u khi q_u > q_b. So với P254, P255 và Route trên cùng tập. Bản chất gần triệt cạnh tranh bên, chưa xác lập novelty. Không dùng để thay điều kiện trên 80 cho cả hai bộ.
