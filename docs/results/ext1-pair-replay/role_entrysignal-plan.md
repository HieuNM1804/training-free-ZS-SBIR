# Tách biến thiên đầu vào theo hướng và độ dài bằng các bản vẽ tự nhiên

19/12/2026 · `research/spatial-write-coupling` tại `4922e206` · T4 · Ext‑1. [Tỷ phần năng lượng ở value](role_energyclamp.txt) dự báo AP nhưng khi cố định tỷ phần thì chênh vẫn còn. [Độ dài trước ln_pre](role_inputradius.txt) cho chênh log phân tán đảo dấu ở bước đầu. Cần kiểm tra bản vẽ có nhiều tín hiệu độ dài có bị mất thông tin về lớp sau chuẩn hóa hay không. Không chọn layer, seed hay hệ số.

Đo lại decomp theo từng sketch trước ln_pre và trích duy nhất các đại lượng có sẵn trong phép phân rã. Xét AP của R và của z đã chấm riêng. So sánh các cặp cùng nguồn, đặc biệt cùng số patch lặp, với cùng quy tắc [đã dùng](role_readspread-plan.md). So sánh cặp bất đồng giữa v(x) sau trừ trung bình kênh và v(u) sau khi chuẩn hóa từng patch, lấy AP phía v(x) lớn trừ phía kia. Phân tích tương tự với biến thiên bán kính và góc. Tách cặp có cùng số ô lặp. Bootstrap ghép 25 lớp, 5.000 lần seed 42.

Để biện minh cho khôi phục trực tiếp độ dài tương đối vào residual của ViT cần liên hệ dương với AP qua CI95 ở các cặp bất đồng, có cùng số ô lặp, và cùng dấu ở R, z. Nếu hướng góc tốt hơn ở các cặp đó, không khôi phục chỉ dựa trên việc có chênh lệch miền. Quan sát hậu nghiệm, không xem kết quả này như điểm của một thuật toán.
