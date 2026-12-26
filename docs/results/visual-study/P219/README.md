# P219 · Đối chứng tích vô hướng trên cùng 14.179 sketch

Trên Sketchy Ext-1, cùng từ điển CLIP 32.875 token, cùng hai mẫu câu. Với x và y là hai phân bố xác suất token của sketch và photo, Dot dùng xᵀy và Unit dùng cosine của x, y. Với sketch cố định, chuẩn của x nhân mọi điểm bằng cùng một hằng số dương. Chỉ độ dài y có thể giải thích thay đổi thứ hạng trong số học chính xác nếu x và y giữ nguyên. Đây là đối chiếu với lần chạy cũ, không thêm hệ số mới vào thuật toán.

| Cách đọc ảnh | Dot mAP | Unit mAP | Chênh [CI95] | Số lớp dương | Chênh mAP@200 |
|---|---:|---:|---:|---:|---:|
| Route giữ CLS, bias và MLP |76,721|71,925|4,796 [2,935 đến 6,701]|21|5,409|
| FP trực tiếp |76,406|75,252|1,153 [0,757 đến 1,563]|23|1,401|
| Chênh hai hiệu ứng |||3,643 [2,057 đến 5,265]|19|4,008|

H1 trượt. Chỉ 14/25 lớp có chênh hai hiệu ứng vượt 2 điểm, yêu cầu 17. Lợi ích của chiều dài photo có dấu dương ở cả hai cách đọc, độ lớn khác nhau. Chưa phân lập đóng góp từng phía do đổi cả hai cách đọc cùng lúc. Kiểm tra trực tiếp trên cùng các logit cần thay riêng chuẩn ở photo, giữ cả hai hướng. Nếu đổi chuẩn sketch dương mà đổi hạng thì phải kiểm tra số học.

| So với Dot Route 76,721 | Δ mAP [CI95] | Lớp dương | Δ mAP@200 | Ảnh đúng ròng trong 200 |
|---|---:|---:|---:|---:|
|Best202|+0,042 [−2,230 đến 2,763]|12|−1,877|−41.921|
|ProfileP|+1,044 [−1,442 đến 3,803]|14|−1,038|−12.993|

H2 trượt. Chỉ 9 lớp vượt 2 điểm. ProfileP tốt hơn Dot 75,101 ở mAP trung bình 2,664 nhưng CI95 [−0,565 đến 6,095]. Giữ Dot Route làm đối chứng mạnh. Không dùng bảng này để nhận đóng góp mới hoặc suy ra tác dụng của chuẩn với ProfileP.

Bootstrap ghép lớp 10.000 lượt, seed 42. Biết trước mAP tổng. Kiểm tra ID, lớp, gallery, token, hai mẫu câu, SHA của archive và các chỉ số chung. Đường CLIP, Route, FP giữa hai lần chạy lệch tối đa 0,0051 điểm AP toàn bảng trên mỗi truy vấn. Mỗi hàng CLIP và FP lệch một lượt ảnh đúng ròng trong top 200. Không có vector logit gốc hay lịch sử đảo cặp của Dot. Không suy ra số cặp sửa hay hỏng hoặc số vào và ra riêng từ số ròng.

[Xem kế hoạch](plan.md), [số liệu](decision.json), [P201](../P201/README.md), [P208](../P208/README.md). Tái lập bằng `python .method-worktrees/visual-dot-reference/experiments/visual_dot_reference/check.py` từ thư mục dự án với archive side-fp49-b1-z và hai bộ đầu ra P201, P208.
