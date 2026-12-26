# P218 · Những lần đổi hạng riêng của ProfileP và chi phí của chúng

Giả thuyết là đổi độ lớn theo hạng token ở photo sửa được nhiều lỗi ngoài tầm của phép trừ trung bình ở sketch. So với cùng mốc Best202 trên Ext-1, ProfileP đưa nhiều ảnh đúng mới vào top 200. Số ảnh đúng bị đẩy ra cũng lớn. [Kế hoạch](plan.md) và [số liệu](decision.json) chỉ so hai can thiệp cụ thể. P217 sẽ kiểm tra có cần lần đọc đặc trưng thứ hai ở photo hay không.

Mỗi ô ghép theo sketch và khoảng hạng của ảnh đúng trong Best202. Nếu A sửa a cặp và C sửa c cặp, có ít nhất max(a−c,0) cặp được A sửa mà C không sửa. Cộng sau khi lấy phần dương. Chỉ cần các tổng theo ô, không giả định hai tập độc lập. Cách đếm tương tự cho lỗi mới và ảnh vào top 200. Các khoảng 95% là của cận từ bootstrap ghép 25 lớp, 10.000 lượt seed 42. Phân tích hồi cứu trên tập phát triển.

| Phép kiểm | Cận hoặc hiệu cận [CI95] | Lớp vượt ngưỡng | Quyết định |
|---|---:|---:|---|
| H1. Cận tỷ lệ sửa riêng vượt 1/3 | 26,46% [21,57 đến 32,92] | 11 | Trượt |
| H2. Cận sau hạng 1000 cao hơn 1000 hạng đầu | −38,98 điểm % [−42,79 đến −34,00] | 0 | Trượt |
| H3. Cận tỷ lệ vào top 200 riêng vượt 1/2 | 93,62% [92,23 đến 94,85] | 25 | Đạt |

Có ít nhất 944.834.354 trong 3.570.808.144 cặp sửa riêng và ít nhất 485.561.731 trong 2.143.386.280 cặp hỏng riêng. Cận sau hạng 1000 là 25,12%, trước đó là 64,10%. Thứ tự hai cận không xác định thứ tự hai tỷ lệ thật. Không quy số cặp thành mức tăng mAP.

Ít nhất 738.001 trong 788.276 lượt vào top 200 ở ProfileP không vào ở Center. Chỉ so hai tổng toàn tập đã cho 733.837 vì Center đưa vào 54.439 lượt. H3 chủ yếu phản ánh số lần thay đổi lớn hơn. ProfileP đẩy ra 759.348 lượt, ròng +28.928. Center đẩy ra 39.372 lượt, ròng +15.067. Không đủ kết luận cơ chế nào loại được sai lệch của CLIP. Phép thử này không giới hạn mọi hệ số trên trục đều.

Tái lập từ thư mục dự án bằng `python .method-worktrees/visual-residual-repairs/experiments/visual_residual_repairs/check.py`. Cần các phần evaluator trong P208 và P209. Mã kiểm tra SHA, lớp, ID, gallery, bốn chỉ số trên chín hàng chung và hai bảng chuyển hạng của Best202 trước khi ghép. Không chạy thêm encoder hoặc thay đổi thứ hạng.
