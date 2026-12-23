# Từ đâu xuất hiện chênh lệch về liên hệ giữa hai patch?

19/12/2026 · Sketchy Ext‑1 phát triển · `research/spatial-write-coupling` trên `4922e206` · Kaggle T4. Ở [đối chứng block 11](role_writebind-plan.md), thông tin tương hỗ giữa chỉ số patch gửi và nhận trung bình 0,383 nat ở photo, 0,143 nat ở sketch. So sánh này gồm cả photo mở rộng và chưa cân theo nguồn. Xóa liên hệ ở đúng block này cho 72,506 so với 72,526 mAP. Chưa biết chênh lệch đến từ đâu, và giá trị trung bình có phản ánh cùng nội dung không.

## Đại lượng không bị ảnh hưởng bởi mức ưu tiên chung của từng hàng hay cột

Trong mỗi ảnh, block và head, đặt X là 49 token sau ln₁, Q,K là các chiếu 64 chiều và L=QKᵀ/8. H là phép trừ trung bình theo vị trí, v(Z)=‖HZ‖²_F/49. Vì log A chỉ khác L ở số hạng từng hàng, H log(A) H = H L H. Năng lượng tương tác E = ‖HLH‖²_F/49². Đặt g = 64E/(v(Q)v(K)). Nếu C là hiệp phương sai theo vị trí với mẫu số 49, g = tr(C_Q C_K)/(tr C_Q tr C_K). g không phụ thuộc độ dài chung của Q hay K.

$$\log E=2\log v(X)+\log[v(Q)/v(X)]+\log[v(K)/v(X)]+\log g-\log64.$$

Đo thêm I là thông tin tương hỗ của A chuẩn hóa trên bảng con 49 × 49. Ghi log(I/E) để đóng phân rã log I. Đây là phần dư gồm ảnh hưởng chuẩn hóa softmax, biên, cấu trúc và phi tuyến. Không gọi đó là cơ chế nguyên nhân riêng. Kiểm chứng trực tiếp công thức hiệp phương sai và bất biến theo hàng, cột trên mẫu của mỗi block. Ở đầu vào, đo v(C) của đầu ra phép chập patch trước cộng vị trí, v(P) của bảng vị trí, tương tác 2⟨HC,HP⟩/49 và tổng v(C+P). Không tạo hoặc sửa ảnh.

## Phép so đã khóa

Đo đủ 12 block và 12 head, dùng từng ảnh gốc một lần. Trước hết lấy trung bình đều trên head trong ảnh. Giữ cả trung bình số học I và log I. Chênh chính là photo nguồn trừ trung bình các sketch đúng nguồn, sau đó cân đều 100 nguồn mỗi lớp và 25 lớp. Đo thêm chênh trên trung bình lớp với toàn bộ photo gồm bản trùng. Ghi riêng trung bình không cân lớp để đối chiếu chạy trước. Không dùng bất kỳ trung bình nào làm đầu vào truy hồi.

Kiểm tra dự báo rằng khác biệt năng lượng tương tác chủ yếu đến từ độ phân tán token, bằng điều kiện 2Δlog v(X) > Δlog E / 2 > 0 qua CI ở block 11. So sánh thêm |Δlog E − 2Δlog v(X)| và |Δlog E| trên từng lớp, báo mọi block. Nếu phần còn lại đổi dấu với độ lớn tương đương hoặc lớn hơn, không đề nghị chuẩn hóa dựa trên độ phân tán. Không suy nội dung texture từ thống kê độ phân tán. Bootstrap 25 cụm lớp 5.000 lần seed 42. Chỉ block 11 có giả thuyết chính. Các block khác dùng mô tả. Một chênh lệch lớn ở đây chưa đủ để đề xuất phương pháp, cần tín hiệu gây mất thứ hạng.

[Phân tích ELPO](https://arxiv.org/abs/2612.08331) tách tương tác theo tính đối xứng của ma trận trọng số QK. [Nghiên cứu về perceptual grouping](https://arxiv.org/abs/2303.01542) xem attention như quá trình gom nhóm tín hiệu thị giác. Ở đây phân rã trực tiếp tín hiệu phụ thuộc ảnh sau khi loại mức ưu tiên từng hàng và cột, cùng một CLIP và cùng nguồn trên hai miền.
