# Đối chiếu P158 · 25/12/2026

Trong khi chấm, chưa dùng điểm để đổi phép chiếu. **Chưa xác lập tính mới.**

|Nguồn gốc|Phép tính và giới hạn|Hệ quả cho kiểm chứng|
|---|---|---|
|[SSP, MM 2024, (6–7, 12–13)](https://arxiv.org/pdf/2407.16977)|Dùng đặc trưng cục bộ và SVD trên tập hỗ trợ, chiếu toàn vector vào không gian thị giác hoặc ngôn ngữ.|Phép chiếu đã có tiền lệ. P158 dùng một ảnh, giữ phần bù của vector trước cập nhật và chiếu riêng số gia. Nếu số gia có ít năng lượng trong span, dự đoán gần Drop.|
|[TraceCLIP, arXiv 2607.26107, (7)](https://arxiv.org/pdf/2607.26107)|Đọc đóng góp OV và điều chỉnh lan truyền QQ bằng biên ngữ nghĩa cho bài toán dense.|Giữ cùng trọng số FP, kiểm tra thay value mà không dùng nhãn hay affinity từ text. Không nhận cách đọc OV là mới.|
|[IsoCLIP, CVPR 2026, phụ lục B](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Magistri_IsoCLIP_Decomposing_CLIP_CVPR_2026_supplemental.pdf)|Phép chiếu chung qua phổ của toán tử liên miền dùng cả hai projector. Không đủ điều kiện chỉ dùng nhánh ảnh.|P158 thay đổi theo nội dung. Rotate và Angle kiểm tra sự phụ thuộc hướng cũng như góc.|
|[P147](../P147/README.md), [P151](../P151/README.md)|P147 bảo toàn Gram 768 chiều bằng tịnh tiến patch trước MLP. P151 đổi trọng số, giữ value.|P158 cố định trọng số rồi chiếu một số gia trong 512 chiều sau OV. Với a phụ thuộc head, tổng không nhất thiết thuộc span tương phản.|

Viết F là vector đầy đủ chưa chuẩn hóa và D là cập nhật cần xét. P158 = P F + (I−P)(F−D). Nó trùng Drop khi PD=0 và trùng FP khi D=PD, có thể cùng hướng sau chuẩn hóa trong các trường hợp khác. Thắng riêng CLIP không đủ. Không có bằng chứng span chứa riêng hình dạng. Một sổ kiểm tra tính mới cần phân biệt với tịnh tiến nội bộ ở block 11 và cắt toàn phần bằng cùng dự đoán.
