# Bộ nhớ thị giác từ trọng số có sẵn của CLIP

## Lý do chọn một thay thế khác

Phần MLP trong đường đọc đều của CLIP vừa mang nghĩa phân lớp vừa liên quan đến chênh hướng sketch–photo ở cặp ảnh gốc. [Kết quả theo thành phần](origins.csv) không cho phép kết luận xóa bất kỳ nhóm nào. Do đó giữ nguyên tất cả ghi của encoder. Thay cách biểu diễn toàn ảnh bằng truy hồi trong **một bộ nhớ cố định chỉ phụ thuộc trọng số**, thay vì dùng các ảnh đại diện. Không diễn giải neuron là nhãn lớp hay giả định sẵn mỗi neuron biểu thị một vật thể. Thử xem cùng một hệ trục do CLIP học có khử được khác biệt do cách miêu tả trong khi vẫn giữ đủ phân biệt giữa các lớp hay không.

[CLOOB](https://arxiv.org/pdf/2110.11316) dùng phép đọc Hopfield đối với tập biểu diễn lưu trong quá trình học. [SITH](https://arxiv.org/abs/2603.24653) khảo sát hướng ngữ nghĩa từ ma trận trọng số của head. [Gandelsman và cộng sự](https://arxiv.org/abs/2406.04341) chỉ ra hiệu ứng của neuron có thể truyền qua head phía sau. Kế thừa phép đọc bộ nhớ và theo dõi đường truyền qua value. Phần cần kiểm chứng là dùng **chính các hướng ghi MLP nhìn qua đường đọc patch** làm bộ nhớ chung cho hai miền trong truy hồi không có ảnh tham chiếu. Không dùng SVD hay bước gán tên của các công trình giải thích mô hình. Không dùng hiệu chỉnh DC, GMP, bỏ tầng, lặp đọc hoặc ghép với embedding gốc.

## Quy tắc cố định trước khi chạy

Gọi $C$ là phép trừ trung bình các kênh của một token, $G_1,G_p$ là hai gain của LayerNorm trước attention 12 và sau ViT. Dùng quy ước vector hàng. $W$ chứa 3.072 hướng ghi của MLP 11, mỗi hàng là một cột của c_proj.weight trong PyTorch. $A$ có các hàng độ dài 1. Đầu vào x là embedding fixed-prefix chuẩn của một ảnh.

$$
\begin{aligned}
T &= C G_1 W_V^\top W_O^\top C G_p W_P\\
A_j &= \operatorname{Norm}(W_j T)\\
p(x)&=\operatorname{softmax}(\sqrt{512}\,Ax)\\
f(x)&=\operatorname{Norm}(A^\top[p(x)-\tfrac{1}{3072}\mathbf1]).
\end{aligned}
$$

$T$ đo tác động của việc đưa cùng một hướng đã định tâm và nhân gain vào đầu vào phép chiếu value của mọi patch. Tổng attention mỗi head bằng 1. Phép chiếu bỏ các bias hằng. Đây là phép đo ở đường truyền được chọn. Nó không tái lập chính xác hiệu ứng phi tuyến khi kích hoạt neuron trên một ảnh thật có mẫu số LayerNorm và key thay đổi. Góc chuẩn hóa làm độ lớn của từng hàng mất tác dụng. Hệ số căn bậc hai của số chiều cho phương sai logit bằng một ở truy vấn đẳng hướng chuẩn hóa. Lấy đáp ứng trừ đáp ứng tại truy vấn 0 để phép đọc không mang một vector cố định do bộ nhớ bất đối xứng. Không hề chạy ảnh phụ. Cùng một vector 512 chiều cho mỗi ảnh, cosine chuẩn. Không tham số điều chỉnh. Chi phí ngoài CLIP là hai phép nhân 3.072 × 512 mỗi ảnh.

## Các đối chứng duy nhất

1. fixed giữ nguyên x.
2. basic dùng phép Hopfield gốc với cùng A nhưng không trừ đáp ứng ở 0.
3. linear dùng đáp ứng bậc một tại 0, tỷ lệ với hiệp phương sai của A nhân x, loại cạnh tranh phi tuyến.
4. direct dùng cùng neuron nhưng chiếu trực tiếp bằng $C G_p W_P$ và cùng phép đọc có trừ đáp ứng ở 0. Đo tầm quan trọng của đường truyền qua head.
5. rotated nhân tất cả các hàng A với cùng một ma trận trực giao từ QR nhiễu chuẩn seed 42, giữ mọi tích vô hướng trong bộ nhớ, thay hướng so với CLIP. Dùng cùng phép đọc.
6. writer duy nhất là ứng viên ở công thức trên. Nếu vector đầu ra bằng 0 dùng x và báo số lần.

Giữ nếu đạt 71,39 mAP và cận dưới 95% ghép cặp theo 25 lớp lớn hơn 0 so với cả 69,159 zero-data và 69,389 lịch sử. Muốn quy công cho đáp ứng ở 0, tính phi tuyến và đường đọc phải vượt basic, linear và direct, đồng thời vượt rotated. Nếu trượt, dừng, không sửa nhiệt độ, lớp, kích thước hay cộng tín hiệu khác. Đánh giá sau trên 14.179 sketch và toàn bộ 17.100 photo Ext‑1, seed 42, 5.000 mẫu bootstrap. Mọi đối chứng dùng cùng encoder và evaluator.
