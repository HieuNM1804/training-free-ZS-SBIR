# MLP 11 thay đổi vị trí đọc hay nội dung nhận dạng?

## Khóa trước khi chạy

[Đo theo tầng](trajectory.md) cho biết MLP ở block 11 khôi phục +7,26 mAP so với trạng thái sau attention. Chênh lệch trung bình lớp giữa hai miền vẫn liên hệ với lớp sai. [Phân rã tuyến tính](readout.md) cho thấy phần nội dung trung bình và phần ưu tiên vị trí có vai trò rất khác nhau. Đây là những điều kiện để đặt câu hỏi liệu MLP cải thiện nội dung nhưng làm hại việc chọn vị trí. Thí nghiệm dùng lại fixed-prefix **nguyên bản**. Không dùng bất kỳ điều chỉnh DC, SCLIP hay GMP nào.

[ResCLIP, CVPR 2025](https://arxiv.org/html/2411.15851v1) tận dụng tương quan QK ở các tầng giữa bằng cách trung bình rồi đưa chúng vào attention cuối trong phân đoạn. Ở đây cô lập đúng một lần ghi của MLP vào bảng patch. Trước và sau MLP dùng cùng các trọng số LN, K, V tại đầu đọc cuối. Không gộp nhiều bản đồ hay nhiều vector. [Tác động bậc hai của neuron](https://arxiv.org/abs/2406.04341) gợi ý phải theo dõi các đường truyền vào head về sau. Tách nơi lấy key và value là dạng can thiệp đã quen thuộc. Đóng góp tiềm năng cần có bằng chứng nhận dạng và định vị tách biệt ngay trong một lần ghi trên SBIR.

$$
\begin{aligned}
X &= \mathrm{Patch}(\mathrm{AfterAttention}_{11}),\quad Y=X+\mathrm{MLP}_{11}(\mathrm{LN}_{11,2}X)\\
A(B)&=\operatorname{softmax}\left(Q_{\rm fixed}K_{12}(\mathrm{LN}_{12,1} B)^\top/\sqrt{64}\right)\\
T(B,C)&=\mathrm{Norm}\left(\mathrm{Out}\left[A(B)V_{12}(\mathrm{LN}_{12,1} C)\right]\right)\\
f &= T(X,Y).
\end{aligned}
$$

Dùng quy ước bias và phép chiếu của fixed-prefix. Một forward, giữ hai trạng thái kề nhau, mỗi trạng thái 49 × 768 số, không tham số điều chỉnh. Một ảnh đầu vào, một vector 512 chiều, cosine nguyên bản. Ký hiệu 0 là trước MLP, 1 là sau.

- Bốn góc dùng cùng cách đọc cho hai miền. 00 và 11 là hai điểm dừng đã lưu, phải tái lập. 01 là ứng viên duy nhất. 10 là đối chứng hoán đổi.
- Đối chứng thêm dùng 01 chỉ ở sketch hoặc chỉ ở photo, phía còn lại dùng 11. Không chọn lại dựa trên điểm.
- Trên mAP, chia thay đổi 11−00 giữa key và value theo trung bình hai thứ tự thay thế. Đo riêng tương tác 11−10−01+00. Phía key bao gồm thay đổi attention do bước LayerNorm. Phía value bao gồm chính bước LayerNorm tương ứng. Dùng source@10 theo kỳ vọng khi hòa điểm để kiểm tra khả năng nhận lại nguồn, không coi là chỉ số đo mặt nạ đối tượng.
- Ứng viên cần đạt 71,39, cận 95% dương so với 11 ở 69,159 và mốc 69,389 lịch sử. Để giữ giải thích cơ chế, đóng góp trung bình của đường key phải âm và value phải dương, hai khoảng không chứa 0. Nếu trượt, dừng, không đổi tầng hoặc pha trọng số. 14.179 sketch và 17.100 photo của Ext‑1, giữ ảnh trùng. CLIP ViT-B/32 khóa trọng số. Bootstrap ghép cặp 5.000 lượt theo 25 lớp, seed 42.
