# Thử chuyển cơ chế của SCLIP sang truy hồi sketch–photo

## Khóa giả thuyết trước khi chạy

Cùng ViT-B/32, cùng bộ chấm Sketchy Ext‑1, seed 42. Nhánh research/sbir-csa-moments. [Quan sát theo tầng](trajectory.md) cho thấy ở vị trí cuối còn làm thay đổi bảng patch, phải xét attention và phản ứng của MLP ngay sau nó. Khi chỉ đổi phía sketch, lợi ích ước tính của cả block lớn hơn khi chỉ đổi phía photo. Không dùng bất đối xứng này để chọn cách xử lý riêng cho từng miền. Thử cùng một toán tử độc lập trên mỗi ảnh.

[SCLIP](https://arxiv.org/pdf/2312.01597) ở công thức 3 và [mã nguồn](https://github.com/wangf3014/SCLIP/blob/main/clip/model.py#L258-L285) dùng tổng hai softmax, gồm đủ CLS, nạp lại vào nhánh residual rồi MLP. Dùng cùng trọng số CLIP ViT-B/32 của dự án. [AdaIN](https://arxiv.org/abs/1703.06868) đã giới thiệu cách khớp trung bình và độ lệch chuẩn từng kênh. Hai phép toán này đều được kế thừa.

Thay đổi kiểm chứng ở đây là giữ các thống kê theo kênh của chính thông điệp attention gốc khi thay đổi vị trí phân bố thông tin giữa các patch của cùng ảnh. Giả thuyết là ở SBIR, tín hiệu phân lớp của toàn ảnh cần được giữ lại cho MLP trong khi cách phân phối không gian có thể đổi. Không lấy ảnh phong cách khác hoặc thống kê theo miền.

$$
\begin{aligned}
A&=\operatorname{softmax}(QK^\top/\sqrt d),\quad S=\operatorname{softmax}(QQ^\top/\sqrt d)+\operatorname{softmax}(KK^\top/\sqrt d)\\
X&=\operatorname{out}(AV)_{\mathrm{patch}},\quad Y=\operatorname{out}(SV)_{\mathrm{patch}}\\
\widehat Y&=\mu(X)+\sigma(X)\odot(Y-\mu(Y))/\sigma(Y)\\
Z&=P+\widehat Y,\qquad f=\operatorname{FixedRead}(Z+\operatorname{MLP}_{11}(\operatorname{LN}_{2}(Z))).
\end{aligned}
$$

Trung bình và độ lệch chuẩn tính theo 49 ô riêng từng kênh. Nếu một kênh của Y hằng, giữ X ở kênh đó. $\widehat Y$ là nghiệm gần Y nhất theo chuẩn Frobenius khi buộc khớp trung bình và phương sai theo kênh với X, do bất đẳng thức Cauchy–Schwarz trên hai vector đã trừ trung bình. X và Y chỉ dùng để tính một lần ghi tại block 11. Không có phép ghép các embedding hay điểm số.

## Đối chứng và ngưỡng loại

1. Tái lập phép CSA ở block 12 và dùng CLS theo mã nguồn. So với CLS của CLIP gốc để đo mức chuyển trực tiếp. Hai lượt này không phải mAP phân đoạn do bài gốc công bố.
2. Đối chứng cùng vị trí với fixed-prefix ở block 11. So phép CSA đúng tổng hai softmax với đối chứng chia đôi tổng. Việc này tách ảnh hưởng nhân đôi tổng khối lượng mỗi hàng.
3. Chỉ cấu hình khớp hai moment ở block 11 là ứng viên. Mọi cấu hình cùng dùng đủ ảnh, trọng số và cosine. Chỉ chấp nhận khi đạt ít nhất 71,39 mAP, bootstrap cụm lớp ghép cặp 95% dương so với cả zero-data 69,159 và tham chiếu 69,389. Để quy công cho điều chỉnh cần hơn CSA cùng vị trí và đối chứng chia đôi theo bootstrap. Nếu trượt, dừng. Không thay đổi nhiệt độ, trọng số, số tầng hay kết hợp với bất kỳ nhánh trước.
