# Đáp ứng của bộ đọc với dịch chuyển chung của các patch

## Giả thuyết độc lập

[Phân rã trên thứ hạng gốc](cross-head.md) cho thấy 64 hướng đáp ứng mạnh nhất chiếm 67,30% phần chênh lệch cosine trên các cặp bị đảo, trong khi đóng góp 41,30% chênh lệch phân lớp. Đây là liên hệ trên các lỗi có sẵn, chưa chứng minh dịch chuyển chung gây lỗi. Không chọn hay xóa nhóm 64 chiều dựa trên quan sát này.

Nếu cùng một vector $b$ được cộng vào tất cả các patch ở **đầu ra của LayerNorm trước phép chiếu key và value**, trong mỗi head mọi logit tăng cùng lượng. Attention không đổi. Vì tổng trọng số một head bằng 1, thay đổi của vector trước khi chuẩn hóa là $bM$, xác định được từ mô hình mà không xem ảnh. Khác biệt tự nhiên giữa sketch và photo có thể phức tạp hơn phép dịch chuyển này.

$$
\begin{aligned}
M&= W_V^\top W_O^\top (I-\mathbf1\mathbf1^\top/d)\operatorname{diag}(\gamma)W_P\\
z(X+\mathbf1 b)&=z(X)+bM\\
C&=M^\top M,\qquad \rho=\operatorname{tr}(C)/512\\
f(X)&=\operatorname{Norm}\big[z(X)(C+\rho I)^{-1/2}\big].
\end{aligned}
$$

Giả định nhiễu dịch chuyển đẳng hướng, cộng một sai số đầu ra đẳng hướng có cùng tổng năng lượng. Điều chuẩn theo phương sai trung bình giống [quy tắc của mốc tham chiếu](../../../tf_sbir/single_noun.py#L9-L15). Ở đây hiệp phương sai được tính bằng trọng số thị giác. Không ước lượng tâm, không dùng photo seen, embedding của ảnh khác, text hay trạng thái học được. Ma trận được dựng trước khi trích xuất ảnh và áp dụng giống nhau cho hai miền.

[IsoCLIP](https://arxiv.org/abs/2603.19862) cũng nghiên cứu phép chiếu cho so khớp nội miền. [Whitened CLIP](https://openreview.net/pdf?id=FIME06SV71) sử dụng thống kê đặc trưng. Đóng góp khả dĩ nằm ở định luật đáp ứng chính xác của phép đọc cố định và lợi ích của hiệp phương sai suy ra chỉ từ nhánh ảnh. Whitening và điều chuẩn theo trace đã có tiền lệ.

Điều kiện loại giữ nguyên 71,39 và bootstrap 95% ghép cặp dương với cả hai mốc. Nếu qua mới so với phép đổi trục vòng cố định một vị trí trên phổ giữ nguyên giá trị riêng, kiểm tra lợi ích do đúng hướng. Không dò hệ số, không dùng sản phẩm từ phép đọc 327 chiều.

## Kết quả và quyết định

**Loại.** Trên toàn bộ 14.179 truy vấn và 17.100 ảnh, [phép đọc](../../../experiments/ext1_visual_error_audit/mvp/shift.py) đạt 70,022 mAP và 77,181 P@100. Chênh ghép cặp với zero-data là +0,863 [0,279, 1,440]. Có 19 lớp tăng, 6 lớp giảm. Chênh với 69,389 là +0,633 [−2,387, 3,937]. Tỷ lệ lượt bootstrap tăng ít nhất 2 điểm so với mốc lịch sử là 18,94%.

Sai số đồng nhất thức trên đầu vào giả lập là $4,16\times10^{-16}$. Giá trị $\rho$ tính trực tiếp từ trọng số là 0,00735754. Phổ của $C$ khớp bình phương giá trị kỳ dị của $M$ được đo độc lập. Bằng chứng này xác minh phép tính. Mức tăng được quan sát chưa đạt yêu cầu và chưa đủ để kết luận chính dịch chuyển chung gây ra lỗi. Không thay hệ số, không ghép với giới hạn độ phủ hay can thiệp block 11.
