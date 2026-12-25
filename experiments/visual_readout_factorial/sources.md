# Đối chiếu P202

Ngày 26/12/2026. Tra cứu CLIP residual connection, text-based decomposition, sketch-based image retrieval CLIP và probability simplex. Đây là phép phân tích thứ hạng, chưa xác lập tính mới.

* [ClearCLIP, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06346.pdf), mục 3. Tác giả so sánh attention và residual trên token không gian khi phân đoạn. Đối tượng ở đây là CLS và AP toàn gallery. Cần thử cả khi residual có ích. Không lấy entropy feature theo kênh làm bằng chứng cho độ tập trung trên từ.
* [Gandelsman và cộng sự, ICLR 2024](https://arxiv.org/abs/2310.05916), mục 3–4 và [mã gốc](https://github.com/yossigandelsman/clip_text_span). Phân rã thành phần hình ảnh, đánh giá tác động trực tiếp qua thay bằng trung bình. Giữ khác biệt giữa phân rã tuyến tính của ảnh và hiệu ứng qua MLP rồi xếp hạng. Ở đây MLP được tính lại sau từng can thiệp.
* [Sain và cộng sự, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Sain_CLIP_for_All_Things_Zero-Shot_Sketch-Based_Image_Retrieval_Fine-Grained_or_CVPR_2023_paper.pdf), tr. 2 và 8. Prompt theo miền có học, chỉnh LayerNorm và dùng thông tin lớp. Chỉ đối chiếu. P202 không học prompt và giữ nguyên checkpoint.

Cơ chế đầu đọc, từ điển và hai biểu diễn xác suất là mã P201, commit 994a07e9. Phân tích đóng góp theo giá trị Shapley tính trực tiếp trên tám kết quả ghép cặp, không can thiệp vào suy luận. Trọng số một phần ba cho tập trước rỗng hoặc có hai phần tử, một phần sáu cho tập có một phần tử. Hiệu ứng gắn với lựa chọn trạng thái tắt và phía photo nên không đại diện cho mọi đầu đọc.
