# Nơi thông tin được ghi ở MLP 11

## Phép đo khóa trước khi chạy trên Ext‑1

[Theo dõi CLIP nguyên bản](trajectory.md) cho thấy sau attention 11, MLP 11 khôi phục hơn 7 điểm mAP của đầu đọc fixed-prefix. [Gandelsman và cộng sự](https://arxiv.org/abs/2406.04341) phân tích neuron MLP qua attention về sau. [Geva và cộng sự](https://aclanthology.org/2021.emnlp-main.446/) tách kích hoạt và vector giá trị của FFN. Ở đây hỏi phần nào của kích hoạt thực sự đi vào so khớp sketch–photo khi mỗi miền có độ phủ nét rất khác nhau. Chỉ phân rã kết quả hiện có. Không chạy thử biến thể trong phép đo này.

Theo [mã CLIP](https://github.com/openai/CLIP/blob/main/clip/model.py#L153-L154), mỗi neuron ghi $u g$ với $g=\operatorname{sigmoid}(1.702u)$. Tại một head của đầu đọc, gọi $a_i$ là attention gốc trên patch $i$, $s_i$ là mẫu số của LayerNorm ngay trước phép chiếu value, đã gồm epsilon. Lấy $d=\sum_i a_i/s_i$, $p_i=a_i/(s_i d)$. Tách theo từng kênh ẩn

$$
d E_p[u g] = d E_p[u] E_p[g] + d \operatorname{Cov}_p(u,g).
$$

Thành phần hiệp phương sai bằng 0 nếu kích hoạt không thay đổi theo patch. Giữ nguyên hệ số ở cả hai LayerNorm, projection và chuẩn của vector đầy đủ. Chia tín hiệu thành phần dư cùng bias (R), tích của hai trung bình (M) và hiệp phương sai (C). Kiểm tra tổng ba vector tái lập từng embedding gốc. Phân rã mỗi cosine thành chín tích vô hướng. Chia đều phần tương tác giữa hai phía để báo cáo đóng góp của mỗi thành phần, đồng thời lưu đủ cả chín tích.

Đo trên đúng danh sách đã xếp hạng của mốc zero-data. Đo cosine khác lớp, biên giữa một ảnh cùng lớp khác nguồn và một ảnh khác lớp, biên giữa nguồn và ảnh cùng lớp khác, biên của cặp xếp ngược có trọng số bằng tổn thất AP. Dùng [cách phân bổ chi phí cũ](README.md). Chỉ đọc nhãn trong phép phân tích hậu nghiệm.

**Dự báo có thể bác bỏ.** Nếu chênh lệch không gian của kích hoạt làm nền và chi tiết riêng chi phối lỗi, tỷ phần của C trong biên xếp ngược sẽ cao hơn tỷ phần trong biên phân lớp. Kiểm tra hiệu hai tỷ số giữa các giá trị trung bình toàn bộ truy vấn. Chỉ cân nhắc can thiệp bỏ phụ thuộc giữa u và g khi tỷ phần lỗi dương và cận dưới 95% của hiệu tỷ phần lớn hơn 0. Nếu trượt thì dừng giả thuyết này. Kiểm tra thêm tỷ phần của C ở biên phân biệt nguồn để giải thích. Tỷ phần có thể âm do các vector triệt tiêu nhau. Không đồng nhất phân rã với quan hệ nhân quả. Bootstrap cụm 25 lớp ghép cặp 5.000 lượt, seed 42. Không chọn neuron, head, tầng, lớp hay hệ số theo kết quả.
