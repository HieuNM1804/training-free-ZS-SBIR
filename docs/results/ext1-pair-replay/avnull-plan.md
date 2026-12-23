# Chẩn đoán trước khi thay moment

17/12/2026, `research/attention-value-independence` từ `e04f01ef40504c31c564b8cfdf6853175ac83488`, Sketchy Ext‑1 phát triển, Tesla T4. [Trùng lớp](direct_result.md) còn 4,681 điểm phần trăm ngoài hai từ được dự báo. [Lợi ích Gram](gram_common.md) tập trung vào vài lớp ảnh sai phổ biến. Cần tách thiên lệch còn lại sau khi xóa quan hệ không gian giữa nơi đọc và nội dung được đọc.

Dựa trên phân rã head của [Gandelsman et al., ICLR 2024](https://arxiv.org/abs/2310.05916), [bilinear CNN, ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) và ý tưởng can thiệp attention của [Rao et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Rao_Counterfactual_Attention_Learning_for_Fine-Grained_Visual_Categorization_and_Re-Identification_ICCV_2021_paper.pdf). Rao et al. huấn luyện với attention ngẫu nhiên. Ở đây giữ nguyên 12 vector hệ số ở từng vị trí và 12 value cùng vị trí, chỉ xét kỳ vọng lý thuyết của moment khi hai vị trí độc lập trong một sketch. Không sinh ảnh, không hoán vị trong suy luận, không huấn luyện. Không sử dụng nhãn để tạo đặc trưng.

V là 49×768 trước ma trận chiếu gộp W. A là 49×12, B lặp mỗi cột A 64 lần. Moment quan sát O và moment kỳ vọng E:

O = Wᵀ (B ⊙ V)ᵀ (B ⊙ V) W

E = Wᵀ [(BᵀB / 49) ⊙ (VᵀV)] W.

Không dùng text. Mỗi sketch xét mọi photo đúng trừ chính nguồn, lấy ảnh sai sát trên và sát dưới theo điểm Gram đã chuẩn hóa. Giữ khi cả hai khoảng ≤0,001 và kiểm độ bền ≤0,0001. Đánh giá tỷ lệ E sau căn có dấu và chuẩn Frobenius xếp các ảnh sai cao hơn, cân đều hai phía, trung bình trong query. Nếu cận dưới 95% vượt 50% ở cả hai dung sai thì mới thử O−E trước căn có dấu. Đối chứng công bố riêng kết quả đọc đều trên V để phân biệt tương quan head với pooling thông thường. Bootstrap 5.000 lần theo lớp seed 42. Dữ liệu ghép cặp không thay đổi thứ hạng. Ngưỡng giữ cho MVP là ≥71,39 và cận dưới 95% dương so với hai bản fixed-prefix.
