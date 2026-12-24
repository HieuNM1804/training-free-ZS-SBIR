# P109 · Nguồn gốc tương tác giữa chọn patch và đọc CLS

Đăng ký trước kết quả, nhánh research/visual-routing-mediation từ 3f6909eb ngày 24/12/2026. Chẩn đoán ở Ext-1 đã dùng để phát triển. Không chọn ứng viên theo hàng có điểm cao nhất. Một sketch RGB, mỗi photo độc lập, ViT-B/32 OpenAI khóa, cùng KD, không thay pixel, cosine, T4 Kaggle offline, giữ photo trùng. Không mở Ext-2 hay TU. Mọi nhãn ở evaluator.

P108 có tương tác readout × đổi query âm 5,681 điểm ở 25/25 lớp. P107 gợi ý MLP cuối nhạy với nguồn attention. Phản đề gồm hiệu ứng trần mAP, vector cố định beta của LayerNorm hoặc CLS cộng vào làm đổi thang đo. So với P107, P109 giữ patch-only softmax, thay query, đo trực tiếp sai khác tại mỗi bước.

Gọi m(q) = Wo sum a(q) Vz, b = Wo bV + bo, x là CLS vào block 12. L(u)=unit(P gamma C u), H(u)=unit(P LNpost u), t=x+m+b, F(u)=MLP(LN2 u). C trừ trung bình kênh và P là phép chiếu CLIP. Với q tự nhiên và q đầu vào cố định, chấm L(m), L(m+b), L(t), L(t+F(t)), H(t), H(t+F(t)). Thêm CLIP, PRE và đổi q từng miền ở L(m). Không cộng điểm. Hàng FP là đối chứng. D(g) = mAP(g cố định) trừ mAP(g tự nhiên).

Dự đoán chính là thêm F làm D tăng lớn hơn thêm b, x hay beta. Hiệu ứng F lấy trung bình hai mức beta, beta lấy trung bình hai mức F. Tổng b+x+F+beta đúng bằng tương tác 5,681 điểm nên không gộp tương tác vào riêng MLP. Bác vai trò chính của F nếu CI95 cho F hoặc F trừ từng nguồn khác không dương. Trên mọi bộ ba đo biên cosine trung bình, biên chia độ lệch chuẩn điểm theo truy vấn chỉ sau chấm và xác suất cặp đúng. Nếu không cùng dấu sau chuẩn hóa, không kết luận hiệu ứng biên chung. Ghép đối thủ gần trên và dưới cùng bộ ba theo lớp, hạng và độ khó như P108. Đo riêng sketch và photo. Báo mọi thay đổi AP, sửa/hỏng, vào/ra top 200, CI95 ghép lớp 10.000 seed42. Không tuning. Không nhận phép phân rã là thuật toán mới.

Ba nguồn cơ chế gồm [ICLR 2024](https://arxiv.org/abs/2310.05916) tách thông điệp, [ClearCLIP](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06346.pdf) đối chứng skip và MLP, [Chew et al.](https://arxiv.org/abs/2604.05971) bỏ self ở hàng CLS cuối. Chỉ dùng thành phần thị giác. Không nhận đây là bản sao mọi thiết lập của các bài.
