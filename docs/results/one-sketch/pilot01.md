# P01 | Ext-1: từ đứng đầu riêng của photo có lấn át bằng chứng chung?

Trước pilot: 6 sketch/lớp, seed 42, 17.100 photo. Chỉ bộ chấm biết nhãn. B_query=1, đường ống đồng bộ. A-B-A yêu cầu khớp điểm, thứ hạng và AP; không nhận hai sketch. Chỉ đánh giá thăm dò, chưa xác nhận độc lập.

Z là tích vô hướng hai phân bố từ. Khi từ đứng đầu của photo nằm ngoài 32 từ của sketch, thử chặn logit đó ở mức logit thứ nhì rồi chuẩn hóa lại; dự đoán ảnh đúng bị lấn át sẽ vượt ảnh sai, tăng mAP@all và số ảnh đúng top 200 so với Z. Bác bỏ nếu không tăng cả hai, hoặc nếu hạ nhiệt logit photo xuống hệ số 50, chia cho cực đại, hoán vị mặt nạ hoặc chỉ chặn từ bên trong top 32 đạt mức tăng tương đương. Không coi đây là novelty; ngay cả khi thắng phải phân biệt hiệu ứng từ riêng với làm phẳng phân bố. Quan hệ ngoài top 32 không chứng minh từ mô tả chi tiết. Không xem TU.

Nguồn vấn đề: https://arxiv.org/abs/1807.11724 (thiếu thông tin), https://arxiv.org/abs/2401.04860 (tách modality và semantics qua văn bản); đây là giả thuyết về chuẩn hóa cần kiểm tra, không tái dùng huấn luyện của hai bài. Đối chứng có học: Sain et al. CVPR 2023 §3. Phạm vi: phân tích chẩn đoán trước khi chọn cơ chế chính.
