# P200 · Phải gộp patch trước hay sau khi nhận diện?

Khóa 2026-12-26T02:37:19.086742 trên Ext‑1. P199 có 1,178/1,402 điểm tương tác không cộng được sau hạng 1000. P86 ghi nhận 11,289 điểm AP mất ở lỗi chung sâu. Chưa biết có phải vật thể nhỏ bị nội dung khác lấn át. Giả thuyết hẹp hơn là gộp trước phi tuyến cuối làm mất bằng chứng khi nhiều head viết từ cùng vị trí. Sửa phải thể hiện ở lỗi sâu mà cả CLIP và FP cùng mắc. Rủi ro là ảnh cần phối hợp nhiều phần xa nhau.

Với a là attention fixed-prefix qua 49 patch, m là mean value mỗi head, r là trung bình a qua head. Đọc từng vị trí i bằng m_h+(a_hi/r_i)(v_hi−m_h), giữ residual CLS và MLP cuối. Kỳ vọng theo r đúng bằng m. Dùng căn phân bố từ CLIP sau khi lấy kỳ vọng theo r làm vector duy nhất. Cosine. Một nguồn 32.875 token CLIP đã khóa. Scale 100 cũ. Không dùng nhãn. Không huấn luyện. Không chọn k.

Giữ khi mAP@all hơn Psham ít nhất 2 và hơn Global ít nhất 1,5 điểm với ≥17 lớp tăng so Global. CI ghép lớp 95% cận dưới dương so mọi đối chứng hai phía. Phải sửa nhiều hơn hỏng ở dương sau 1000 của Global và tăng ảnh đúng top 200. Tráo riêng vị trí trong từng head phải kém hơn khi sửa lỗi chung sâu so Local. Kiểm tra bỏ trừ tâm, gộp trước softmax, không chữ và tách từng phía. Seed 42. KD native lệch phải báo. Loại nếu trượt.
