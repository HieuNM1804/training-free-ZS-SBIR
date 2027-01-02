# FP có ưu tiên photo do giấy trắng?

[Đổi sketch](MATCHED_MARGINS_RESULTS.md) cho thấy tín hiệu đúng lớp trong FP dù hai lượt vẫn hay chọn cùng ảnh. Kiểm tra liệu hướng cố hữu này đến từ nền.

Dựa vào [đầu vào rỗng, ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html) và [phép chiếu, ACL 2020](https://aclanthology.org/2020.acl-main.647/). Từ giấy trắng lấy FP và 49 token. Chiếu vuông góc khỏi không gian sinh bởi chúng trên cả hai phía, chuẩn hóa lại rồi chấm cosine. Không học bộ phân loại.

So FP gốc, bốn bản, bỏ riêng hướng FP trắng, trừ điểm trắng và tráo chiều cùng hạng. Seed 42. Chỉ tiếp tục nếu tăng mAP và độ chính xác cân bằng ở các cặp đã khóa so FP bốn bản trên cả hai split.
