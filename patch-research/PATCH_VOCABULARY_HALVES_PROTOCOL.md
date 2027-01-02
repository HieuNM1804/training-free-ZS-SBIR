# Một ô có thắng nhờ nhiều nhóm từ?

Từ [hiệu ứng từ mới](PATCH_TEXT_MIGRATION_RESULTS.md), kiểm tra bằng [tách bước chọn và đánh giá](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html). **Hậu kiểm có nhãn**. Chia ngẫu nhiên 32.875 ID làm hai, seed 42. Tính lại softmax mỗi phía trên đúng nửa đang dùng. Chọn ô text tốt nhất theo AP trên nửa từ X và photo A. Chấm bằng Y trên B. Đảo cả hai chiều.

So với Q trên Y, cùng từ khi chọn, chọn theo ảnh–ảnh, và tráo ô trong từng sketch. Đo cả AP bằng đủ từ trên B. Hai nửa vẫn có thể có từ gần nghĩa. Chỉ ưu tiên nếu chéo từ hơn Q ít nhất 5 điểm, CI95 dương cả hai split. Kiểm tra riêng nhóm khó. [Mốc](ORACLE_PATCH_TEXT_RESULTS.md).
