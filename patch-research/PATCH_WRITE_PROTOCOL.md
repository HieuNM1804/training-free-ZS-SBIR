# MLP 11 ghi riêng cho từng ô hay cho cả hình?

Theo [ảnh hưởng qua attention kế tiếp, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff73af253974e6144c4eddf896d3095a-Abstract-Conference.html). Tại [block 11](PATCH_ONSET_RESULTS.md), u là trạng thái sau attention, d là đầu ra MLP. So u+d với u, u+trung bình d trong sketch, u+d tráo giữa 49 ô (không điểm cố định, seed 42), u+d trừ trung bình d. Thêm đối chứng chỉ đọc d.

**Hậu kiểm.** Chọn theo AUC nửa A, chấm nửa B trên đầu đọc gốc, đảo vai. Giữ photo FP. Nếu ghi đúng ô hơn cả ghi chung lẫn tráo với cận dưới CI95 dương hai split, đo xem hướng ghi có giúp nhận diện ô tốt khi thiếu nhãn. Ngược lại dừng. [Cấu hình](GOAL.md).
