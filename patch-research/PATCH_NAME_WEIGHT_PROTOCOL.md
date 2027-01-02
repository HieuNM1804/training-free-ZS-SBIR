# Có cần patch để gán trọng số?

Giữ [64 đề cử của FP](PATCH_NAME_BUDGET_RESULTS.md) và phương án giữ nguyên P376. Đổi một từ ở Q. So xác suất lớn nhất qua 49 ô, xác suất FP, mức bằng từ đầu Q, chỉ dùng từ đó và tráo 64 trọng số patch trên cùng sketch. Cùng photo B. Seed 42.

**Hậu kiểm có nhãn.** Mỗi cách chọn theo AP trên A, chấm B rồi đảo vai. Đo thêm cùng danh tính từ do patch chọn và chiều ngược lại, tách hiệu ứng danh sách. Dừng dùng patch gán trọng số nếu không hơn mức từ đầu Q ít nhất 5 điểm với CI95 dương trên cả hai split. [Đích](GOAL.md).
