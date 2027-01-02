# Patch tốt nhất của sketch chọn text

[49 patch FP](patchstudy/patch_second.md), mỗi sketch một ô. Giữ photo B và 32.875 từ của [P376](DIRECT_GAP_RESULTS.md). Điểm text là tích hai phân bố softmax cosine ×90. Đo riêng chỉ dùng từ đứng đầu của sketch để tra xác suất photo.

1. Chọn ô có AP ảnh–ảnh cao nhất trước photo FP. Dùng ô đó thay Q để chọn text.
2. Tìm ô có AP cao nhất trực tiếp qua text. Đo chiều ngược khi dùng ô này cho ảnh–ảnh.
3. So FP, P376, FP qua từ và ô gần FP. Báo thêm trường hợp cho phép FP trong 50 lựa chọn.

**Hậu kiểm dùng nhãn.** Chấm toàn gallery và chọn trên A, chấm B rồi đảo vai, giữ trùng pixel cùng nửa. Hòa chọn ô đầu. KD-SBIR, seed 42, research.ipynb. [Kiểm tra](GOAL.md).
