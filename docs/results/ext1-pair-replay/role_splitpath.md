# Không xác nhận attention phía photo là nguyên nhân chính

18/12/2026 · Sketchy Ext‑1 phát triển · research/patch-tangent-readout trên e04f01ef · T4 · [Kế hoạch](role_splitpath-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_splitpath.py) · [Bảng](role_splitpath.txt) · [Dữ liệu](role_splitpath.npz)

Dùng cùng các trạng thái block 12 của [phép hoán đổi đường](route_mediated_ap.md). Chỉ thay phân bố attention giữa 49 patch, giữ khối lượng dành cho CLS. B đo xác suất hai sketch khác nguồn cùng chọn một photo của cặp nguồn, U đo xác suất chọn đúng photo riêng. Cả hai là chỉ số chẩn đoán sau trích xuất. Dấu âm của B và dấu dương của U là chiều kỳ vọng.

| Can thiệp | ΔB, điểm phần trăm | ΔU, điểm phần trăm |
|---|---:|---:|
| Cosine, hiệu trực tiếp photo trừ sketch |+0,530 [0,161, 0,927]|−0,084 [−0,248, 0,065]|
| z, hiệu trực tiếp photo trừ sketch |−3,029 [−4,894, −1,050]|+0,363 [−0,164, 0,923]|
| z, qua MLP photo trừ sketch |+4,857 [2,932, 6,791]|−0,721 [−1,231, −0,265]|
| z, cả block chỉ ở photo |−0,476 [−1,078, 0,070]|+0,001 [−0,139, 0,148]|
| z, cả block chỉ ở sketch |−2,303 [−3,434, −1,310]|+0,359 [0,095, 0,639]|

Bác bỏ theo kế hoạch. Thay cả block phía sketch làm U tăng nhưng [mAP trên toàn gallery](route_mediated_ap.txt) chỉ thay đổi +0,006 [−1,073, 0,919]. Không dùng tín hiệu này để sửa photo hay tuyên bố đã giải quyết domain gap. CI95 bootstrap 25 lớp, 5.000 lần seed 42. Chênh NN so đối chứng float32 dưới 0,003 điểm phần trăm.

[Phân rã mất AP](role_anova.md) trên toàn bộ Ext‑1 cho thấy 13,46 trên 21,99 điểm chi phí của z biến thiên giữa các bản vẽ cùng ảnh nguồn. [Đối chứng giữ kích thước nhóm](role_groupnull.md) cho kỳ vọng 14,90 điểm khi hoán vị liên kết nguồn trong lớp. Chưa xác định phần nào do nét vẽ, nội dung được chọn hay nhiễu của CLIP.
