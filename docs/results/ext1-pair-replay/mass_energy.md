# Độ lớn đóng góp của patch giải thích phần tăng ở photo

[Moment bậc một đối xứng](radial.md) đạt 72,526 mAP. [Khoảng cách phân bố](mass_profile.md) và [phân tích lỗi](radial_loss.md) kiểm tra các giả thuyết trên Ext‑1.

18/12/2026 · Sketchy Ext‑1 phát triển · `research/photo-moment-bisector` trên `e04f01ef` · Kaggle Tesla T4. CLIP ViT‑B/32 cố định, 14.179 sketch, giữ đủ 17.100 photo. Mỗi ảnh xử lý độc lập.

[Kế hoạch](mass_energy-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_energy.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/mass_energy_report.py) · [Dữ liệu](mass_energy.npz) · [Kết quả](mass_energy.txt) · [Hai miền](mass_swap.md)

Giữ sketch C và 49 hướng uᵢ = mᵢ / ‖mᵢ‖ trên từng photo. mᵢ là đóng góp patch đã nhân attention, bᵢ là attention trung bình 12 head. Khi cộng các tích ngoài uᵢuᵢᵀ, Gram G cho hệ số eᵢ = ‖mᵢ‖² và moment điều kiện C cho tᵢ = eᵢ/bᵢ. Tách dãy hệ số đã sắp xếp và thứ tự patch nhận các hệ số. Hai ô chéo là can thiệp chẩn đoán. Toàn bộ ảnh đầu vào và hướng đặc trưng được giữ cố định.

| Dãy độ lớn | Thứ tự patch | mAP | P@100 |
|---|---|---:|---:|
| e | e | 70,030 | 77,114 |
| e | t | 69,798 | 77,003 |
| t | e | 72,205 | 77,767 |
| t | t | 72,041 | 77,670 |

Đổi dãy độ lớn tăng 2,175 và 2,243 điểm, cùng tăng ở 23/25 lớp. Trung bình +2,209 [1,373, 3,012]. Đổi thứ tự giảm 0,232 và 0,164 điểm. Trung bình −0,198 [−0,267, −0,137]. Tương tác +0,068 [0,029, 0,110]. Khoảng 95% ghép theo 25 lớp truy vấn, 5.000 lượt seed 42, gallery cố định. Kết quả thăm dò chưa hiệu chỉnh đa kiểm định.

Trong phép chuyển G sang C ở phía photo, hiệu ứng dương đến từ phân bố độ lớn. Chưa xác định được các patch đó thuộc vật thể, nền hay texture. Chưa chứng minh cơ chế này giải thích toàn bộ domain gap của CLIP. Giữ C đối xứng 72,041 làm ứng viên đơn giản. Điểm 72,205 dùng để phân tích. [Đối chứng trung điểm](bisector.md) đạt 72,393 và làm suy yếu lập luận về tính mới của phép chiếu.
