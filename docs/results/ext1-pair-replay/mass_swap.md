# Khối lượng attention tác động mạnh hơn ở photo

[Tách độ lớn và thứ tự patch ở photo](mass_energy.md) cho hiệu ứng trung bình +2,209 và −0,198 mAP. C đối xứng đạt 72,041 trên Ext‑1.

[Khớp độ tập trung trên từng photo](mass_flat.md) cho thấy chênh 0,659 mAP còn lại ở 22/25 lớp tăng.

Ngày 17–18/12/2026. `research/photo-moment-bisector`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4. Chỉ Sketchy Ext‑1 phát triển. CLIP ViT‑B/32 đóng băng, 14.179 sketch, đủ 17.100 photo. Khoảng 95% ghép 25 lớp, 5.000 lượt, seed 42, gallery cố định. Nhiều phép kiểm trên cùng tập, chưa hiệu chỉnh đa kiểm định.

## Giữ nguyên mã và thay một phép chia

[Kế hoạch](mass_swap-plan.md) · [GPU](../../../experiments/ext1_pair_replay/mass_swap.py) · [Dữ liệu](mass_swap.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_swap_report.py) · [Kết quả](mass_swap.txt)

Với mᵢ là đóng góp của patch đã nhân attention và bᵢ là trung bình attention 12 head tại patch đó, Gram G cộng các tích ngoài mᵢmᵢᵀ. Moment C chia từng tích ngoài cho bᵢ trước khi cộng. Cả hai dùng cùng căn có dấu, chuẩn Frobenius và tích vô hướng. Khi chia một patch thành các phần có cùng nội dung và chia tỷ lệ cả mᵢ lẫn bᵢ, C được bảo toàn. Đây là bất biến đại số của đầu đọc. Không thay ảnh đầu vào.

| Sketch | Photo | mAP | P@100 |
|---|---|---:|---:|
| G | G | 69,549 | 76,060 |
| C | G | 70,030 | 77,114 |
| G | C | 71,526 | 76,644 |
| C | C | 72,041 | 77,670 |

Đổi G thành C ở photo tăng 1,977 [1,188, 2,727] hoặc 2,011 [1,178, 2,819] mAP tùy sketch, đều tăng ở 23/25 lớp. Phía sketch chỉ tăng 0,481 hoặc 0,515 và cả hai khoảng chứa 0. Chênh hiệu ứng photo trừ sketch +1,496 [0,566, 2,378]. Tương tác +0,034 [−0,053, 0,125]. Phía sketch tăng P@100 khoảng một điểm trong cả hai điều kiện. Hai đầu GG, CC tái lập từ mã cũ với sai khác mAP dưới 0,000001 điểm. Chưa định danh được nền, texture hay vị trí vật thể là nguyên nhân.

## So với đầu đọc hạng một

[Thiết kế](bisector_factor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/bisector_factor.py) · [Dữ liệu](bisector_factor.npz) · [Bảng đầy đủ](bisector_factor.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/bisector_factor_report.py)

P là tích ngoài của hướng fixed-prefix với chính nó, cùng căn có dấu và chuẩn như C. P khác Gram G. Dòng đầu là một đối chứng hạng một, còn fixed-prefix ban đầu đạt 69,159 mAP.

| Sketch | Photo | mAP | Chọn đúng nguồn trong hai ảnh cùng lớp, % |
|---|---|---:|---:|
| P | P | 70,196 | 60,957 |
| C | P | 71,633 | 60,349 |
| P | C | 71,161 | 61,982 |
| C | C | 72,041 | 61,997 |

Tương tác CC−CP−PC+PP bằng −0,557 [−0,957, −0,220] trên mAP và +0,623 [0,399, 0,877] trên chọn đúng nguồn. Hai miền không bổ trợ đồng thời trên cả hai mục tiêu. Khi photo là P, đổi sketch P sang C làm tỷ lệ chọn nguồn giảm 0,608 điểm phần trăm. Khi photo là C, thay đổi này là +0,015 [−0,228, 0,240]. So với CP, CC cải thiện chọn nguồn 1,648 [1,354, 1,939] điểm ở 25/25 lớp.

## Quyết định

CC qua mốc sàng lọc pure visual. Chênh với F +2,882 [1,670, 4,096], với 69,389 lịch sử +2,652 [0,087, 5,477]. So B1 chỉ +3,238 [−1,199, 8,507]. [Phép chiếu và đối chứng trung điểm](bisector.md) chưa chứng minh tính cần thiết của phép chiếu. Giữ CC làm mốc nghiên cứu sạch. Chưa tuyên bố đạt mục tiêu công bố hoặc đánh giá độc lập.
