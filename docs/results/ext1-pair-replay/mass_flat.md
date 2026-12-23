# Phân bổ attention ở photo sau khi khớp độ tập trung

[Kế hoạch](mass_flat-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/mass_flat.py) · [Dữ liệu](mass_flat.npz) · [Tái lập](../../../experiments/ext1_pair_replay/mass_flat_report.py) · [Kết quả](mass_flat.txt)

18/12/2026, `research/photo-moment-bisector`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4. Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo nguyên vẹn. Sketch giữ C. Ở photo, xᵢ=mᵢ/bᵢ. Trên 49 vector cố định, G tương đương dùng khối lượng q tỷ lệ với b² sau chuẩn hóa. C dùng b. Đối chứng M co q về phân bố đều đến khi tổng bình phương của M bằng tổng bình phương của b trên chính ảnh đó. Trật tự khối lượng được giữ nguyên. Kiểm tra khớp từng ảnh với sai số 10⁻¹².

| Trọng số photo | mAP | P@100 |
|---|---:|---:|
| Đều | 68,085 | 76,249 |
| G | 70,030 | 77,114 |
| M | 71,382 | 77,396 |
| C | 72,041 | 77,670 |

Từ G đến M tăng 1,352 [0,652, 2,002] điểm. Từ M đến C tăng thêm 0,659 [0,429, 0,894], tăng ở 22/25 lớp. Phân bổ đều làm mất 3,956 [2,221, 5,902] điểm so C. Khoảng 95% từ 5.000 bootstrap ghép theo lớp truy vấn, seed 42, gallery cố định. [Cùng mã hai miền](mass_swap.md) cho thấy hiệu ứng lớn hơn ở photo. Đối chứng chỉ ghép tổng bình phương của khối lượng. Chưa kiểm soát độ dài vector nội dung, hướng hoặc nền ảnh. Không suy ra tính duy nhất của b hay nguyên nhân ở cấp pixel.
