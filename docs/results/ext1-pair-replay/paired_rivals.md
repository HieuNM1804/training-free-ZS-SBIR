# Thứ tự lớp gây nhầm thay đổi theo từng bản vẽ

Ext‑1 phát triển, `research/weight-moment-null`, nền `e04f01ef`, Tesla T4. [Kế hoạch](paired_rivals-plan.md) · [GPU](../../../experiments/ext1_pair_replay/paired_rivals.py) · [Dữ liệu](paired_rivals.npz) · [CPU](../../../experiments/ext1_pair_replay/paired_rivals_report.py) · [Kết quả](paired_rivals.txt)

Đếm toàn bộ 159.295.349.829 bộ gồm sketch, ảnh đúng và ảnh sai. Gọi Hᵢ(c) là tỷ lệ B1 và W0 cùng xếp sai trong các cặp có lớp âm c, pᵢ(c) là tỷ trọng AP mất của R do lớp này. Với hai bản vẽ i,j cùng nguồn, tính (pᵢ−pⱼ)ᵀ(Hᵢ−Hⱼ)/2. Thay H bằng thứ hạng chuẩn hóa từ 0 đến 1 trong 24 lớp âm để loại ảnh hưởng của độ khó chung làm thay đổi đồng loạt các giá trị mà giữ thứ tự. Cân đều nguồn, bootstrap ghép 25 lớp, 5.000 lượt, seed 42.

| Chênh AP giới hạn ở cả ba hệ | Số cặp | Hiệu gốc, điểm phần trăm | Hiệu phân vị × 100 |
|---|---:|---:|---:|
| Không giới hạn | 35.852 | 2,578 [1,638, 3,789] | 5,850 [4,749, 7,142] |
| 5 điểm | 11.438 | 0,876 [0,471, 1,503] | 2,027 [1,578, 2,602] |
| 2,5 điểm | 8.749 | 0,318 [0,193, 0,504] | 1,416 [1,107, 1,780] |

Cả hai đại lượng dương ở cả 25 lớp trong cả ba điều kiện. Nhóm chặt nhất chỉ bao phủ 11,64% tổn thất R. Đồng biến giữa các đầu đọc cho thấy bản vẽ đi kèm thay đổi cụ thể về lớp gây nhầm. Chưa định danh được thông tin thị giác gây lỗi. Đây là chẩn đoán có nhãn, không phải mức mAP tăng.
