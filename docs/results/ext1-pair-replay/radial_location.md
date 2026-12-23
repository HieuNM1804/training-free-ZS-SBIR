# Phân rã mức tăng 3,367 mAP trên 17.100 photo

**Giới hạn quan trọng.** [Đổi thang điểm mà giữ nguyên hạng](radial_quantile.md) đảo dấu tổng phần dư. Không suy ra thiệt hại nội lớp từ các số dưới đây.

Ext‑1 phát triển, `research/radial-patch-moment`, nền `e04f01ef`, Tesla T4. [Kế hoạch](radial_location-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_location.py) · [Kết quả](radial_location.txt) · [Tái lập](../../../experiments/ext1_pair_replay/radial_location_report.py) · [Dữ liệu](radial_location.npz)

Tách ba thành phần sau khi tính cosine. Tâm là điểm trung bình từng lớp. Hai phần còn lại là độ lệch khỏi tâm của ảnh đúng và ảnh sai. Thay lần lượt từ fixed-prefix F sang R, lấy trung bình đóng góp theo sáu thứ tự thay. Nhãn chỉ dùng cho chẩn đoán. AP gốc khớp tuyệt đối từng sketch, sai số AP trung bình sau đổi đơn vị dưới 1,33 × 10⁻⁷.

| Đơn vị đo | Tâm lớp | Ảnh đúng | Ảnh sai |
|---|---:|---:|---:|
| RMS trong lớp | +11,291 | −3,772 | −4,152 |
| Độ lệch chuẩn toàn hàng | +10,399 | −3,472 | −3,560 |

Ở cả hai phép đo, tâm lớp đóng góp dương trong 25/25 lớp. Tỷ lệ chọn đúng lớp theo tâm tăng 1,065 [0,076, 2,034] điểm phần trăm. Trong nhóm khó gồm 2.032 sketch, F và R đạt lần lượt 17,54 và 22,80 mAP. Độ lệch ở ảnh sai làm giảm 2,21 [1,67, 2,78] điểm theo đơn vị RMS trong lớp. Khoảng 95% ghép lớp truy vấn, 5.000 lượt seed 42. Phân rã phụ thuộc hệ tọa độ và không đo trực tiếp khả năng phân biệt instance.
