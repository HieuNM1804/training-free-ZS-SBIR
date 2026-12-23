# Vì sao thắng ở các cặp sát điểm mà vẫn mất AP

18/12/2026 · Ext‑1 · [Kế hoạch](role_crosscost-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_crosscost.py) · [Bảng](role_crosscost.txt) · [Kết quả](role_crosscost.npz)

So chênh AP theo [số positive mà từng negative đi qua](radial_crossing.md). Tổng hai chiều khớp hiệu AP cho mỗi truy vấn đến 1e−10. AP so với evaluator gốc lệch tối đa 1,99 × 10⁻⁷. Bootstrap theo 25 lớp 5.000 lần seed 42.

| Thay bằng hướng tiếp tuyến | Thu lại | Thiệt hại | Chênh mAP | Tỷ trọng thiệt hại khi vượt hơn nửa số ảnh đúng |
|---|---:|---:|---:|---:|
| Từ Mq |1,057|4,641|−3,585|3,96% [2,60, 5,36]|
| Từ z |2,769|20,375|−17,606|60,21% [55,92, 64,00]|

So z, vượt đúng một positive chỉ chiếm 0,027% thiệt hại. Đảo xa cũng đóng góp 61,11% phần thu lại. Chẩn đoán thắng cục bộ chưa kiểm tra được thứ tự toàn cục. Chỉ đối chứng Mq giữ nguyên đầu đọc photo và cô lập phép chiếu. Với Mq, đa số mất mát lại ở khoảng 2 đến 1/4 số positive. Không thể gán toàn bộ mức giảm so z cho chiếu vuông góc. [MVP bị loại](role_tangent.md).
