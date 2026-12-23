# Thứ tự thật và thứ tự không biết ảnh

[Kế hoạch](order_null-plan.md) · [Mã](../../../experiments/ext1_pair_replay/order_null.py) · [Kết quả](order_null.txt) · [Số liệu](order_null.npz) · [Tái lập](../../../experiments/ext1_pair_replay/order_null_report.py)

Sketchy Ext‑1 phát triển, Kaggle T4, `research/ordered-patch-cone` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Giữ nguyên mỗi vector đã nhân attention theo head và [công thức chứng chỉ](pair_cone.md). So với một thứ tự độc lập trên mỗi sketch hoặc đảo thứ tự ưu tiên. 5.000 bootstrap 25 lớp có điều kiện trên gallery và hoán vị, seed 42.

| Cận dưới phần mất AP | Attention | Ngẫu nhiên | Đảo ngược | Attention trừ ngẫu nhiên [95%] |
|---|---:|---:|---:|---:|
| 49 ô |22,257|16,526|17,841|+5,731 [3,761, 7,879]|
| Ô có nét |22,730|19,271|16,987|+3,458 [2,174, 4,950]|
| Nhóm khó, 49 ô |49,166|38,568|43,971|+10,598 [6,620, 14,760]|

Chênh 49 ô dương ở 24/25 lớp. Không suy ra truy hồi ngẫu nhiên tốt hơn. Nón có thứ tự thật bị hạn chế hơn theo phép đếm này. Vì mỗi ô đã chứa hệ số attention nên các ô mạnh có thể lấn át mọi tổng tiền tố. Kiểm lại với cùng hướng từng ô sau khi tách khối lượng.
