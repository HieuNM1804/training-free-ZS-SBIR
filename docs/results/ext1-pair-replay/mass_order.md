# Tách độ lớn khỏi thứ tự làm đảo dấu so sánh

[Kế hoạch](mass_order-plan.md) · [T4](../../../experiments/ext1_pair_replay/mass_order.py) · [Dữ liệu](mass_order.npz) · [Phân tích](../../../experiments/ext1_pair_replay/mass_order_report.py) · [Bootstrap](mass_order.txt)

Ext‑1 phát triển, Kaggle T4, `research/ordered-patch-cone` gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Cùng 49 hướng, cùng hoán vị. Với m là tổng value đã nhân attention từng head và b là attention trung bình, xét hệ số ngoài giảm dần áp lên m hoặc m/b. Mất AP tối thiểu được chứng nhận bằng các cặp đảo trên mọi tia sinh, tính theo điểm trên 100.

| Vector | Thứ tự attention | Ngẫu nhiên | Hiệu hai cận [95%] |
|---|---:|---:|---:|
| m |22,257|16,526|+5,731 [3,761, 7,879]|
| m/b |17,218|29,921|−12,703 [−16,328, −9,291]|

Với thứ tự attention, nón m nằm trong nón m/b. Cận giảm 5,039 [3,841, 6,474]. Tương tác giữa cách đặt khối lượng và thứ tự là 18,434 [15,107, 21,937]. Không suy ra thay cách đọc tăng mAP. Nón ngẫu nhiên sau chia có thể mất vector F trong khi nón theo attention giữ F. Kiểm đối chứng có chung F trước khi kết luận về thứ tự.
