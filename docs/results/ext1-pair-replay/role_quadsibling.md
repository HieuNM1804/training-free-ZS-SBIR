# Đối chứng thay bản vẽ trong ghép cặp hai chiều

18/12/2026 · research/within-source-tradeoff · 4922e206 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](role_quadsibling-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_quadsibling.py) · [CPU](../../../experiments/ext1_pair_replay/role_quadsibling_report.py) · [Dữ liệu](role_quadsibling.npz) · [Bảng](role_quadsibling.txt)

Giữ 130.988/131.072 lượt của [phép thử ghép](role_quadpath.md) có đủ bản vẽ thay thế cùng nguồn. Mọi photo và thứ hạng gốc được giữ nguyên. Cột cùng lớp dùng bản vẽ rút đều theo lớp ban đầu. Mỗi hàng cho tỷ lệ ghép đúng theo tổng hai điểm, hòa nửa. Các lượt có thể trùng. Chúng không đại diện cho toàn bộ truy vấn.

| Cách đọc sketch | Cùng nguồn % | Cùng lớp % | Tăng cùng nguồn so với trước MLP | ¼ khoảng cách ban đầu |
|---|---:|---:|---:|---:|
| Cosine trước MLP |87,909|94,533| |1,656|
| Cosine sau MLP |86,825|93,734|−1,084| |
| Cosine fixed-prefix trước MLP |89,253|95,282|+1,344| |
| log z trước MLP |90,451|96,281| |1,458|
| log z sau MLP |90,866|96,497|+0,415| |
| log z fixed-prefix trước MLP |91,352|96,570|+0,901| |

Cả bốn phép đổi đều không đạt ngưỡng đã ghi, kể cả khi xét riêng từng lần bỏ một lớp. Dừng hướng sửa cặp lỗi này. Kết quả chỉ mô tả ảnh hưởng của phép đọc khi giữ nguyên hai photo. Không suy ra mAP, tác động lên mọi truy vấn hoặc tính tổng quát từ các cặp đã chọn.
