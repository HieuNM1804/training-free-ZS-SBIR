# Đổi thứ tự hai tên theo sự đồng thuận giữa head ở cùng vị trí

23/12/2026 · `research/signed-spatial-evidence` trên `4922e206` · Sketchy Ext‑1 phát triển · [Kế hoạch](role_signmap-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bsignmap.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nsignmap.py) · [B1](role_bsignmap.npz) · [Z](role_nsignmap.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_signmap_report.py) · [Số liệu](role_signmap.txt)

| Hệ | Gốc | Cùng vị trí | Hoán vị | Chỉ attention với tổng đóng góp của head | Cận biết nhãn |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|68,773|66,236|68,870|69,919|
| Z |75,101|75,099|74,784|75,117|75,311|

Loại. Cận trên khi được chọn một trong hai thứ tự cho mỗi sketch chỉ tăng +1,116 [0,730 đến 1,601] và +0,210 [0,161 đến 0,271]. Cùng vị trí hơn phép hoán vị cố định, nhưng so với chỉ attention thì hiệu −0,097 [−0,198 đến +0,010] và −0,019 [−0,037 đến −0,003]. Tỷ lệ đảo khác nhau, nên chênh so với hoán vị riêng lẻ chưa cô lập tác dụng của vị trí. Một hoán vị cố định trong từng nhóm bán kính làm 80,44% địa chỉ thay đổi. Kiểm tra tổng trực tiếp, đối dấu, hoán vị chung và tổng theo head đều sai khác dưới 3×10⁻¹⁶. Hai T4, CLIP B/32, đủ 14.179 sketch và 17.100 photo với ảnh trùng, bootstrap 25 lớp 5.000 lần seed 42. Cận không áp dụng cho thay đổi toàn bộ phân bố.
