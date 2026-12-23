# Loại hướng dùng đáp ứng của patch theo một từ

18/12/2026 · research/word-conditional-patch-response · Ext‑1 phát triển · [Kế hoạch](role_tilt-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_tilt.py) · [Dữ liệu](role_tilt.npz) · [Bảng](role_tilt.txt)

Với u là hướng của thông điệp patch và b tỉ lệ với độ dài, đặt C = Cov_b(u). Hướng Ct cho biết thay đổi bậc một của trung bình hướng patch khi nghiêng phân phối theo từ t. Tính đại số trực tiếp. Từ w có z lớn nhất ở sketch. Chỉ xét cặp mà w đóng góp quá nửa cả hai điểm. Giữ nguyên xếp hạng z khi chọn lỗi.

| Xác suất chọn đúng, % | w | Hoán vị từ | Trung bình patch |
|---|---:|---:|---:|
| Nguồn thật so với nguồn khác cùng lớp |57,20|54,00|58,69|
| Cùng w chi phối cả bốn điểm và đứng đầu cả hai sketch |54,43|52,63|55,78|
| Biên hai phía |69,02|57,13|67,03|
| Đảo hạng tính theo chi phí AP |51,81|52,50|48,45|

Thắng hoán vị +11,89 [5,89, 17,63] điểm phần trăm ở biên. Trên toàn bộ đảo hạng thỏa điều kiện, chênh −0,68 [−11,43, 11,61]. Nhóm này chiếm 2,61% [1,36, 4,34] mất AP. Không suy ra cận trên khi đổi thứ tự từ tỷ lệ này. Không triển khai MVP. Hoán vị chỉ một lần, bootstrap ghép 25 lớp 5.000 lượt seed 42.

Hai lượt đầu dừng trước khi ghi kết quả do đảo trục ảnh và đặc trưng rồi thiếu bộ nhớ khi kiểm tra số hữu hạn. Đã sửa trục, kiểm tra tích riêng lẻ, kiểm tra theo lô nhỏ. Lượt cuối kiểm tra thêm tổng trọng số đảo hạng bằng tính trực tiếp trên bốn truy vấn. Mọi photo trùng giữ nguyên.
