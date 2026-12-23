# Cùng thông điệp attention, khác cách ghép cặp patch

19 và 22/12/2026 · Chỉ Sketchy Ext‑1 phát triển · Kaggle T4 · CLIP ViT‑B/32 · `research/attention-displacement`, nền `4922e206`. [Kế hoạch](role_displace-plan.md) · [MVP](../../../experiments/ext1_pair_replay/role_displace.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_displace_ind.py) · [Chấm lại](../../../experiments/ext1_pair_replay/role_displace_report.py) · [Kết quả](role_displace.txt).

**Loại phương pháp ghép tối đa.** Khi chuyển attention từ phân bố đều sang phân bố fixed-prefix, ta có thể giải thích cùng một thay đổi vector bằng nhiều bảng dịch chuyển giữa các vị trí. Giả thuyết là ưu tiên giữ nguyên khối lượng tại chỗ và chỉ so phần attention chuyển đi sẽ lọc được thông tin không liên quan. Đối chứng độc lập cho mỗi vị trí đích đối chiếu với mọi vị trí gốc. Hai cách ghép cho cùng tổng vector sau khi trừ value trung bình, nhưng khác moment bậc hai. Cả hai đều bỏ qua phần value không đổi theo vị trí. R giữ cả phần này.

| Đầu đọc độc lập | mAP@all | P@100 | mAP@200 | Thắng nguồn (%) |
|---|---:|---:|---:|---:|
| [R](radial.md) |72,526|78,078|78,559|62,376|
| Ghép độc lập |71,543|77,948|78,345|61,809|
| Ghép tối đa |70,217|77,039|77,454|60,232|
| Chỉ giữ tổng trong mỗi cặp |70,473|77,266|77,662|60,460|
| Chỉ phần dư trong mỗi cặp |69,817|77,350|77,860|62,574|

So với R, ghép tối đa mất 2,309 điểm mAP@all, CI95 [−3,065, −1,483]. So với ghép độc lập, ghép tối đa mất 1,325 [−2,077, −0,558] và giảm tỷ lệ thắng ảnh nguồn ở cả 25 lớp. So với fixed-prefix zero-data 69,159, phương pháp chỉ tăng 1,058 [−0,413, 2,581]. Ghép độc lập hơn cách chỉ trừ trung bình D 0,656 [0,215, 1,102], nhưng vẫn kém R 0,983 [−1,717, −0,243]. Bằng chứng này bác bỏ ưu thế của quy tắc ghép tối đa trong phép thử đã khóa.

## Sau khi biết MVP thất bại, kiểm tra thông tin bị triệt tiêu

[Thiết kế lập trước phép tách](role_pairvariance-plan.md) · [Hai thành phần](../../../experiments/ext1_pair_replay/role_pairvariance.py) · [Chạy phần dư](../../../experiments/ext1_pair_replay/role_pairvariance_dev.py) · [Kiểm tra đại số](../../../experiments/ext1_pair_replay/check_role_pairvariance.py) · [Báo cáo](../../../experiments/ext1_pair_replay/role_pairvariance_report.py) · [Bảng](role_pairvariance.txt).

Với hai hướng x, y trong một cặp vị trí và r, s là chuẩn tương ứng, tách chính xác moment của ghép độc lập thành moment của tổng và phương sai trong cặp. Hạng đầu là $(x+y)(x+y)^T/(r+s)$. Phần còn lại là moment của các sai lệch quanh hướng trung bình có trọng số. Các sai lệch này cộng theo trọng số cho vector 0. Đẳng thức đúng trước bước căn có dấu và chuẩn hóa cuối. Tỷ phần trace trung bình của phương sai trong cặp là 50,80% phía photo và 43,26% phía sketch.

- Khi bỏ phần dư, kết quả giảm 1,069 điểm mAP@all [0,437, 1,715] và 0,683 mAP@200 [0,302, 1,050]. Hiệu cùng chiều ở 19/25 lớp. Giữ nguyên tổng attention chưa đủ để khôi phục hiệu quả của đối chứng này.
- Phần dư riêng so với phần tổng riêng tăng tỷ lệ thắng ảnh nguồn **2,114 điểm phần trăm** [1,387, 2,848] nhưng chênh mAP@all là −0,656 [−2,392, 1,030]. Khoảng mAP chứa 0. So với ghép độc lập đầy đủ, phần dư riêng còn thắng nguồn nhiều hơn 0,765 [0,317, 1,207] trong khi mất 1,726 mAP@all [0,617, 2,889]. Đây là chiều ngược nhau trên cùng tập truy vấn.
- Tỷ lệ thắng nguồn đo xác suất ảnh gốc đứng trước một ảnh nguồn khác cùng lớp. Kết quả củng cố [đối chứng hoán vị](role_crossindex.md) về sự khác nhau giữa nhận đúng cá thể và truy hồi theo lớp. Không xác định phần dư là hình dạng. Nó có thể chứa cả bố cục, phong cách vẽ và chi tiết đặc thù ảnh.

Không ghép kết quả hoặc tinh chỉnh lại. Mọi mAP dùng 14.179 truy vấn và 17.100 photo, giữ ảnh trùng. Khoảng 95% ghép theo 25 lớp truy vấn, 5.000 lần seed 42, gallery cố định. Hai cache value ngày 22/12 trùng SHA‑256 với lần chạy ban đầu. Sai số tương đối dựng lại moment trong các mẫu double kiểm tra dưới 1,8 × 10⁻¹⁵. Sai số tổng phần dư dưới 2,1 × 10⁻⁹, sai số so evaluator gốc trên các truy vấn đối chiếu dưới 2,4 × 10⁻⁷.

[Tệp ghép tối đa](role_displace.npz) · [Ghép độc lập](role_displace_ind.npz) · [Tổng](role_pairvariance.npz) · [Phần dư](role_pairvariance_dev.npz) · [Tái lập](role_address_replay.md)
