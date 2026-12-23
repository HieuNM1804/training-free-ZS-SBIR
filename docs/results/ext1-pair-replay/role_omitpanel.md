# Mức tăng có phụ thuộc vào đúng tên lớp?

22/12/2026 · research/shared-token-competition · 4922e206 · Ext‑1 phát triển · 2 Tesla T4 · [Kế hoạch](role_omitpanel-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bomitpanel.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_omitpanel_report.py) · [Bảng](role_omitpanel.txt) · [B1, W₀](role_bomitpanel.npz) · [Z](role_nomitpanel.npz)

Từng lượt bỏ một nhóm xác định ngẫu nhiên trong 16 nhóm trước khi chấm điểm. Sau khi xếp hạng mới tra nhóm chứa tên lớp. Đối chứng là trung bình khi bỏ từng nhóm khác. Trung bình hai lần chia độc lập cùng 14.179 sketch và 17.100 photo. AP sắp trực tiếp sai khác tuyệt đối trung bình dưới 0,0008 điểm so với baseline gốc. Mức giảm khi bỏ nhóm chứa tên phụ thuộc cả những từ đi cùng, nhất là ray.

| Lớp | W₀ | Z | Z bỏ nhóm khác | Z bỏ nhóm có tên | Chênh giữa hai kiểu bỏ, seed 43 và 44 |
|---|---:|---:|---:|---:|---:|
| windmill |23,45|63,27|63,72|29,69|33,30 và 34,78|
| volcano |41,23|80,84|80,89|77,87|2,91 và 3,13|
| bell |34,64|60,05|60,14|42,05|22,42 và 13,77|
| ray |15,45|31,42|31,53|26,05|10,91 và 0,05|

Khi bỏ nhóm có tên, volcano còn cao hơn W₀ 36,65 điểm, windmill còn 6,23. Việc tên lớp đứng đầu sketch ít lần không đủ phân biệt hai trường hợp. Trên horse, B1 giảm 47,64 điểm so với đối chứng, W₀ giảm 18,16 và Z giảm 3,20. Trên harp, ba mức giảm tương ứng là 13,98, 25,17 và 37,32. Không có quan hệ đơn điệu giữa độ lớn từ điển và độ nhạy với tên. Không dùng nhãn trong thuật toán và không chọn cấu hình theo lớp.
