# Từ dự báo của sketch có gắn với lớp sai của Gram?

[Thiết kế](rival_direct-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/rival_direct.py) · [Bootstrap](rival_direct.txt) · [Đối chứng ảnh](photo_collision-plan.md) · [Mã](../../../experiments/ext1_pair_replay/photo_collision.py) · [Bảng](photo_collision.txt)

17/12/2026, Ext‑1 phát triển, `research/shared-token-gain`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, 2 Tesla T4. Phục hồi sau khi mất phiên, SHA256 hai bộ đặc trưng khớp bản ghi zero. Sai lệch chi phí theo lớp bằng 0, theo query dưới 1,36 × 10⁻¹⁴. Dùng toàn bộ 17.100 photo đúng thứ tự. Các khoảng 95% lấy mẫu lại 25 cụm lớp 5.000 lần, seed 42, giữ gallery cố định.

Ở 2.830 cặp bản vẽ cùng nguồn đã khóa, chênh trùng lớp theo chi phí Gram là 5,949 điểm phần trăm. Photo mang hai từ dự báo đóng góp 1,267, phần còn lại 4,681 [3,861, 5,687]. Với 537 cặp ghép AP tương ứng là 3,704, 0,645 và 3,059 [2,310, 3,862]. F còn 4,561 và 2,905. Bác bỏ giải thích chỉ do photo mang hai từ ấy. Không suy do hình dạng hay nền, không quy đổi ra tăng mAP.

Ở 35.852 cặp cùng nguồn, khi tráo vị trí trong từng nhóm lớp và từ đầu của photo, tỷ trọng trùng ảnh sai vượt kỳ vọng còn 6,79% [1,72, 32,83] so với chênh gốc. Với ảnh đúng là 52,04% [8,82, 76,43], chưa đạt điều kiện cận dưới vượt 50%. Phép tráo khác phép tách theo từ của sketch bên trên. Nhóm đơn không thể hoán đổi, không thể coi đây là tỷ lệ lỗi do ngôn ngữ gây ra.
