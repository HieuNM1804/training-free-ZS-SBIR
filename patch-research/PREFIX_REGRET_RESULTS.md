# Tách nhóm khôi phục điểm, tiêu chí tách chỉ đóng góp ít

[Giao thức 7d21ce13](PREFIX_REGRET_PROTOCOL.md) · [Mã 751f76e6](patchstudy/prefix_regret.py) · [Ext-1](patchstudy/prefix_regret_1.json) · [Ext-2](patchstudy/prefix_regret_2.json)

**Một byte sketch và một byte photo với bảng tra dùng chung đạt 82,09 / 76,44.** Khi chuyển từ địa chỉ trùng sang 256 nhóm theo chênh lệch điểm cặp, mAP tăng +3,65 [1,94, 5,71] và +4,38 [1,38, 8,78]. Tách theo từ đang thắng đã đạt gần như toàn bộ lợi ích. Dừng phát triển quy tắc chọn cột theo mức thu hồi nội bộ.

| Phương pháp | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| Một ID sketch, chưa nén photo | 83,42 | 76,95 |
| Hai ID, giữ nhóm ban đầu | 78,44 | 72,06 |
| Chia theo chênh lệch điểm cặp | 82,09 | 76,44 |
| Chỉ tách theo từ đang thắng | 82,05 | 76,40 |
| Chia đôi nhóm lớn nhất ở trung vị | 81,95 | 76,24 |
| Chia theo mức giảm sai số bình phương tại trung bình | 81,92 | 76,35 |
| Tráo vị trí ảnh giữa các nhóm con | 78,63 | 73,44 |

So với FP chênh +12,93 [9,41, 16,75] và +11,75 [7,18, 16,47]. So với tách theo từ đang thắng, chênh +0,03 [−0,11, 0,17] và +0,05 [−0,36, 0,57] dù 63 / 101 bước dùng cột khác. So với tách theo trung vị, chênh +0,14 [0,03, 0,24] và +0,21 [−0,35, 0,93]. Các khoảng ghép theo lớp 95% chưa hiệu chỉnh nhiều phép so. Lớp window ở Ext-2 tăng từ 39,69 lên 81,23, tách theo trung vị đạt 81,96.

Tỷ lệ cặp bị gộp từ 3,09% / 4,09% xuống 0,59% / 0,53%. Tráo ngẫu nhiên giữ chính xác tỷ lệ gộp đó nhưng giảm 3,45 / 3,01 điểm so với cách tách đang xét. Kích thước nhóm chưa đủ giải thích mức phục hồi. Tiện ích theo cặp cộng qua mọi cột giữ 99,75% / 99,72% tổng gốc. Đại lượng này là chênh có trọng số, không phải phần trăm cặp xếp đúng. Cách giảm sai số bình phương giữ 99,75% / 99,73%. Vét cạn 1.024 cách chia 10 ảnh đầu qua cả 256 cột cho sai số tối đa dưới 10⁻¹⁵.

Nhánh research/sketch-prefix-regret, chuẩn bị [như lần trước](TIED_ADDRESS_RESULTS.md), chạy prefix_regret.py trên A100-SXM4-40GB qua training-free.ipynb. Thứ tự hòa seed 42–46, mAP biến thiên 82,07–82,10 và 76,34–76,55. Bootstrap ghép theo lớp 10.000 lượt seed 42 trên trung bình năm hoán vị. Tên trường unlike trong index lưu tỷ lệ ảnh khớp lớp đa số, không phải tỷ lệ sai. by_class chứa số sketch rồi AP của cách theo cặp, FP, một ID sketch, không tách, theo trung vị, từ thắng, sai số bình phương và tráo. Chi phí một byte chưa tính hai bảng dùng chung và các vector từ. Cần tính riêng chi phí đóng gói và lập chỉ mục. Chưa dùng TU-Berlin.
