# Bản vẽ khác cùng nguồn lặp lỗi nhiều hơn bản khác nguồn cùng lớp

18/12/2026 · research/depiction-order-substitution tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](role_peer-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_peer.py) · [Tổng theo lớp](role_peer.npz) · [CPU](../../../experiments/ext1_pair_replay/role_peer_report.py) · [Kết quả và từng lớp](role_peer.txt)

**Đổi sang bản vẽ khác nguồn cùng lớp sửa được nhiều hơn khoảng 10 điểm phần trăm chi phí lỗi đã chọn. Chênh cùng chiều ở 25/25 lớp.** Đây là phép đo sau khi giữ nguyên cặp photo đúng và sai. Nguồn ảnh gắn với một phần lỗi lặp qua bản vẽ. Đồng thời đa số lỗi không lặp ở bản khác cùng nguồn. Quan sát này chưa tách được ảnh hưởng của phối cảnh, nét bị bỏ, người vẽ và cách CLIP mã hóa.

## Đối chứng

Giữ các cặp phân tích mà ảnh đúng không trùng chỉ mục nguồn, sketch có bản vẽ khác cùng nguồn. Nhóm kéo dài yêu cầu ảnh sai đứng trên ảnh đúng ở [cả bốn hoán đổi đầu đọc cuối](route_xor.md). Nhóm chỉ ảnh nguồn sửa là phần trong đó [cả hai câu trên sketch vẫn sai nhưng dùng ảnh nguồn qua cả hai câu đều đúng](role_exchange.md). Tính phần chi phí lỗi gốc của mỗi nhóm sẽ xếp đúng thứ tự khi thay truy vấn. Chỉ dùng so sánh này trong phân tích, không có bước thay truy vấn ở thuật toán z.

| Nhóm | Cùng nguồn | Khác nguồn cùng lớp | Cùng trừ khác và CI95 | Ảnh thật khác nguồn cùng lớp | Bản vẽ lớp khác |
|---|---:|---:|---:|---:|---:|
| Kéo dài |69,21%|79,30%|−10,09 [−13,05, −7,61]|94,42%|48,55%|
| Chỉ ảnh nguồn sửa |71,69%|81,69%|−10,00 [−12,89, −7,70]|97,82%|50,61%|
| Cả ảnh nguồn lẫn đổi câu vẫn sai |21,98%|37,86%|−15,88 [−25,08, −6,51]|48,51%|51,55%|
| Lỗi khác |75,21%|82,47%|−7,26 [−9,36, −5,44]|95,18%|51,57%|

Trên toàn bộ mẫu số 14.179 sketch, chênh ở hàng đầu quy theo chi phí AP gốc là 1,265 [0,882, 1,694] điểm. Với hàng hai là 0,938 [0,670, 1,223]. Các nhóm chồng nhau, không cộng. Tỷ lệ ở ảnh thật thay thế không mặc định là mốc 100% hay thước đo cho một thuật toán dùng mỗi sketch. Khoảng trống giữa ảnh thật và bản vẽ thay thế còn chứa khác biệt về thông tin ảnh.

Với từng query lấy hai lượt 1.024 cặp đảo theo chi phí, seed 42 và 43. Mỗi cặp lấy kỳ vọng trên mọi bản vẽ khác cùng nguồn. Đối chứng cân đều 98 hoặc 99 nguồn cùng lớp còn lại rồi cân đều bản vẽ theo từng nguồn. Loại nguồn của p khỏi việc làm truy vấn thay thế. Mọi photo vẫn có mặt khi tính hạng. Với lớp ngoài, chọn ngẫu nhiên một trong 24 lớp rồi chọn đều nguồn và bản vẽ. Sai số của khối lượng và phần sửa được cùng nguồn ở hai nhóm chính so với tổng chính xác nhỏ hơn 0,0052 điểm cho từng seed. Bootstrap lớp truy vấn 5.000 lượt seed 42, giữ nguyên gallery.

[Phép đo tiếp theo](redraw_span.md) dùng một ảnh để dự báo hướng biến thiên giữa những bản vẽ còn lại. Thiết kế không đưa bản vẽ đang đo vào cặp đích.
