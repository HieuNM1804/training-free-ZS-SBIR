# Từ B1 đến W₀ trên Sketchy Ext‑1

[Đối chứng đầu đọc](role_b1channel.txt) · [Đổi danh sách](native_support.md) · [Kế hoạch cận](role_orderlimit-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_orderlimit_report.py) · [Kết quả](role_orderlimit.txt)

B1 dùng phân bố trên 601 tên để dựng một vector truy vấn, rồi so với vector ảnh CLIP. W₀ dùng hai phân bố softmax của CLIP và lấy tích vô hướng. Giữ cách đọc sketch của B1 rồi thay cách chấm ảnh thì mAP@all từ 68,803 lên 71,810. Đổi riêng sketch đạt 68,951. Đổi cả hai đạt 74,587. Tương tác +2,629 [0,286, 5,672]. Thay 601 tên bằng 32.875 từ của tokenizer, giữ cách chấm W₀, đạt 75,101. Hai danh sách có 355 từ chung.

## Phân nhóm mô tả bổ sung theo tên đầu sketch

| Tên đầu | Số sketch | B1 | W₀ | Chênh trong nhóm [CI95] | Đóng góp toàn tập |
|---|---:|---:|---:|---:|---:|
| Giống |10.495|73,427|78,033|+4,606 [1,770, 7,360]|+3,409|
| Khác |3.684|55,629|64,773|+9,144 [4,549, 14,244]|+2,376|

So cùng truy vấn, giữ nguyên 17.100 photo cả trùng, bootstrap 25 lớp ghép cặp 5.000 lần. Tên đầu trùng không bảo đảm tên đúng. Đây là phân rã quan sát, chưa tách được nguyên nhân bên trong CLIP.

## Cận khi giữ photo cố định

Cho biết AP thật để chọn thứ tự và dãy giá trị sketch trong bốn cách ghép B1 và W₀ cho từng truy vấn. Cận tăng trong mẫu là +3,363 trên B1 và +2,007 trên W₀. Nếu quyết định chỉ dựa vào cặp tên đầu, cận còn +2,361 và +1,086. Loại bốn lựa chọn này cho mục tiêu +4 B1. Chưa loại được toàn bộ bốn lựa chọn trên W₀ với mốc +1,5. Đây là cận có dùng nhãn sau đánh giá, không phải thuật toán. Khoảng tin cậy giữ nguyên quyết định khi lấy mẫu lại. Không suy rộng sang cách biểu diễn khác.
