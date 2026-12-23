# Vì sao loại riêng trục CLS có thể đảo chiều kết luận

18/12/2026 · Sketchy Ext‑1 phát triển · [Thiết kế](role_null-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_null.py) · [Dữ liệu](role_null.npz) · [Bảng](role_null.txt) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/check_role_null.py)

Ở các lỗi kéo dài qua bốn cách đọc, xét chênh tỷ lệ xếp đúng giữa bản j cùng nguồn và bản q mắc lỗi, tính theo chi phí AP gốc. Dùng đúng hai mẫu 1.024 của [đối chứng](role_peer.md). Ký hiệu u = qᵀg, t = Rq và v = Rg − ut. Khi R có chuẩn Frobenius 1, năng lượng toàn phần là 512‖v‖² + 512u²‖t‖² + 1024u⟨v,t⟩.

| Đo trên lỗi đã chọn | Chênh j trừ q hoặc đóng góp (điểm phần trăm) | CI95 |
|---|---:|---:|
| Toàn phần |+19,61|13,89 đến 26,47|
| Loại hướng CLS |−10,67|−13,64 đến −8,25|
| Loại hướng CLS rồi chia cho độ dài bình phương còn lại |−6,91|−9,70 đến −4,56|
| Đóng góp của phần bình phương |+5,50|4,26 đến 7,13|
| Đóng góp của tích chéo |+24,78|19,66 đến 30,85|

Lấy trung bình hai thứ tự khôi phục cho thấy phần chéo trội hơn phần bình phương ở 25/25 lớp, chênh +19,29 [15,20, 24,18]. Ở nhóm con chỉ ảnh nguồn sửa được dưới cả hai prompt, đóng góp lần lượt +27,12 và +6,32. Hiệu ứng độ dài chỉ giải thích một phần. Chênh có thể phản ánh điều kiện chọn lỗi của chính q. [Kiểm tra hai phía](role_boundary.md) xét cả những cặp đang đúng.

Bootstrap ghép 5.000 lần theo 25 lớp, seed 42. Lần đầu dừng do ghép sai chiều tensor, đã sửa và kiểm tra kích thước trước khi chạy lại cùng mẫu. Sai số đồng nhất thức tối đa 2,42 × 10⁻¹³. Chênh tái lập so float32 dưới 0,000034 điểm phần trăm. Đối chứng CPU kiểm tra trực tiếp 580 cặp và 499.500 thứ tự dương với mô hình đẳng hướng. Phép kiểm này không cho mức tăng mAP.
