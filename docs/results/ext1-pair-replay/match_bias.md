# Tách tác động của ghép điều kiện

[Kế hoạch](match_bias-plan.md) · [CPU](../../../experiments/ext1_pair_replay/match_bias_report.py) · [Dữ liệu](omission.npz) · [Kết quả](match_bias.txt)

Ext‑1 phát triển, cùng 3.784 sketch có cặp patch mang nét đạt cả hai ngưỡng. Khi so mọi cặp mang nét trong các sketch này, ưu tiên attention cao giảm chi phí lỗi mới 21,35 điểm. Chỉ khớp lượng sửa còn giảm 13,09. Chỉ khớp cosine với F thì tăng 0,90. Khớp cả hai tăng 1,31. Các cặp được chọn khác nhau giữa điều kiện dù giữ cùng sketch. Đây là hiệu ứng chọn mẫu theo góc. F chứa cả patch đang so nên cần kiểm tra vai trò riêng của phần tự đóng góp. Không suy ra nên đảo attention. Hai oracle tối đa sửa cũ và tối đa AP khác chỉ mục trên 7.618/14.179 sketch.
