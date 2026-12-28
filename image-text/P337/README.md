# P337 · axis-permutation

Chỉ hậu kiểm. Tráo hệ số chiếu giữa các sketch, giữ từng vector DD. Chênh lệch mAP = ghép đúng trừ tráo. Khoảng tin cậy có điều kiện theo hoán vị đã khóa.

- Ext-1 permuted đạt 76.799, chênh -0.072 [-0.167, 0.041], giữ 98.0% ca mới vào top 32.
- Ext-1 mean đạt 76.821, chênh -0.094 [-0.189, 0.015], giữ 97.6% ca mới vào top 32.
- Ext-2 permuted đạt 72.222, chênh -0.072 [-0.244, 0.120], giữ 98.2% ca mới vào top 32.
- Ext-2 mean đạt 72.218, chênh -0.069 [-0.248, 0.139], giữ 98.8% ca mới vào top 32.



Sửa biến h bị dùng lại khi lưu metadata. Dùng fixed*.npz, không dùng value của 0.npz, 1.npz. Đã khôi phục hệ số từ đúng posterior. scale, perm trùng từng phần tử và toàn bộ chỉ số AP, hit giữ nguyên.

Ext-1 / Ext-2. Xem plan.md và các bảng CSV. Dữ liệu gốc lưu tại ket-qua/anh-anh/P337.
