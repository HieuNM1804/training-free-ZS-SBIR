# P1011 · Nếu giải quyết hoàn hảo mọi cặp sát điểm thì sao?

Chẩn đoán có nhãn trên 1.000 / 840 truy vấn P930, đủ gallery. Giữ thứ tự cặp khi |log S₁ − log S₂| > 0,05 và điểm float dùng để xếp hạng khác nhau. Cho phép hoán vị mọi cặp còn lại để đạt AP cao nhất có thể. Đây là cận trên dùng nhãn, không phải kết quả phương pháp.

| Mốc | AP mẫu | Cận trên | Tăng tối đa [CI 95%] |
|---|---:|---:|---:|
| P376 Ext-1 | 76,238 | 76,846 | 0,607 [0,502, 0,725] |
| P376 Ext-2 | 74,810 | 75,849 | 1,039 [0,738, 1,376] |
| DD Ext-1 | 76,423 | 77,007 | 0,584 [0,471, 0,717] |
| DD Ext-2 | 74,508 | 75,526 | 1,018 [0,741, 1,328] |

Sắp ảnh đúng và sai riêng theo điểm giảm. Với ảnh đúng thứ i, hạng sớm nhất aᵢ bằng i cộng số ảnh sai bắt buộc đứng trước, hạng muộn nhất dᵢ bằng i cộng số ảnh sai có thể đứng trước. Cả hai dãy tăng chặt. Với mỗi số hit h khả thi từ số dᵢ ≤ K đến số aᵢ ≤ K, lấy h hit đầu ở hạng sớm nhất và các hit còn lại ở hạng muộn nhất. Thứ tự đó hợp lệ vì aᵢ ≤ dᵢ và mọi giới hạn theo điểm đều đơn điệu. Tối đa hóa tổng i/aᵢ chia h, lấy 0 khi h=0. P376 Ext-2 nếu cấm mất hit thì cận là 75,710. Chỉ 2/39 truy vấn không hit có thể vào top 200.

[Đăng ký](plan.md) · [Bảng](effects1011.csv). Chạy p1011.py sau P931b, report1011.py, verify1011.py. T4 24,66 / 15,24 giây. Sai số AP gốc dưới 1,7e-7. Kiểm 2.240 bài toán nhỏ, bootstrap ghép cụm lớp 10.000 seed 42. Không suy ra giới hạn của phép đổi biểu diễn có thể đảo cặp xa.
