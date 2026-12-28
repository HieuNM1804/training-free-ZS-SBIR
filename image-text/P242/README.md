# P242 · Có nên giữ nguyên xác suất tự đọc của CLS?

**Loại.** Pilot 1.000 và 840 sketch, 40 mỗi lớp và toàn gallery. AR xóa cạnh CLS tự đọc và giữ query nguyên gốc. Route xóa cạnh đó và dùng query cố định. Gate giữ khối lượng tự đọc, chỉ thay phân bố có điều kiện giữa 49 patch. Cả hai phía dùng cùng can thiệp và Dot 90. So Gate với Route và AR ở [paired.csv](paired.csv). Xem [ma trận 25 đối chứng](scores.csv).

| Cấu hình | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Native | 73,904 | 72,835 |
| AR | 76,208 | 73,534 |
| Fixed50 | 73,731 | 70,900 |
| Route | 76,633 | 72,941 |
| Gate | 75,207 | 72,666 |

Không có lợi ích ổn định từ việc tách khối lượng tự đọc. Khi kiểm tra độc lập, hoán vị gallery Ext‑2 thay 2 vị trí và kiểm tra tập con Ext‑1 thay 28 vị trí cộng dồn trên 26 phép đọc. AP và tập top 200 giữ nguyên. Sai số điểm trong dung sai, thứ hạng chưa bất biến tuyệt đối. Không dùng các hàng này để xác nhận độc lập. Không lưu đảo hạng từng cặp ở pilot này.
