# Khi nhận ra đúng tên yếu vẫn chưa đủ để sửa thứ hạng

`research/adjacent-attention-order` trên `4922e206`. Sketchy Ext‑1 phát triển, hai T4, 14.179 sketch và 17.100 photo. Mỗi hệ dùng một bộ từ, giữ nguyên mỗi hàng ảnh. [Thiết kế](role_localiso-plan.md) · [Kết quả](role_localiso.txt) · [Mã](../../../experiments/ext1_pair_replay/role_blocaliso.py)

| Hệ | Gốc | Chiếu toàn cục | Chiếu cục bộ | Hoán vị tín hiệu | Hiệu cục bộ và CI 95% |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|70,135|68,932|67,980|+0,130 [0,016, 0,244]|
| Z |75,101|68,051|75,162|75,066|+0,061 [0,027, 0,097]|

Loại theo ngưỡng đã đăng ký. Nếu biết AP thật và chỉ nhận các thay đổi có lợi của phép chiếu cục bộ, cận tăng trong mẫu vẫn chỉ +0,340 và +0,138. Phép chiếu chỉ chuyển 1,21% và 0,69% khối lượng. Hoán vị chuyển nhiều hơn nên chưa tách riêng ảnh hưởng danh tính. Không dùng cận để truy hồi.

[Đổi câu](role_weaktxt.txt) không vượt đối chứng một cách ổn định. [Đo CLS](role_weakcls.txt) trên 1.819 sketch Z có tên đúng ở hạng 11–32 cho thấy phần tăng logit qua attention cuối thắng hai tên kề trong 79,00% và 78,72% so sánh, nhưng chỉ đứng đầu trong 22 tên ở 13,03%. Mức tăng logit chứa tác động chuẩn hóa. Mẫu đã điều kiện hóa theo hạng cuối nên không thể quy lỗi trực tiếp cho MLP.
