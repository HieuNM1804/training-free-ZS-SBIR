# P1028 · Khi hạng tên tốt hơn mà AP giảm

P376 đổi từ query cố định F49 (DD) sang tự nhiên N49 ở sketch, giữ photo F49. Sau khi chấm từ RGB, evaluator hoán đổi khối lượng a của tên đúng và phân bố có điều kiện r ở phần còn lại. Đo biên thay đổi trước và sau khi đổi thành phần kia, chia đều tương tác như [P403](../P403/README.md). Chỉ chẩn đoán. Đủ 14.179 / 12.694 sketch. Thống kê nhóm chỉ cho hạng tên hợp lệ.

|Nhóm|Ext-1|Ext-2|
|---|---:|---:|
|Hạng tốt hơn|5.480|6.107|
|Trong đó AP giảm|1.876|1.706|
|Tỷ lệ a tăng khi hạng tốt hơn và AP giảm|68,12% [60,97, 75,15]|88,34% [82,96, 92,18]|
|Đóng góp của a trong nhóm này|+0,514 [0,311, 0,758]|+0,550 [0,290, 0,928]|
|Đóng góp của r|−2,742|−6,205|
|Tổng Δ AP|−2,228|−5,655|

Nhóm phụ chọn bằng hạng và a cùng tăng trước khi xem AP có 4.538 / 5.488 sketch, AP bình quân tăng 3,519 / 3,113 điểm. Phép tách không xác định một nguyên nhân duy nhất cho từng truy vấn. Nhóm chính chọn sau khi biết AP giảm, nên không suy ra lợi ích của việc khóa r khi suy luận.

Hai T4 596,81 / 432,42 giây. Sai số AP N49 tối đa 2,04e-7 so P1014. Hạng khớp P376. Phép hoán đổi tính lại từ tích vô hướng, chênh lớn nhất với các hàng P403 là 0,023 / 0,345 điểm AP. Không khẳng định tái lập từng thứ hạng. [Kế hoạch](plan.md) · [Bảng](results.csv) · [Kiểm tra](checks.json). Chạy p1028.py và report1028.py. Bootstrap ghép lớp 10.000 lượt seed 42.
