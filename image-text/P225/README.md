# P225 · Một ưu tiên photo cố định không giải thích hết thay đổi biên

Đối chiếu Best202 với ProfileP trên 14.179 sketch, 2.500 ảnh nguồn và 25 lớp Ext-1. Thử giải thích điểm mới bằng a(q) lần điểm cũ, cộng b(q) lần một hàm chỉ của photo và một hằng tùy sketch. Hai hệ số dương. Hai biên đo trên mỗi bản vẽ là chênh trung bình cùng lớp với khác lớp và chênh ảnh nguồn với các ảnh cùng lớp còn lại. Mô hình đúng buộc hướng đổi sau khi trừ bội dương của điểm cũ phải tương thích giữa các bản vẽ cùng nguồn. Dùng cận [P212](../P212/README.md), dung sai mỗi tọa độ 1e−5.

| Đại lượng | Cận dưới [CI95], % | Lớp vượt 5% | Quyết định |
|---|---:|---:|---|
| Số sketch |7,05 [5,75 đến 8,48]|17|Đạt|
| Lượt ảnh sai tăng ròng trước nguồn, chỉ tính tăng |0,76 [0,24 đến 1,33]|0|Trượt|
| Tín dụng AP tăng dương của ảnh đúng khác |4,19 [2,97 đến 5,38]|5|Trượt|

Ít nhất 1.000 lượt phải vi phạm. Nếu cho phép b đổi dấu, cận chỉ còn 8 lượt. Nếu cố định a bằng một, riêng dấu của biên ảnh nguồn cho cận 1.996. Mỗi cận tối ưu riêng. Đây là kiểm tra mô hình điểm thô. Không suy ra tỷ lệ mAP do cơ chế này tạo ra. Không đủ chứng cứ rằng phần tăng điểm cần đặc điểm riêng của nét vẽ.

Cả hai đối chứng NativeQOff → CLIP và Center → Best202 đều cho cận 0 với a, b dương. Ở đối chứng đầu, tám lớp không có tín dụng AP tăng dương. Lần kiểm đầu dừng vì đòi mẫu số dương cho từng lớp. Đã giữ các lớp trong bootstrap, ghi tỷ lệ lớp đó là null và kiểm tra tổng mỗi mẫu dương. Không có lớp rỗng ở phép thử chính. Bootstrap ghép lớp 10.000 lần, seed 42. Chạy check.py từ thư mục chứa ket-qua với P207, P208 và P209. [Khóa](plan.md) · [Số liệu](decision.json).
