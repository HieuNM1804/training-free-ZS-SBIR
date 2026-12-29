# P661 · Ảnh dễ tăng điểm với nhiều sketch khác lớp

Lặp lại P657 và gán thay đổi AP cho từng ảnh sai. Dùng 2.656 sketch thuộc 83 lớp tách khỏi cả hai split để đo chênh log DD khi đổi riêng photo sang FP. Chỉ trừ trung bình lớp photo sau khi chấm để so hai nhóm trong lớp. Dùng trọng số nhỏ hơn giữa phần hại và phần lợi ở mỗi truy vấn.

Với top 200, chênh log giữa ảnh bị đẩy lên sai và ảnh được hạ đúng đạt 0,538 [0,386, 0,691] và 0,396 [0,230, 0,539]. Tương ứng chỉ 240/1.000 và 457/840 truy vấn có hai loại. Chênh so toàn gallery là −0,115 [−0,250, 0,032] và −0,173 [−0,319, −0,032]. Không qua điều kiện giải thích riêng phần đầu. Không áp dụng hệ số sửa điểm photo. [Bảng](results661.csv) và [kế hoạch](plan.md). Bootstrap lớp truy vấn, 10.000 lần, seed 42. Tái lập bằng report661.py.
