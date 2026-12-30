# P1024 · Giữ cùng ảnh nguồn và cùng hạng tên

Hậu kiểm toàn tập P1014 kết hợp hạng tên lưu ở P376 cột N49. Hạng 0 tách riêng cho trường hợp thiếu ánh xạ tên. Dùng nguồn P609 và nhãn sau khi đã chấm xong. Mỗi sketch có trọng số như nhau, so với mọi sketch khác cùng nguồn có đúng cùng hạng tên. Các khoảng chỉ để trình bày. Không suy luận từ nhãn hoặc sketch khác.

| Ext | Hạng | n | Điểm mất trên toàn bộ | Có đối tác | Lớp | Chênh AP tuyệt đối [CI 95%] |
|---|---|---:|---:|---:|---:|---:|
| 1 | 1 | 3671 | 1.655 | 3353 | 21 | 3.143 [2.021, 4.431] |
| 1 | 2-32 | 5547 | 4.408 | 1195 | 23 | 3.634 [2.506, 5.313] |
| 1 | 33+ | 3887 | 16.785 | 16 | 5 | 21.137 [1.740, 33.027] |
| 1 | absent | 1074 | 0.710 | 0 | 0 | — |
| 2 | 1 | 1723 | 0.042 | 1420 | 13 | 0.100 [0.032, 0.225] |
| 2 | 2-32 | 4890 | 2.497 | 1302 | 18 | 2.738 [1.367, 4.168] |
| 2 | 33+ | 4451 | 18.536 | 22 | 7 | 19.350 [4.208, 41.454] |
| 2 | absent | 1630 | 3.603 | 0 | 0 | — |

Nhóm hạng 33 trở đi tập trung phần lớn điểm mất nhưng có quá ít đối tác trùng hạng để diễn giải kết quả ghép. Hạng là chỉ số chẩn đoán. Không suy ra tác động nhân quả của việc đổi hạng. Bootstrap ghép lớp 10.000 lần seed 42. Chạy report1024.py trên tệp có mã băm trong inputs.json. [Đăng ký](plan.md) · [Bảng](results.csv).
