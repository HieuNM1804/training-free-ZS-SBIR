# P1026 · Chênh AP theo hạng tên có riêng cho ảnh nguồn?

Đối chứng của [P1025](../P1025/README.md). Giữ sketch đích và thay từng bạn vẽ bằng trung bình trên toàn bộ bạn khác nguồn cùng lớp, có hạng tên chênh tối đa theo tỷ số 1,10 và giữ điều kiện gần hoặc xa với đích. Các bản vẽ có hạng tên trên 32. Mỗi đích phải có cả hai nhóm và được tính đều. Hậu kiểm trên AP đã chấm, không có phép trao đổi sketch lúc suy luận.

|Ext|Đại lượng|n|Nguồn|Lớp|Điểm AP [CI lớp 95%]|
|---|---|---:|---:|---:|---:|
| 1 | actual | 964 | 345 | 22 | 21.416 [16.803, 26.398] |
| 1 | matched | 964 | 345 | 22 | 21.452 [16.981, 26.723] |
| 1 | excess | 964 | 345 | 22 | -0.036 [-1.768, 1.291] |
| 1 | close | 964 | 345 | 22 | -2.213 [-3.574, -0.728] |
| 1 | far | 964 | 345 | 22 | -2.250 [-3.857, -0.906] |
| 2 | actual | 1490 | 459 | 17 | 19.127 [14.318, 26.565] |
| 2 | matched | 1490 | 459 | 17 | 19.299 [13.580, 27.243] |
| 2 | excess | 1490 | 459 | 17 | -0.172 [-2.713, 2.055] |
| 2 | close | 1490 | 459 | 17 | -2.248 [-3.879, -0.890] |
| 2 | far | 1490 | 459 | 17 | -2.420 [-4.623, -0.835] |

actual và matched là chênh lệch xa trừ gần của khoảng cách AP tuyệt đối với bạn cùng nguồn và khác nguồn. excess là hiệu hai đại lượng. close và far so cùng nguồn trừ khác nguồn trong từng nhóm. Không có bằng chứng phần tăng theo khoảng cách hạng là riêng cho cùng nguồn. Khoảng cách AP giữa các bản vẽ cùng nguồn nhỏ hơn khoảng hai điểm ở cả hai nhóm. Đây là liên hệ sau khi ghép, chưa cho biết đổi hạng tên có gây thay đổi AP hay không. Chênh lệch tuyệt đối log hạng khi thay bạn là 0,04789 / 0,04663. Bootstrap ghép cụm lớp 10.000 lượt seed 42. [Thiết kế](plan.md) · [Bảng](results.csv) · [Mã](report1026.py). Không chạy lại GPU.
