# Giới hạn của việc bỏ tên và độ ổn định giữa các bản vẽ cùng nguồn

18/12/2026 · Ext‑1 phát triển · research/repeated-name-intervention tại e04f01ef40504c31c564b8cfdf6853175ac83488. CPU trên kết quả T4. [Kế hoạch](redraw_name-plan.md) · [Phân tích](../../../experiments/ext1_pair_replay/redraw_name_report.py) · [Bảng](redraw_name.txt) · [Hai lần bỏ từ](refine_pivotal.md) · [Đầu đọc z](refine_measure.md)

**Loại hướng bỏ một trong hai tọa độ lớn nhất khi đối chiếu với photo nguồn.** Tên w được chọn theo phần đóng góp của nó trong tích với photo mà sketch dựa vào. Gọi A là AP của z, B và C là AP sau khi trừ khỏi tất cả các tích của truy vấn đóng góp của tên thứ nhất và thứ hai, lần lượt. Giữ hệ số chuẩn hóa của mọi ảnh. Trong phép đo này biết trước cả ba AP và ảnh nguồn. Không có thông tin tương ứng khi suy luận. Từng điểm dưới đây có đơn vị trên thang mAP 0–100.

| Quyền lựa chọn dùng nhãn | Tăng mAP tối đa | CI95 |
|---|---:|---:|
| Giữ hoặc trừ w, quyết định chung theo w |0,023|[0,018, 0,067]|
| Chung cho mỗi lớp và w |0,056|[0,034, 0,084]|
| Chung cho mỗi nguồn và w |0,073|[0,044, 0,108]|
| Từng sketch, được trừ riêng w |0,109|[0,058, 0,174]|
| Từng sketch, được trừ riêng tên thứ hai |0,341|[0,174, 0,581]|
| Từng sketch, được lấy tốt nhất trong A, B, C |**0,448**|**[0,266, 0,694]**|

Giới hạn dòng cuối là trung bình $\max(0,B-A,C-A)$. Có 7,21% sketch tăng AP khi trừ w, tổng lợi quy về toàn tập là 0,109 điểm. Nếu trừ cho tất cả, các sketch còn lại gây giảm 24,125 điểm. Khi phải quyết định theo nhóm, chọn tổng chênh AP dương trong từng nhóm. Các cận chỉ đúng với các phép trừ cụ thể này, không áp dụng cho việc thay đổi cách CLIP mã hóa ảnh, đổi nhiều từ hoặc trừ một từ chọn theo quy tắc khác.

## Giữ ảnh nguồn và thay bản vẽ

Cân đều từng nguồn đủ điều kiện và từng cặp trong nguồn. So $D=A-B$ giữa hai bản vẽ. Nếu hướng so sánh là phía có A lớn hơn trừ phía còn lại, chênh trung bình của D và B cộng thành độ lệch tuyệt đối của A. Các cột sau là điểm AP, ngoại trừ số cặp, số nguồn và tỷ lệ đổi dấu. Đây là phân rã mô tả độ ổn định, không tạo thêm xếp hạng truy hồi.

| Điều kiện | Cặp | Nguồn | D đổi dấu | Độ lệch A | Phần B | Phần D |
|---|---:|---:|---:|---:|---:|---:|
| Mọi cặp |35.852|2.499|9,29%|19,18|19,81|−0,63|
| Cùng w |29.421|2.479|6,29%|17,30|19,48|−2,18|
| Cùng w và cùng từ đứng đầu của riêng sketch |11.245|2.097|5,37%|4,97|12,02|−7,06|
| Cả hai sketch đều đặt chính w đứng đầu |9.444|1.663|6,28%|2,58|13,45|−10,87|
| Cùng cả hai tên đóng góp mạnh nhất, đúng thứ tự |17.466|2.341|5,71%|13,47|16,57|−3,10|

Trong 9.444 cặp cùng đặt w đứng đầu, cột D có CI [−14,34, −7,56]. Nếu so theo phía có tỷ trọng w trong tích cao hơn, chênh D là −4,29 [−7,10, −1,65], trong khi chênh A là +0,36 [−0,24, 0,85]. Như vậy tỷ trọng trong tích và giá trị của việc giữ tên đối với AP có thể đi ngược nhau. Khi các từ khác đã đủ tốt, giữ w có thể chỉ tăng ít AP. AP cũng bị chặn ở 1. Chưa có bằng chứng đây là hiệu ứng nhân quả của độ tự tin hoặc đặc tính nét. Các nhóm được chọn bằng tín hiệu có liên hệ trực tiếp với A.

Mẫu bootstrap ghép 5.000 lần theo 25 lớp truy vấn, seed 42, gallery cố định. Với nhóm w xuất hiện ở nhiều lớp, tính lại cực trị trên từng mẫu bằng số lần xuất hiện của mỗi lớp. CI ở đây mô tả độ nhạy theo thành phần lớp trong tập phát triển.
