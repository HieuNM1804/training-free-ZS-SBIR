# Khi nào CLIP phân biệt lớp tốt hơn nhưng nhận nhầm vật thể?

Sketchy Ext‑1 dùng để phát triển. 14.179 sketch, 17.100 photo còn đủ bản trùng. Mọi trích xuất ở đây dùng OpenAI CLIP ViT‑B/32 đóng băng, không ảnh seen. m dùng cùng bản đồ attention trung bình cho 12 head và a là fixed-prefix nguyên bản, mỗi head có bản đồ riêng. Đổi cả hai miền, giữ nguyên 49 value mỗi head, projection và evaluator. 5.000 bootstrap ghép cặp theo 25 lớp. Các khoảng chưa điều chỉnh cho nhiều giả thuyết.

| Chỉ số | m | a | a trừ m và khoảng 95% |
|---|---:|---:|---:|
| [mAP theo lớp](route_rank.txt) |68,060|69,159|+1,099 [0,218, 1,959]|
| [Ảnh nguồn trong top 10, %](route_race.txt) |4,189|3,759|−0,430 [−0,750, −0,109]|
| [Ghép đúng hai nguồn cùng lớp, %](assignment.txt) |71,540|71,136|−0,404 [−0,739, −0,085]|

## Diễn giải

1. [Phép đo ghép nguồn](route_site.txt) cho thấy từ m sang a năng lượng chung của hướng lớp tăng 0,01598 và phần lệch giảm 0,00146. Từ đọc đều sang a, năng lượng chung tăng 0,22196 còn khoảng của thay đổi phần lệch chứa 0. Đánh đồng giảm tỷ lệ lệch với giảm sai khác tuyệt đối sẽ bỏ qua tác dụng của mẫu số.
2. Ảnh nguồn bị thêm 7,61 ảnh cùng lớp vượt lên và có ít hơn 62,45 ảnh khác lớp xếp trên. Khi ghép hai sketch với hai nguồn theo tổng cosine, mọi thiên lệch cộng riêng từng ảnh đều triệt tiêu. Độ chính xác ghép vẫn giảm. Một hình phạt chung cho mỗi photo thiếu cơ sở theo [đối chứng phân vai ảnh](route_cost.txt).
3. [Tách biên theo hướng](arc.txt) cho thấy phần tương tác dương tập trung ở hai thành phần tiếp tuyến. [Cận lạc quan](cap.txt) cho mọi quy tắc chỉ bỏ một phần co hướng ở cả hai miền là **69,449 mAP** trên vector đã lưu. [Phần ngoài hai hướng đọc](offdiag.txt) cũng không đủ mạnh để thay thế. Các phép này có dùng nhãn khi phân tích.

## Quyết định

Chưa có MVP qua 71,39. [MVP chuyển attention đến lần chạm nét đầu](firsthit.txt) đã bị loại ở 69,130. Không kết luận nguyên nhân duy nhất là texture hay vị trí. [Chi tiết và giới hạn từng phép thử](mlp-paths.md). Chạy `python -X utf8 -m experiments.ext1_pair_replay.verify` ở gốc worktree để dựng lại báo cáo CPU từ kết quả lưu sẵn.
