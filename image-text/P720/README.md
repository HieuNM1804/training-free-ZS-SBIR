# P720–722 · Khi nào mô tả riêng từng tên có ích?

**Kết luận.** Trong 22 cặp lớp và tập dữ liệu, 13 trường hợp vượt cả câu mặc định và mô tả cũ khi sửa từng tên riêng lẻ. Chưa có cải thiện mAP đáng tin cậy khi dùng cùng lúc. Đây là chẩn đoán có chọn câu bằng nhãn phát triển. Kết quả không đủ điều kiện công nhận mục tiêu zero-shot.

## Cách đo

[Thiết kế](plan.md) · [Các câu](prompts.json) · [Tìm câu](search.csv) · [Hai bộ đã khóa](freeze.json) · [Kết quả chung](result.csv) · [Từng câu đã chọn](isolated.csv) · [Phản ứng của CLIP](reactions.csv).

1. Lấy hợp 19 tên khớp nguyên văn bị giảm AP ở ít nhất một tập trong P717. Trên 1.000 và 840 truy vấn P717, thử 5 kiểu mô tả gồm câu dài cũ, một bộ phận, quan hệ không gian, đưa tên về cuối và nêu nhóm vật thể. Thay một tên mỗi lần ở sketch, photo hoặc hai bên. Giữ 600 tên khác ở dạng mặc định. Tổng cộng 285 phép thay và một mốc gốc. Xem [mã chọn câu](freeze.py).
2. Khóa hai bộ dùng chung giữa hai tập. `own` chọn theo AP lớp, `global` theo trung bình thay đổi mAP hai tập, đều cho phép giữ câu ngắn. Lựa chọn cố định cho mọi truy vấn. CLIP B/32 cố định, dot qua 601 tên, β=90, sketch query tự nhiên 49 patch, photo DD. Không trộn từ điển, TTA hay đổi thứ hạng sau chấm.
3. [Tách nguồn](fresh.py) theo cả hai tập của P717, kiểm tra trùng byte và chọn một sketch mỗi nguồn mới. Kiểm tra 1.558 và 1.283 sketch, giữ 17.100 và 12.552 photo. Đây vẫn là hai tập phát triển, có lớp và nguồn chung giữa Ext‑1 và Ext‑2. Tập kiểm tra dùng lại gallery lúc chọn câu. Cột `check` là trung bình trên truy vấn. Bootstrap theo cụm lớp 10.000 lần, seed 42. Khoảng từng lớp trong `isolated.csv` lấy mẫu theo nguồn, cố định gallery và chưa hiệu chỉnh nhiều so sánh.

|Bộ câu|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|Mặc định|75,299|68,870|
|Mô tả cũ cho 601 tên|74,661|66,083|
|Ưu tiên lớp|75,388|68,677|
|Ưu tiên toàn tập|75,985|69,198|

Bộ ưu tiên toàn tập tăng 0,686 [−0,276, 1,696] và 0,328 [−1,216, 1,616]. Các lớp thuộc 19 tên đổi +0,234 và −0,866. Phần còn lại đổi +1,230 và +0,967. Xem [phân nhóm](subsets.csv). Cả 5 kiểu áp dụng đồng loạt hai phía cho 19 tên đều giảm ở hai tập. Đưa tên về cuối làm mất 4,99 và 4,90 điểm.

## P722–723 · Tách nội dung câu khỏi vị trí và độ dài

**Đàn hạc.** Chỉ đổi photo thành `a photo of the harp, a stringed musical instrument.` nâng AP từ 82,74 lên 87,92 trên 68 nguồn, trong khi mô tả dài cũ ở cả hai phía đạt 78,17. Cả 68 sketch tăng. Trong toàn gallery, số photo đúng chọn harp làm top 1 tăng 398 → 504, số photo sai chọn harp giảm 51 → 2. Dot trung bình với ảnh đúng tăng 0,205 → 0,272, với 200 ảnh sai đứng đầu ban đầu giảm 0,032 → 0,009. Tỷ lệ cặp đúng–sai bị đảo hạng trong toàn gallery giảm 2,20% → 1,62%. Câu sketch giữ nguyên. [Đo cạnh tranh](competition.csv).

**Bướm.** Đổi riêng sketch thành `a drawing of four wings around a thin body, butterfly.` nâng AP từ 71,68 lên 75,21. Khi giữ vị trí tên và độ dài 14 token, cụm chung `a familiar object with visible features` đạt 78,98 còn `four wheels around a rigid frame` đạt 58,04. Nội dung sai có thể gây hại. Cụm đúng chưa vượt đối chứng chung nên chưa đủ bằng chứng CLIP dựa vào cấu trúc. Câu chung làm AP của các lớp còn lại giảm trung bình 0,217 điểm.

**Đối chứng hậu kiểm.** [P723](controls.csv) dùng lại nguồn P721, không chọn lại bộ câu. Với đàn hạc, cụm chung đạt 80,72, `a wind musical instrument` đạt 84,68, `a musical instrument` đạt 86,88 và `a stringed instrument` đạt 88,17. Số token của ba câu đầu lần lượt là 13, 13, 12 so với 14 của câu khóa. [Thay đổi top 1](same_top1.csv) giải thích bằng phân nhóm sau khi chấm, không can thiệp vào đầu ra. Với bộ global, nhóm sketch giữ top 1 đóng góp +0,642 điểm trên Ext‑1 và −0,074 trên Ext‑2.

## Tái lập

Dùng cache P630 và P717, `build.py`, `send.py`, `transfer.py abd630 fresh launch` rồi `fetch` thay `launch` khi xong. Làm tương tự cho `p720`. Chạy `freeze.py`, `make.py`, chuyển `p721` rồi `p722`. Chạy `mk723.py` rồi chuyển `p723`. Các báo cáo chạy cục bộ bằng `report.py`, `check_sources.py`, `competition.py`, `post.py`, `report722.py`, `report723.py`. Cần thư mục làm việc của P720 và đường dẫn tới bridge. Không đưa nhãn hay ID nguồn vào mô hình.
