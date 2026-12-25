# P184 · Cùng bộ ba có thể được sửa bằng bản vẽ khác cùng nguồn

Tính trên hai lần lấy mẫu theo tổn thất AP của Psham, chỉ xét ảnh đúng ngoài hạng 1.000. Bốn cách đọc là CLIP, NP, FP và Psham. Không mở rộng kết luận cho cả 353 hàng của P183. Chỉ sau chấm mới dùng nhóm và nhãn, giữ ảnh trùng và trường hợp hòa trong mẫu số.

|Tỷ lệ có trọng số|2.291 sketch AP thấp|Còn lại|Toàn bộ|
|---|---:|---:|---:|
|Cùng cặp sai nghiêm ngặt ở cả bốn|54,53%|44,13%|49,99%|
|Psham sửa cặp chung khi thay bản vẽ cùng nguồn|70,10%|51,77%|63,04%|
|Psham sửa khi thay bản vẽ cùng lớp khác nguồn|81,00%|59,61%|72,75%|

H1 trượt vì CI95 [47,63, 61,30] còn chứa 50. H2–H4 đạt. Chênh nhóm thấp trừ phần còn lại 10,39 điểm phần trăm [5,69, 15,02]. Chênh phục hồi khác nguồn trừ cùng nguồn ở nhóm thấp 10,90 [7,98, 14,32]. Hai tỷ lệ sửa chỉ so khi có bản vẽ khác cùng nguồn. Lựa chọn nhóm sau chấm có thể tạo hồi quy về trung bình. Chưa phân biệt được thiếu tín hiệu nhận diện đối tượng và mất khả năng khái quát ra lớp.

Ext‑1, tái lập 20,817 điểm tổn thất sâu trên 14.179 ID. Sai lệch AP tối đa 1,96e−7. Dùng group.py với các đoạn P183, chuyển group.npy vào cùng thư mục với audit.py trên Kaggle P166, chạy check.py với tổng P180. [Khóa](plan.md) · [Kết quả](decision.json) · [Xác minh](source.json)
