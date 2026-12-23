# Danh từ từ một phần của sketch làm giảm độ chính xác khi đọc phần còn lại

Mã hóa 361.201 câu hai danh từ bằng frozen CLIP ViT-B/32 trên bốn GPU Kaggle L4. Việc duyệt lại đủ 601 câu đơn phát hiện cách nối token riêng lẻ làm lệch 14 tên kết thúc bằng ngoặc. Mã xử lý dấu câu đã sửa trước khi tạo bảng chính thức. Cosine thấp nhất với embedding 601 câu gốc đạt 0,9999977. Các lượt đọc ảnh gốc, ảnh lật và phần patch rời nhau dùng seed 42. Đã chấm đủ 14.179 / 12.694 sketch với gallery 17.100 / 12.552 ảnh.

| Cách đọc sketch | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic, toàn sketch, câu một danh từ | 75,34 / 77,10 | 72,67 / 71,10 |
| Toàn sketch, chỉ dùng thành phần cộng tính của câu hai tên | 75,42 / 77,17 | 72,62 / 70,99 |
| Hai phần riêng, mỗi phần dùng câu một danh từ | 57,32 / 57,07 | 55,73 / 53,78 |
| Hai phần riêng, thành phần cộng tính của câu hai tên | 57,35 / 56,99 | 56,45 / 54,34 |
| Danh từ do phần đối diện đề cử, câu hai tên đầy đủ | 51,10 / 50,19 | 51,04 / 48,13 |
| Tráo ngữ cảnh bằng cùng một hoán vị từ điển | 55,99 / 55,23 | 54,78 / 52,45 |
| Dùng ngữ cảnh thật và bỏ tương tác khi hai tên trùng | 55,22 / 54,76 | 53,88 / 51,34 |
| Ngữ cảnh do chính phần đang đọc đề cử | 36,49 / 32,53 | 36,79 / 34,32 |
| Toàn sketch tự đề cử ngữ cảnh cho chính nó | 39,38 / 34,06 | 37,48 / 35,67 |

Trong bảng câu đã bỏ ưu thế thứ tự, phần tương tác giữa hai tên chiếm 4,78% năng lượng sau trừ trung bình. Dùng ngữ cảnh thật ở nửa đối diện làm mAP thấp hơn đối chứng cộng tính 6,25 [4,45, 8,03] và 5,41 [2,14, 8,99] điểm. Hai nửa sketch đề cử cùng danh từ chỉ trong 9,95% và 11,36% lượt. Phép tráo tương tác riêng và phép tráo cả từ cho cùng posterior với sai số tối đa 0,0000014. Với cùng chỉ mục 128 nhóm, mức 80,76 / 75,74 mAP xuất hiện khi đọc **toàn bộ sketch và giữ phần cộng tính**. Phép đề cử ngữ cảnh từ nửa đối diện trên cùng chỉ mục chỉ đạt 56,08 / 51,62. Tách patch làm mất bằng chứng về hình dạng toàn thể; phần tương tác của hai danh từ cũng làm giảm mAP so với cách đọc dùng cùng các patch. Đây là hai đối chứng riêng. Dừng hướng này ở Sketchy.

[Cơ chế và công trình tham khảo](protocol.md) · [Ext-1](ctx-score-sketchy_1.json) · [Ext-2](ctx-score-sketchy_2.json) · [Kết quả ghép cặp và checksum](ctx-naming-full-kd.zip)
