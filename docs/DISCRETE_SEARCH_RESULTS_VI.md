# Tìm mô tả rời rạc: source fit tăng nhưng retrieval vẫn kém semantic

Đối chứng novelty thấp, không chọn làm method chính. Tất cả inference và evaluation chạy trên Kaggle offline hai T4, CLIP ViT-B/32 đóng băng. Không gradient, training, BLIP, LLM hoặc tối ưu pseudo-token. Tìm kiếm chỉ liệt kê các chuỗi danh từ công khai và chạy text encoder.

Pilot dùng **256** sketch mỗi split, lấy prefix của hoán vị seed 42, và giữ đầy đủ gallery 17.100/12.552 ảnh. Vì vậy baseline ở đây khác mẫu 768 trước đó.

| Phương án | Ext-1 mAP | Ext-2 mAP |
|---|---:|---:|
| Semantic Dot | 75,317 | 71,152 |
| Một danh từ được chọn | 52,350 | 57,983 |
| Hai danh từ đứng đầu, không search | 60,695 | 62,236 |
| Search đến hai danh từ | 58,419 | 57,382 |
| Search đến ba danh từ | 59,433 | 56,998 |

Chọn 16 ứng viên từ native sketch–text, beam width 4 và tối đa ba từ; giữ mô tả tốt nhất đã gặp. Điểm cosine nguồn của mô tả tốt nhất tăng trung bình 0,02430/0,02291 từ độ sâu một đến ba. Có 253/256 và 250/256 query cải thiện source fit, nhưng 121 và 132 query trong các nhóm đó giảm AP ảnh so với mô tả một từ. Trên Ext-1, trung bình AP vẫn tăng so với một từ; không nói rằng search luôn làm giảm retrieval. Cả hai split đều kém Semantic Dot và cả baseline nối top-two.

Các kết quả này không tách hoàn toàn lỗi chọn mô tả khỏi việc bỏ bất định khi chỉ giữ một caption. So sánh với Semantic Dot đồng thời đổi bộ đọc và loại thông tin posterior; không quy toàn bộ chênh lệch cho text search. Khẳng định hẹp được hỗ trợ là: tăng source cosine trong đúng miền mô tả đã thử không bảo đảm tăng target AP, và cấu hình này không đạt tiêu chí phát triển.

Đã xác minh tám hàng metric từ tensor từng query, IDs duy nhất, cosine đơn điệu theo depth và SHA-256 nguồn/tensor. Hash tham số trước/sau inference trùng nhau; mọi gradient vắng mặt. [Protocol](DISCRETE_SEARCH_PROTOCOL.md) · [Verification](results/discrete-description-search/remote-snapshot/verification.json). Archive SHA-256: `9de765e7e35f2a6de6a407afd424f2772d156aea26fb2bb43909b1e26a8598b8`.

Không mở rộng beam, chiều dài hay từ điển để tìm điểm. Không chấm TU-Berlin. Prior-art precedent là [CLIP Interrogator chaining](https://github.com/pharmapsychotic/clip-interrogator/blob/main/clip_interrogator/clip_interrogator.py); không sử dụng pipeline captioning của công cụ đó. Mục tiêu contribution mới tăng 4–5 mAP vẫn chưa đạt.
