# Quan hệ giữa patch gửi và nhận truyền tới block cuối qua đường nào?

19/12/2026 · `research/spatial-write-coupling`, nền `4922e206` · Chẩn đoán bằng CLIP ViT‑B/32, T4, Sketchy Ext‑1 phát triển. [Đối chứng trước](role_crossindex.md) chỉ ra vai trò riêng của mã hóa trong từng ảnh với mAP. Tuy nhiên địa chỉ patch tại đầu vào block 12 đã tích hợp nhiều nguồn. Chưa rõ thông tin phân biệt lớp đến từ lượng đọc của từng patch, vị trí hiện tại, hay nội dung nhận được từ patch khác.

## Can thiệp đã định

Chỉ xét block 11 vì đây là lần trao đổi thông tin gần nhất giữa các patch trước lần đọc R ở block 12. Trong mỗi ảnh và từng head, A là ma trận con 49 × 49 sau softmax, hàng i nhận và cột j phát. Giữ nguyên mọi tương tác với CLS. Đặt r = A1, c = Aᵀ1, m = 1ᵀr. Thay A bằng P = rcᵀ/m, là bảng duy nhất có hai phân phối biên đó và chỉ số nhận độc lập chỉ số phát. Giữ nguyên cả tổng đọc của từng hàng và tổng phát của từng cột. Tổng các vector ghi tới các patch qua phép chiếu attention không đổi. Từng slot có thể thay đổi sau residual, LayerNorm và MLP. Đo thông tin tương hỗ của A/m, khối lượng đường chéo, khoảng cách attention ở block 12 và thay đổi value. Việc giữ biên chưa giữ nguyên đường chéo.

Gọi K là xác suất đọc 49 patch theo fixed-prefix query và V là value tại block 12. 0 là trường hợp dùng P tại block 11, 1 là dùng A gốc. Một lần qua mười block đầu, một phân rã ở block 11 rồi chấm riêng 00, 10, 01, 11 theo đúng phép R. Giữ mọi photo kể cả trùng. Không thêm ảnh, augmentation, thống kê gallery hay nhãn vào trích đặc trưng. Bốn phép là can thiệp chẩn đoán độc lập. Kiểm tra trường hợp 11 với mốc đã lưu.

Dự báo trước là quan hệ nhận–phát ở block 11 có ích cho mAP@all và mAP@200, chủ yếu qua V. Tính hiệu V bằng trung bình của F₀₁−F₀₀ và F₁₁−F₁₀, tương tự cho K. Chênh V trừ K là F₀₁−F₁₀. CI95 bootstrap ghép 25 cụm lớp 5.000 lần seed 42. Nếu không có bằng chứng cả ở mAP tổng và 200, không dùng phân biệt nguồn để cứu giả thuyết. Nếu tác dụng qua V ngược chiều, hoặc hai đường triệt tiêu nhau, phải làm rõ cơ chế trước khi đề xuất method. Nếu có tác động đáng kể cần tách self-edge trước khi quy cho liên hệ giữa các patch khác nhau.

## Đối chiếu

[TraceCLIP](https://arxiv.org/abs/2607.26107) nghiên cứu đóng góp của patch vào CLS và dùng quan hệ ngữ nghĩa để hiệu chỉnh liên kết khi tái tạo đặc trưng dày. [DecompX](https://aclanthology.org/2023.acl-long.149/) phân bổ đóng góp giữa các token qua nhiều bước Transformer. [Uselis và cộng sự](https://proceedings.mlr.press/v306/uselis26b.html) phân tích khả năng gắn kết khái niệm của embedding. Phép thử ở đây can thiệp vào quan hệ giữa các patch trong từng head, cố định cả hai biên, rồi đo trực tiếp hai đường độc lập tới thứ hạng truy hồi khác miền. Phép thay bằng phân phối tích là đối chứng độc lập tiêu chuẩn. Chưa coi đây là thuật toán mới.
