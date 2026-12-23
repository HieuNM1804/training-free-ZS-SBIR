# Ngữ cảnh gửi lại cho mỗi patch ở block 11

22/12/2026 · `research/extrinsic-cls-write` trên `4922e206` · Ext‑1 phát triển. T4 0 B1 601, T4 1 Z 32.875. 14.179 sketch, 17.100 photo, không bỏ trùng. CLIP ViT‑B/32 cố định, không gradient, một ảnh RGB. Ảnh khác, nhãn và thống kê gallery không tham gia trích đặc trưng. Giữ nguyên photo, từng từ điển và evaluator.

[Độ sâu](role_earlypair.md) cho thấy khả năng phân biệt khác nhau trước block 12. [Cắt đường trả về](role_contrast.md) làm giảm điểm trong một hệ cũ. [Loại cả phần ghi chung](role_patchwrite.md) không hiệu quả. Chưa biết độ trễ của thông tin gửi ngược ảnh hưởng ra sao. Theo [Set Transformer, ICML 2019, công thức 9–10](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf), một đại diện toàn cục có thể thu thông tin rồi truyền lại. [CaiT, ICCV 2021, mục 3](https://openaccess.thecvf.com/content/ICCV2021/papers/Touvron_Going_Deeper_With_Image_Transformers_ICCV_2021_paper.pdf) tách hai vai trò. Ở CLIP gốc các hàng được cập nhật song song. Giả thuyết H là cập nhật CLS trước giúp gửi ngữ cảnh mới cho patch, nhưng chỉ có ích nếu tránh lặp bằng chứng trực tiếp.

Tại block 11, c là CLS đầu vào, a là attention gốc. F dùng CLS sau block 11 làm value trả cho mọi patch. E tính cùng CLS nhưng riêng cho từng patch i, bỏ đúng cạnh đọc i ở hàng CLS rồi chuẩn hóa lại, giữ cạnh tự đọc CLS. Đặt C_i là CLS nhận được, y_i là trạng thái trước MLP 11 của patch, V gồm LN trước attention. Thay duy nhất

$$y'_i=y_i+W_O\,\mathrm{concat}_h\,a^h_{ic}(V^h(C_i)-V^h(c)).$$

Giữ CLS thật đầu ra, MLP patch và block 12. Không ảnh phụ, không bỏ patch khỏi ảnh. Kiểm chứng tính lại dòng CLS, tổng xác suất và phương trình ghi. Đo độ dịch đầu ra E so F và F so A. H cần E tăng ≥1,50 mAP@all so A, cận dưới CI95 của E−A và E−F dương, bootstrap ghép 25 lớp 5.000 lượt seed 42. F là đối chứng cho việc chỉ cập nhật sớm. Đo thêm trần chọn F hay E theo AP nhãn thật để định lượng phần đặc thù của E. Không dò layer hay cường độ. Một ảnh vẫn có bằng chứng gián tiếp qua block trước nên không gọi E là độc lập thống kê.
