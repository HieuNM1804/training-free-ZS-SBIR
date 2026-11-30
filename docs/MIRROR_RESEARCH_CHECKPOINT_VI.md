# Checkpoint sau cận gallery mirror

Lượt trước tạo bằng chứng âm cho concept probing; lượt này tiếp tục từ trạng thái đã kiểm tra, không khởi động lại pilot cũ. Công việc mới là đo và kiểm chứng cận cho họ chọn/trộn hai posterior của cùng một ảnh gallery. **Mục tiêu method mới, nguyên lý độc lập và +4–5 mAP vẫn chưa đạt.**

## Kết quả authoritative

Toàn bộ Ext-1 gồm 14.179 query, 25 lớp, gallery 17.100 ảnh. Semantic baseline 75,348536 mAP; mean của posterior ảnh gốc/lật 75,493786; cận lạc quan dùng nhãn 77,098185. Tăng thực tế 0,145250 điểm; cận tăng 1,749649 điểm. Do đó họ chọn hoặc trộn lồi **hai posterior cố định** này, giữ query và semantic dot, không thể đạt +4 mAP trên Ext-1. Không suy rộng sang mọi augmentation hoặc mọi cách khai thác semantic.

Pilot Ext-2 768 query: mean +0,2422 điểm; oracle chọn view bằng nhãn +2,9809 điểm. Cận AP@200 siết bằng số positive tối thiểu là 75,8647, tức +4,2166 so native re-encoding. Cận còn lạc quan và không phải điểm deployable. Căn cứ dừng đến từ cận full Ext-1, không từ việc diễn giải cận Ext-2 là bất khả thi.

## Kiểm chứng

Mọi số học, encoding và evaluation trên Kaggle offline hai T4, không gradient/training. Pilot replay AP/P khớp 0. Vét cạn cận AP@200 512 cấu hình, gồm tie, không vi phạm. Toàn bộ Ext-1 được chia index chẵn/lẻ, xác minh không thiếu/trùng; evaluator KD gốc kiểm tra mọi query cho bốn điều kiện. Sai số công thức AP max 2,29374e-7. Hai lỗi implementation đã được lưu cùng nguồn/log: assertion equality không phù hợp khi tie, và API stable argsort yêu cầu dim keyword. Cả hai sửa bằng rescore features đã lưu, không đổi method hoặc tune score.

Nguồn và bằng chứng: [báo cáo đầy đủ](MIRROR_IDENTIFICATION_RESULTS_VI.md), [full summary](results/gallery-mirror/full-summary.json), [canonical all-query verification](results/gallery-mirror/full-canonical-summary.json). Tensors lớn giữ tại Kaggle, có SHA-256 trong reports; local giữ mã, per-query pilot và metadata full. Commits `60a5a22`, `7ed63ff`; không push.

Artifact bổ sung: per-query AP full cũng đã được sao chép về local trong `full-per-query.zip` và hai tensor giải nén. SHA-256 `25c513b5daa1425652b7293add44da28f74c081f1c64bbb34eec88c25167e23d` khớp archive Kaggle. Việc truyền file và kiểm tra hash không thay đổi quy tắc mọi inference và đánh giá đều chạy tại Kaggle.

## Prior art vừa đọc

[PONG](https://github.com/WangHui2005/PG2026-PONG) là refinement gradient-free cho truy hồi 3D, lan truyền hai chiều qua query/gallery và xây lại neighborhood. Cơ chế này gần query expansion và gallery aggregation; không coi việc đổi tên hoặc thích nghi trực tiếp là novelty riêng cho SBIR. Các thí nghiệm query buffer cũng cần phân biệt với protocol mỗi sketch độc lập.

[DRC](https://arxiv.org/html/2609.29358v1) ước lượng Gaussian mixture trên tập ảnh đích, trừ mean mixture theo posterior rồi hiệu chỉnh prior bằng confidence. Không triển khai pipeline này trên tập sketch unseen: việc ước lượng từ nhiều query khác protocol query độc lập hiện tại. Không kết luận rằng mọi adaptation gallery-only của bài đều bất hợp lệ; chỉ ghi pipeline nguồn chưa đáp ứng trực tiếp phạm vi hiện tại.

Không ứng viên mới nào được khóa từ hai nguồn này. Các kết quả cận không được đổi thành contribution retrieval. Giữ goal active với mục tiêu đầy đủ; không đánh dấu complete hoặc blocked. Hướng tiếp theo phải tạo bằng chứng semantic mới hoặc một cơ chế nhận diện lỗi có đối chứng, thay vì chỉ chọn giữa hai posterior đã có.
