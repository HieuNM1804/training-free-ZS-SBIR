# Nhận dạng đúng ảnh nguồn giúp bao nhiêu cho truy hồi theo lớp?

[Tương tác khi xếp hạng](route_factor.md) · [Thang đo](route_offset.md) · [Cặp sai kéo dài](route_xor.md) · [Đổi truy vấn tự nhiên](role_exchange.md) · [Đối chứng theo nguồn](role_peer.md) · [Hướng của patch](redraw_span.md) · [Hướng phân biệt lớp](redraw_contrast.md) · [Đích từng photo](role_specific.md)

[Tách đường qua MLP](route_mediation.md) · [Đảo chiều và toàn bộ từ](route_symmetric.md) · [Đo lại bằng AP](route_mediated_ap.md)

[Chênh giữa hai miền](route_asymmetry.md) · [Hai tên đầu](route_reversal.md) · [Can thiệp attention](ordered_spatial.md) · [Tác động đến CLS](route_delivery.md)

[Trần xác suất tên](choice_bound.md) · [Cùng tên qua nhiều bản vẽ](redraw_name.md) · [Đọc 49 patch và chuyển tên](route_transfer.md)

18/12/2026 · [Sketchy Ext‑1 phát triển](ext1_status.md) · 14.179 sketch và 17.100 photo, đủ mọi bản sao. Mọi kết quả bên dưới dùng cùng CLIP ViT‑B/32, không ảnh seen, không huấn luyện hay biến đổi tăng cường. Nhãn và các cặp ảnh nguồn chỉ dùng khi đo. [Mã tái lập](refine_replay.md) ghi từng phép đo trên Kaggle Tesla T4 và các đối chứng CPU.

**Ngay cả khi biết chính xác photo mà người dùng dựa vào để vẽ, chỉ đưa nó lên đầu cũng chỉ tăng 0,053 mAP** trên hệ 78,014. Với 50,16% truy vấn, photo đó đã đứng trước mọi photo sai. Mỗi sketch có 378–800 đáp án đúng lớp. [Trần chặt nếu chỉ chuyển một ảnh đúng](source_budget.md) là 0,384 mAP tính trung bình trên Ext‑1 ở mọi mô hình. Cần một cơ chế tác động tới nhiều tương quan giữa ảnh đúng và ảnh sai.

## Kết quả và tính mới được đánh giá riêng

Mỗi hướng mới phải nêu rõ đầu vào, giả thuyết, công thức và đối chứng trực tiếp trước khi chấm. Nếu đổi một phần của X thì kết quả phải tốt hơn X trong cùng điều kiện. Một cơ chế độc lập có thể được ưu tiên khi thấp hơn kết quả tốt nhất khoảng 1–2 điểm, nếu phần đóng góp mới đủ rõ và vẫn vượt các mốc đã đặt với kiểm tra độ ổn định. Không đổi tên một biến thể để tránh so sánh với phương pháp gốc.

| Hướng | mAP | Đối chứng trực tiếp và quyết định |
|---|---:|---|
| [R, moment trên 49 patch](radial.md) |72,526|+3,367 so fixed-prefix cùng điều kiện và +0,485 so moment C hai miền. Công thức có tiền lệ. Đối chứng C ở sketch, R ở photo còn đạt 72,608. Chưa chứng minh lợi ích riêng của thay đổi phía sketch.|
| [Prior theo ngữ cảnh D](role_prior.md) |76,519|+1,418 so từ đơn đồng đều. CI so B1 × W0 chứa 0. Loại.|
| [Sàng tên qua mạo từ](slot_support.md) |76,870|Chỉ 7/25 lớp tăng so B1 × W0, CI chứa 0. Loại.|
| [z, tiên nghiệm xuất hiện một lần](refine_measure.md) |**78,014**|+2,824 so hợp đều, +3,977 so tích posterior cùng prior, +3,346 so B1 × W0. Mốc có tên được giữ lại trên tập phát triển. Công thức có tiền lệ.|
| [Hai tên khác ID](distinct_pair.md) |77,122|Phát triển trực tiếp từ z. Giảm 0,892, CI95 [−1,626, −0,197]. Loại.|
| [Cân bằng lượng thông tin](equal_info.md) |75,544|Phát triển từ z. Giảm 2,470. Loại.|
| [Chiếu thứ tự không gian](ordered_spatial.md) |78,145|+0,131 với z, kém đối chứng thay trực tiếp. Loại.|
| [Tách riêng attention](route_mediated_ap.md) |78,784|Đối chứng FN, +0,770 [−0,390, 1,885] với z, chưa vượt ổn định. Không giữ.|

Trong chênh +3,346 với B1 × W0, ba lớp windmill, volcano, bell đóng góp 84,6%. Khi so với chính hợp từ đồng đều, z có lợi ở 18/25 lớp. [Đối chứng góc giữa các vector](refine_audit.md) cho thấy +3,420 điểm so chuẩn L1 có thể xuất hiện mà mọi góc đều giữ nguyên. [Positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=19) đã có cách chia căn prior. Chưa đủ cơ sở gọi z là phương pháp mới ở mức hội nghị hàng đầu.

## Các cơ chế đã kiểm tra

1. [Phân tích theo block](direction_layers.md) cho thấy tỷ lệ ghép đúng hai nguồn cùng lớp tăng 2,82 điểm phần trăm ở block cuối. Sau projection giảm 1,91 điểm. Khi thay cosine CLS bằng log tích z, tỷ lệ ghép giảm tiếp 9,40 điểm. Chưa xác định được phần mất đặc hiệu cho hướng nét cục bộ.
2. Có thể [giải lại gần đúng CLS từ z](code_inverse.md). Một tên lớn nhất trùng trên cả bốn cặp đóng góp [6,245 trong 9,401 điểm chênh](code_dominance.md). Khi tính biên ghép theo log, tích riêng của tên đó triệt tiêu. Mức chênh này thuộc phép ghép hai cặp, không dùng thay đổi mAP hoặc độ chính xác truy vấn đơn để diễn giải.
3. Bắt buộc khớp hai tên tăng 1,626 điểm phần trăm ghép ảnh nguồn, đồng thời hạ mAP lớp. Trong [phân rã AP](event_cross.md), nhóm 26,00% ảnh đúng kém đa dạng hơn đối thủ sai cùng mức điểm mất 1,233 điểm. [Khoảng cách ngữ nghĩa giữa các tên](event_names.md) chưa phân biệt được hai phía một cách ổn định.
4. [Giảm attention vào ô lặp](content_measure.md) đưa tỷ trọng ở block 11 từ 33,84% xuống 7,46% nhưng làm mAP giảm 3,168 ở toàn tập, giảm ở cả 25 lớp. Thao tác làm thay đổi triệu chứng đã đo. Chưa xác định vai trò riêng của nền, độ dày nét hay lượng thông tin bị thiếu.
5. [Khi cùng photo đổi vai trò](opposing_margin.md), 88,64% phần AP mất của z gắn với cặp có ít nhất một truy vấn khác sẽ xếp sai nếu chỉ đổi độ dài vector để sửa cặp gốc. Chỉ 1,67% liên quan đến xung đột với hơn nửa truy vấn ở lớp đối diện. Chưa thể quy mất mAP chủ yếu cho xung đột này.

Kết luận chỉ áp dụng cho tập phát triển. Không có kiểm chứng độc lập, không điều chỉnh tham số sau khi các hướng bị loại. Một kết quả mô tả mới về cơ chế lỗi vẫn cần được chuyển thành một phép biểu diễn có lợi so với đối chứng trực tiếp.

[Thành phần chéo CLS và patch](role_null.md) cho một hướng giúp chọn đúng ở [biên z](role_boundary.md), chênh thắng trừ hỏng +21,60 điểm phần trăm. [MVP chỉ dùng hướng này](role_tangent.md) đạt 60,41 mAP, kém 3,58 điểm so đối chứng trực tiếp. Loại. Giữ nguyên RGB và đầu vào chuẩn OpenAI CLIP cho tất cả phép thử mới.

[Hai bản vẽ cùng chọn một ảnh](role_preference.md) giải thích 7,38 trong 7,45 điểm phần trăm giảm ở chỉ số phân biệt nguồn từ R sang z. [Kiểm tra cơ chế](role_concord.md) cho thấy khi một tên chi phối cả bốn tích, trong các lần cùng chọn, trừ đóng góp tên đó khiến cả hai cùng đổi ảnh 54,26% nhưng chỉ 12,03% cùng đúng.

[Hoán đổi đường truyền ở block cuối](role_splitpath.md) không xác nhận lỗi do riêng attention phía photo. Can thiệp ở sketch tăng khả năng chọn ảnh nguồn 0,36 điểm phần trăm, nhưng chỉ đổi +0,006 mAP.

[Phân rã mất AP](role_anova.md) trên toàn bộ Ext‑1 cho thấy 13,46 trên 21,99 điểm chi phí của z biến thiên giữa các bản vẽ cùng ảnh nguồn. [Đối chứng giữ kích thước nhóm](role_groupnull.md) cho kỳ vọng 14,90 điểm khi hoán vị liên kết nguồn trong lớp. Chưa xác định phần nào do nét vẽ, nội dung được chọn hay nhiễu của CLIP.

[Đối chứng bản vẽ cùng nguồn và cận sửa đảo hạng](role_holdout.md)

[Thay đổi hướng và biên độ logits bên trong CLIP](role_angular.md) · [Đối chứng xếp hạng trên cùng RGB](role_crossangle.md)

## Quy tắc so sánh trên RGB, cập nhật 18/12/2026

Giữ cùng đầu vào RGB, resize, crop và chuẩn hóa theo benchmark cho mọi phương pháp và đối chứng. Không chuyển sang ảnh xám, tạo ảnh biên, đổi nền, augmentation hay TTA. Mọi can thiệp mới cần nêu rõ lỗi của CLIP, vị trí sửa trong biểu diễn và đối chứng trên cùng ảnh. Chỉ Ext‑1 phát triển. Mỗi ảnh độc lập, giữ tất cả ảnh trùng. Nhãn và ảnh cùng nguồn chỉ phục vụ phân tích sau khi chấm.

[Đã loại phép phân bổ sai phân hữu hạn qua MLP cuối](role_secant.md). Tái lập bằng các module role_angular, role_crossangle, role_weightcheck, role_secant sau khi có cache native18 và tensor fixed prefix như trên. Chạy các module cùng tên với hậu tố _report trên CPU sau khi tải các tệp NPZ vào đây. Các phép kiểm đối chiếu AP và P@100 từng lớp với các lần chạy trước. Không dùng phép đổi biên độ logits để tối ưu điểm.

[Đổi dấu MLP khi thay cách đọc](role_bridge.md) · [Đối chứng tuyến tính](role_link.md) · [Nguồn của thay đổi thứ hạng](role_jensen.md). Chạy theo thứ tự role_bridge, role_link và role_jensen trong cùng môi trường như role_secant. Các bảng chẩn đoán không thay điểm chính thức.

[Ghép cặp bất biến](role_assignment.md) · [MVP đã loại và cận trên thứ hạng](role_constrain.md). Thứ tự chạy GPU và _report CPU dùng cache native18 là role_assignment, role_chain, role_constrain, role_costgap, role_rankbound.

[Kiểm tra vai trò chuẩn hóa photo](role_normwrite.md) · role_normwrite và role_normwrite_report dùng cùng môi trường với role_bridge.

[MLP và ưu tiên chung](role_sharedwrite.md) · [Đối chứng tách thông tin nhãn khỏi ưu tiên chung trên R](role_classmean.md). Chạy role_sharedwrite sau role_normwrite, role_radialaxis và role_classmean sau role_secant rồi chạy _report tương ứng. Mọi trung bình trên nhiều sketch chỉ dùng để phân tích sau khi chấm.

[Phân rã tương tác giữa head](role_coaddress.md). Chạy role_coaddress sau role_classmean, rồi role_coaddress_report trên CPU.
