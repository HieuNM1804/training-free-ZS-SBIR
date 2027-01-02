# Bốn bản sketch có khắc phục nhầm lẫn của tên nhiều nghĩa?

[Phép đối chứng lật](SHARED_LIGHT_RESULTS.md) cho thấy ray, bat, mouse tăng mạnh. Đó là quan sát chọn sau khi xem điểm. Ba ví dụ không đủ để đề xuất cách đổi tên. [P1028](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1028/README.md) đã tách đúng tên khỏi các từ còn lại khi đổi cách đọc CLS. [Thử WordNet trước](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/wordnet-description-renaming/docs/results/wordnet-description-renaming/README.md) ghép định nghĩa trên 601 từ không cho kết quả cạnh tranh. Lần này chỉ dùng số nghĩa để kiểm tra hiệu ứng toàn tập sau đánh giá, không đổi văn bản đầu vào của CLIP.

## Can thiệp khi đã có thứ hạng

Giữ B của từng photo. Với P376 gốc, gốc và tô, gốc và lật, bốn bản (gốc, tô, lật cả hai), khóa điểm từng cặp độc lập trước khi đọc nhãn. Các bản được tính trung bình đều trên phân bố từ. Sau đó dùng ánh xạ cũ để loại chính xác một tích qᵧpᵧ ứng với tên đích của truy vấn, trên mọi photo đúng lẫn sai. Không tự chuẩn hóa photo, không bỏ những từ có liên quan khác. Không có ánh xạ thì giữ nguyên. Kiểm lại bằng cách đặt trực tiếp tọa độ sketch bằng 0. Đánh giá thay đổi bốn bản trừ gốc trước và sau khi bỏ, tách riêng đóng góp thêm bản tô và lật bằng hai thứ tự thêm trên bảng 2×2. Chỉ phép đo có nhãn, không coi điểm sau bỏ tên là phương pháp.

## Kiểm tra độ khái quát của ba ví dụ

Dùng số nghĩa danh từ theo [index.noun của WordNet 3.0](https://wordnet.princeton.edu/documentation/wndb5wn), đọc đúng từ của lớp không tự biến đổi, giữ gạch dưới cho từ ghép. Xét toàn bộ lớp có cả ánh xạ CLIP một từ và mục danh từ. Tính Spearman số nghĩa với ΔAP trung bình từng lớp, trước và sau khi trừ tích tên đúng, cả hiệu hai Δ. So với liên hệ ΔAP và AP gốc. Đo lại khi bỏ ba ví dụ đã quan sát khỏi cả hai tập và khi loại ảnh hưởng hạng AP gốc bằng tương quan riêng phần giữa các hạng. Báo số lớp, bootstrap lớp 10.000 lần seed 42. Không coi số nghĩa từ điển là số nghĩa thị giác và không suy ra nhân quả. Nếu quan hệ không giữ hướng dương rõ trên hai split sau bỏ ví dụ, hoặc phần lợi chủ yếu còn lại khi bỏ đúng một tên, dừng ý tưởng sửa tên theo số nghĩa.

Đối chiếu KD-SBIR toàn bộ thứ hạng gốc và hậu kiểm trên A100 qua training-free.ipynb. FP, P376 và đối chứng bốn bản, P@K, tỷ lệ trắng trong 200, hạng đầu, độ bất định ghép theo lớp, cùng hoán vị 42 và giữ mọi ảnh trùng. Dựng lại bốn bản từ pixel, thêm, bớt, đảo, nhân bản photo và thay các sketch khác, lệch tuyệt đối dưới 2×10⁻⁴. Không dùng TU-Berlin. Hai tập đều đã dùng phát triển.
