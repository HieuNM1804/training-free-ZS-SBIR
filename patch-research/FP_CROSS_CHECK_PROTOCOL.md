# Chọn patch bằng một hướng, chấm cùng vị trí vật thể ở hướng kia

## Bằng chứng dẫn tới một giả thuyết

[Thí nghiệm phản chiếu](FP_REFLECTION_RESULTS.md) cho thấy khi có nhãn thì vị trí theo nét chuyển tốt hơn hạng cosine với FP. Trong các cặp gần FP tương đương, AP ở bản lật cho biết thứ tự AP ở bản gốc trong khoảng 70–72% trường hợp. Tuy vậy, patch có hướng dư giống nhau nhất lại thường ở nền. Cần một cách chọn không dùng AP. Mỗi photo tự đặt một câu hỏi cho sketch bằng tích vô hướng với từng patch. Nếu chọn và chấm cùng một điểm cực đại, các khớp ngẫu nhiên của photo sai cũng được thưởng. Liệu ảnh sai có mất lợi thế nhiều hơn ảnh đúng khi kiểm tra đúng patch đó ở hướng khác?

Tham khảo cách tách lựa chọn và đánh giá trong [van Hasselt, NeurIPS 2010](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) cùng quan hệ hình học giữa hai lưới của [Wang và cộng sự, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_Self-Supervised_Equivariant_Attention_Mechanism_for_Weakly_Supervised_Semantic_Segmentation_CVPR_2020_paper.pdf). Chỉ mượn nguyên tắc chọn trên một quan sát và đánh giá trên quan sát khác. Hai hướng phụ thuộc nhau và cùng photo, không giả sử độc lập, không chuyển kết quả lý thuyết về ước lượng không chệch. Không huấn luyện. Chưa nhận tính mới.

## Công thức đã khóa

Chỉ dùng FP ViT-B/32 theo đúng mã hóa [lần trước](FP_REFLECTION_PROTOCOL.md). Để không phải đặt số lượng patch hay hệ số trộn, thử trong 50 lựa chọn gồm FP toàn hình và từng patch trong 49 vị trí. Từ sketch gốc và bản lật lại các chỉ số về cùng tọa độ nội dung. Mỗi lựa chọn cho cặp cosine (aᵢ,bᵢ) với cùng photo FP toàn hình. Gọi i và j là chỉ số cực đại của a và b. Điểm X = (bᵢ + aⱼ)/2. FP toàn hình tương ứng với FP toàn hình. Nếu hòa, chọn chỉ số nhỏ nhất trong trật tự đã căn. Không cộng điểm FP, không dùng ảnh khác hay text.

So riêng X với M = (aᵢ + bⱼ)/2 giữ đúng hai lựa chọn nhưng chấm lại cùng hướng. So thêm J = maxₖ(aₖ + bₖ)/2 nếu bắt buộc chọn chung từ đầu. Với mọi cặp, M ≥ J ≥ X. Đối chứng giữ tọa độ màn hình khi chuyển, giữ hạng gần FP, và kỳ vọng điểm khi tráo 49 chỉ số với FP bất động. Mọi đối chứng chuyển giữ nguyên i và j. So toàn cấu hình X với FP gốc, đo thay đổi từ FP hai hướng và đo phần do cho phép giữ FP bằng cách so với X chỉ có 49 patch. Ghi thêm M chỉ 49 patch cho phép phân biệt thay đổi do FP. Không chọn lại giữa các đối chứng theo điểm.

## Kiểm tra cơ chế sau khi chấm

- Tính D = M − X và tần suất i ≠ j ở ảnh đúng và sai, lấy trung bình trong mỗi sketch rồi giữa các sketch. Mức D lớn có thể phản ánh điểm nền khác. Vì vậy kiểm tra chính là trong các cặp **liền hạng** theo M toàn gallery gồm một ảnh đúng và một ảnh sai, D ảnh sai có lớn hơn ảnh đúng trong hơn nửa trường hợp hay không. Chia đều khi bằng nhau. Báo thêm khoảng cách M và tỷ lệ này khi cả hai đều đổi lựa chọn. Tách hai thứ tự đúng đứng trước hoặc sau để tránh thiên lệch. Cặp liền hạng chỉ dùng cho phân tích, không đưa vào thuật toán.
- Trên cặp patch trong cùng một sketch đã khớp trạng thái mực và góc với FP như [lần trước](FP_REFLECTION_RESULTS.md), so dấu chênh AP với lựa chọn của từng photo ở hướng kia. Tính chính xác xác suất đúng với photo khác cùng lớp, bỏ chính photo nguồn, và với photo sai. Dùng toàn bộ cặp liền hạng thỏa điều kiện ở hai hướng và cân bằng xem patch gần hay xa FP hơn thắng theo AP. Đây là kiểm tra liệu một photo có mang tín hiệu để chọn patch trước khi hỏi có thể dùng mọi photo tự chọn trong retrieval hay không.
- Chỉ tiếp tục cơ chế nếu X tăng mAP so với FP hai hướng, vượt M và J ở cả hai split, đồng thời xác suất ghép của D lớn hơn 50% với cận 95% dương ở cả hai. Dừng nếu không qua, không dò mức phạt. Giữ riêng điều kiện mục tiêu cuối là cùng phương pháp mới ≥5 trên FP gốc ở từng split và phải đối chiếu P376.

## Giao thức

A100 qua training-free.ipynb. Ghi đầy đủ mAP@all / P@100, mAP@200 / P@200 trên Sketchy Ext-1 / Ext-2, trắng top 200 và hạng đúng đầu. Cùng thứ tự khi hòa, toàn bộ ảnh trùng, seed 42. Kiểm tra điểm từ pixel với một cặp riêng và nhiều ảnh thay đổi, thêm ảnh mạnh và thay sketch trong lô, dung sai 2 × 10⁻⁴. Kiểm lại với evaluator KD-SBIR và bootstrap ghép lớp 10.000 lần. Nhãn và ID nguồn trong evaluator. Không mở TU-Berlin.
