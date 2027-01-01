# Truy vấn đối tượng cạnh tranh qua bằng chứng của cùng patch

## Câu hỏi và tiền lệ

Trước khi thay đổi thứ hạng, ta cần biết một token sketch có kiểm chứng được cách hiểu do chính nó giúp CLIP chọn hay không. Giữ CLIP ViT-B/32 đóng băng, mỗi lượt một sketch, không dùng nhãn để chọn đối thủ, patch hay vị trí đổi chỗ. Dữ liệu phát triển Sketchy đã được xem nhiều lần, hai split có lớp chung. Phần dùng nhãn chỉ là đánh giá sau khi cố định các điểm, hoặc phép chẩn đoán được đánh dấu riêng.

- [Fan và cộng sự](https://arxiv.org/abs/1903.04448) cho người vẽ và người xem thấy các vật thể cạnh tranh. Sketchy không đưa cho người vẽ cặp ảnh do ta tạo. Ở đây câu hỏi chỉ liên quan đến vật thể được biểu diễn trong CLIP.
- [Goyal và cộng sự](https://proceedings.mlr.press/v97/goyal19a) can thiệp vùng để giải thích quyết định tương phản. [TagCLIP](https://arxiv.org/abs/2312.12828) đã dùng đọc cục bộ và xác minh lại bằng CLIP đóng băng. [FreeDom](https://openaccess.thecvf.com/content/WACV2025/papers/Efthymiadis_Composed_Image_Retrieval_for_Training-Free_Domain_Conversion_WACV_2025_paper.pdf) dùng từ vựng cho chuyển miền. Từng thành phần có tiền lệ.
- Trong dự án, [xóa vùng ở ảnh đầu vào](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/rival-region-deletion/docs/results/rival-region-deletion/disagreement.json) không sửa ca top-1 nào trên 900 truy vấn Ext-1 nhưng làm sai 66. [So các vùng cực đại](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/gallery-calibrated-window-extremes/docs/GALLERY_CALIBRATED_WINDOW_EXTREMES.md) và [chọn đối thủ theo từ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/gallery-concept-exclusion/docs/results/gallery-concept-exclusion/README.md) cho thấy chọn được đối thủ khác lớp chưa giải quyết được việc chọn đúng. [Kết quả cũ về hạng từ](RANK_STUDY.md) bác bỏ xóa từ chỉ vì thứ hạng. [Đối chứng giữ góc và moment](PATCH_IDENTITY.md) cho thấy lợi thế oracle của patch thật tập trung khi QG bỏ lỡ lớp.
- Câu hỏi mới trong nhánh này là liệu sự trùng vị trí giữa token quyết định chênh lệch ngữ nghĩa và bằng chứng thị giác có tạo thêm dự đoán đúng sau khi kiểm soát hướng FP, moment và số lần can thiệp. Chưa khẳng định quyền ưu tiên công bố.

## Giai đoạn 1 · Có cặp đáng sửa hay không?

Giữ nguyên [phương pháp QG](COUNTEREVIDENCE.md). K bằng 200 cho toàn gallery. Gọi q là phân bố từ sketch, M là bảng phân bố từ của các photo sau lấy trung bình lân cận và bình phương chuẩn hóa. Điểm gốc s = Mq. Trên K kết quả đầu, tìm từ w đóng góp nhiều nhất vào tổng s. Đặt riêng q_w về 0 để có điểm t và xếp lại toàn bộ. Giữ mọi ảnh thuộc cả hai top K tại chỗ. Ghép ảnh chỉ có trong top K của s với ảnh chỉ có trong top K của t theo thứ tự xuất hiện ở hai danh sách. Các cặp không giao nhau. Mỗi cặp (a,b) thỏa s_a ≥ s_b và t_b ≥ t_a. Khi đổi, chỉ hoán vị hai vị trí trong danh sách s. Nếu không có cặp, giữ nguyên. Ảnh cạnh tranh là giả thuyết về nội dung, có thể cùng lớp thật.

Đo số cặp, số truy vấn có cặp sửa được (a sai, b đúng), số cặp gây hại (a đúng, b sai), tỉ lệ không phân biệt được theo lớp. Đổi đúng các cặp sửa được bằng nhãn để đo dư địa. Với AP toàn gallery, thay ảnh đúng lên trước ảnh sai luôn giúp ích. Với AP@200 chia cho số hit trong 200, thêm hit sâu có thể hạ AP. Vì thế đây là phương án lý tưởng về số hit, không dùng làm cận trên AP@200. Kiểm tra tổng thay đổi P@200 đúng bằng số hit thêm / 200. Khi giá trị tuyệt đối của dư địa AP dưới 1 ở một split, không kỳ vọng cơ chế này là đóng góp mạnh. Vẫn đo phép kiểm chứng tín hiệu để phân biệt thất bại chọn đối thủ với thất bại đọc token. Chưa dùng số liệu của giai đoạn này để chọn công thức.

## Giai đoạn 2 · Kiểm tra đúng một cơ chế

Cho từng patch p, bỏ đúng key/value đó khi CLS đọc 49 patch ở block cuối sketch và chuẩn hóa lại từng head. Giữ nguyên đầu vào block, mạng, residual và MLP, tính lại phân bố từ q⁻ᵖ. Điểm s⁻ᵖ = M q⁻ᵖ. Chọn p làm tỉ số s⁻ᵖ_a / s⁻ᵖ_b nhỏ nhất. Tương đương chọn patch mà nếu bỏ sẽ giảm log tỷ số lớn nhất. Bằng chứng này là tác động tại lần đọc cuối, không xác định ảnh hưởng của nét ở đầu vào. Tất cả patch đã trao đổi ngữ cảnh qua 11 block.

Chỉ đổi (a,b) khi bỏ patch này làm b vượt a **và** chính vector value đã chiếu của patch này gần FP photo b hơn a. Hai bất đẳng thức có mốc tự nhiên là 0 trên hiệu. Nếu patch đang làm a thắng về ngữ nghĩa nhưng cũng ủng hộ a về thị giác thì giữ. Hai nguồn cùng một checkpoint, không giả định độc lập. Đối chứng gồm không đổi (QG), chỉ điều kiện đảo thứ tự, kiểm chứng bằng FP toàn ảnh, CLS gốc với photo gốc, trung bình 49 patch, cùng vị trí bị tráo và ba phép trộn bảo toàn góc, chuẩn, moment như ở trên. Mọi đối chứng kiểm chứng dùng cùng ảnh và điều kiện đảo, chỉ thay nơi đọc bằng chứng thị giác. Đo thêm chênh lệch sau khớp tỷ lệ can thiệp theo từng sketch. So với FP và bộ chọn cũ ở cùng giao thức.

Kiểm tra phụ tách gallery theo hoán vị seed 42. Lập chỉ mục riêng mỗi nửa với K=100. Chọn w trên nửa A, ghép cặp và chấm trên nửa B bằng w của A. Đổi vai hai nửa và lấy trung bình trên từng sketch. Chỉ w truyền qua hai nửa, không chuyển nhãn. Báo riêng AP toàn nửa cho Ext-1 và AP@100 cho Ext-2. Đếm cặp đúng sai và số sketch tăng giảm. Nhóm khó được báo riêng theo P@200 của QG dưới 10% sau đánh giá, không làm điều kiện suy luận.

## Quyết định

Chỉ đầu tư vào cơ chế này khi sửa được nhiều cặp hơn làm sai, mAP tăng ít nhất 1 điểm với cận dưới dương so với QG trên cả hai split, hơn các đối chứng toàn ảnh và trộn khớp hình học ở mức can thiệp tương đương, và giữ dấu dương khi tách gallery. Dùng bootstrap ghép cặp 10.000 lần, lấy mẫu lại theo lớp với seed 42, các khoảng mô tả không hiệu chỉnh cho nhiều so sánh. Không thay ngưỡng sau khi xem dữ liệu. +1 chỉ là mốc chọn hướng. Muốn đề xuất phương pháp cho bài báo vẫn cần tính mới, mức tăng thực chất và kiểm tra độc lập.

## Khớp số can thiệp

Chi tiết thực thi sau khi đo số cặp có sẵn ở `f64c7475`, trước khi chạy bất kỳ quy tắc đảo hạng nào. Cùng sketch và cùng tập cặp đã đảo sau xóa patch, đếm số quyết định đổi chỗ của phép kiểm tra bằng patch thật. Yêu cầu từng đối chứng chọn đúng số đó, theo hiệu cosine b trừ a từ lớn xuống nhỏ, hòa theo thứ tự cặp. Với đối chứng chỉ xóa, dùng log tỷ số b/a sau khi bỏ patch có ảnh hưởng lớn nhất. Hàng tráo vị trí dùng một hoán vị ngẫu nhiên không điểm cố định của 49 vị trí, seed 42, cố định trước khi chấm. Các hàng trộn dùng ba seed đã công bố. Báo điểm khi từng đối chứng tự quyết định theo dấu và khi khớp số lần can thiệp. Hàng khớp sử dụng số lần can thiệp của patch thật và là phép phân tích cơ chế.

Đối chứng bổ sung để đo xem trùng vị trí có tác dụng không, giữ cả cặp đã đảo và vị trí patch được chọn theo tác động lên từ, thay vector chỉ ở khâu kiểm chứng cuối. Nếu patch thật vượt một đối chứng đã khớp mà vẫn thua QG, không dùng làm thuật toán mới.

## Kiểm tra bổ sung về nơi còn thông tin

Sau khi kiểm định chính cho kết quả âm, phân tích `ce_pairauc` phát hiện 1.228 và 1.437 sketch có cả hai top 200 đều trượt hoàn toàn. Trong nhóm này, dùng nhãn chọn tốt nhất giữa FP và 49 patch thật hơn phép trộn tới khoảng 9 AP. Đặt hai câu hỏi sau trước khi chấm chuyển nửa gallery. Đây là phân tích thăm dò để xác định hướng tiếp theo. Không thay tiêu chí dừng của thí nghiệm chính.

1. Lợi thế đó có chỉ do dùng nhãn để chọn và chấm trên cùng ảnh? Chia photo như trên, lấy nhãn ở nửa A chọn một chỉ số cho mỗi sketch theo AP cao nhất, chấm chỉ số đó trên B rồi đảo chiều. Hòa chọn FP trước rồi vị trí nhỏ trước. Dùng AP toàn nửa Ext-1 và AP@100 Ext-2. So sánh cùng thủ tục chọn trên 3 bộ token trộn khớp góc, chuẩn và moment. Tính cả trên toàn tập và riêng nhóm trượt cả hai danh sách. Nhóm thứ hai được xác định bằng nhãn toàn gallery nên chỉ dùng để định vị hiện tượng. Nếu chênh lệch trung bình hai chiều với trộn có cận dưới bootstrap theo lớp dương ở cả hai split trong nhóm này, xem xét giả thuyết tín hiệu còn ổn định qua ảnh. Không suy ra chọn được khi thiếu nhãn.
2. Có bao nhiêu lợi thế mất ở bước lọc 12 vị trí gần FP? Giữ FP trong cả hai tập để cùng quyền từ chối. So AP thật trên nửa đích của chọn theo nhãn ở nửa nguồn giữa 49 và 12, cùng với trần có nhãn ngay trên đích. Đo thêm cách chọn cũ dùng 100 và 200 photo từ nửa nguồn không nhãn. Nếu cận dưới chênh 49 trừ 12 vượt 0 trên cả hai split trong nhóm trượt, ưu tiên nghiên cứu ứng viên ngoài 12. Nếu chênh nhỏ và cả hai đều vượt rõ bộ chọn hiện tại, ưu tiên nghiên cứu cách nhận biết ứng viên. Kiểm tra hướng chênh lệch trên toàn bộ truy vấn trước khi diễn giải kết quả theo nhóm.

Các phép dùng nhãn ở nửa nguồn đều là chẩn đoán, không được dùng lúc truy hồi. Chia ngẫu nhiên photo kiểm tra việc dùng lại ảnh, không kiểm tra chuyển lớp hoặc chuyển bộ dữ liệu.

### Kiểm tra độ nhạy của phân tích bổ sung

Sau khi có kết quả chuyển nửa Ext-1, kiểm tra hai khả năng gây nhầm lẫn. Thứ nhất, việc xác định nhóm bằng top 200 toàn gallery đã dùng nhãn đích. Xác định lại nhóm bằng chính nửa nguồn, lập QG và xác định từ chỉ trên nửa đó, dùng hai top 100 cùng trượt rồi chấm các lựa chọn đã lưu ở nửa đích. Đảo chiều và báo riêng, không kỳ vọng cùng số lượng sketch. Thứ hai, bộ chọn cũ buộc chọn patch, còn các trần có quyền giữ FP. Dùng nhãn nguồn chọn giữa FP và kết quả bộ chọn cũ trên chính nguồn. So phần còn lại giữa cách đó và 12 vị trí, giữ cùng quyền dùng FP. Đây là đánh giá cơ chế đã lưu. Không thêm quy tắc không nhãn.
