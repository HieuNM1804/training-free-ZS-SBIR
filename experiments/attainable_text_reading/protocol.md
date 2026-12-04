# Chọn một cách đọc của sketch theo chi phí đổi quyết định

Baseline ép tám danh từ thành một điểm text duy nhất. Trong thí nghiệm trước, từ công khai đầu tiên khi đọc RGB nằm trong tám từ của sketch thường xuyên hơn nhiều ở các cặp đúng lớp. Trừ một danh từ giả định là sai đã làm giảm mAP. Ở đây ta giải quyết trực tiếp sự mơ hồ của mô tả dương bằng cách lượng hóa mức thay đổi tối thiểu cần thiết để từng cách đọc trở thành khả dĩ. Không cần phân loại RGB thành một trong 601 danh từ.

## Suy luận

Với mỗi danh từ i trong tám ứng viên của baseline, xác định vùng Cᵢ trong không gian sketch ở đó i đồng hạng nhất hoặc cao hơn **mọi** danh từ trong 601 từ. Vùng này là giao các nửa không gian x·(aⱼ−aᵢ) ≤ 0. Chiếu sketch đơn vị u lên Cᵢ bằng phép giải bình phương tối thiểu với tập ràng buộc hoạt động. Khoảng cách góc nhỏ nhất để i trở thành cách đọc đầu tiên là cᵢ = asin(‖u − Π_Cᵢ(u)‖). Kết quả suy ra từ phép chiếu vuông góc lên nón và có thể kiểm chứng bằng các điều kiện tối ưu. Đây là phép tính trên một sketch cố định, không cập nhật CLIP hoặc học tham số.

Cho phép chín cách đọc. Cách chưa giải nghĩa dùng nguyên query baseline với chi phí bằng 0. Tám cách còn lại dùng từng embedding danh từ phía photo trong đúng hình học đầu ra của baseline. Đối với mỗi RGB g, chọn đúng một cách đọc giảm thiểu **góc giữa text và RGB cộng với chi phí cᵢ ở phía sketch**. Điểm retrieval chính thức là **cosine trực tiếp giữa text đã chọn và RGB gốc**. Khi hòa, ưu tiên query chưa giải nghĩa rồi đến thứ hạng gốc của sketch. Đo riêng cách giữ luôn chi phí trong điểm cuối. Mọi lựa chọn text và chi phí được tạo từ chính sketch trước khi thấy gallery. Từng RGB được chấm độc lập.

## Đối chứng

Chấm đủ ba split với evaluator KD-SBIR. So với việc chọn trong chín cách đọc miễn phí, dùng biên một đối thủ chặt nhất, hoặc chỉ lấy chênh lệch giữa điểm gốc của hai từ chia √2 rồi đổi sang góc. Đối chứng một biên là cận dưới chính xác của chi phí có 601 ràng buộc. Đảo thứ tự bảy chi phí ngoài top 1 trên mẫu 1.024 sketch để giữ cùng phổ chi phí và giữ nguyên cách đọc đứng nhất. Ghi tỷ lệ cặp thật sự đổi mô tả, chênh lệch AP khi có hoặc thiếu đúng tên lớp trong top tám và khoảng tin cậy bootstrap theo lớp. Kiểm tra mọi AP và precision với evaluator nguyên bản trên tọa độ bảo toàn thứ tự cùng toàn bộ các nhóm hòa, đồng thời tái lập baseline bằng cosine gốc. Các split đã được khảo sát.

PVSE đã biểu diễn một đối tượng mơ hồ bằng nhiều embedding và chọn cặp có độ phù hợp cao. Công trình này học các embedding và kiểm tra tác dụng của multiple-instance learning cùng số lượng embedding. Vì vậy chọn cách diễn giải có cosine lớn nhất là đối chứng sẵn có. Phần cần kiểm chứng ở đây là chi phí nhỏ nhất trong không gian quyết định của **chính sketch**, so với cả chọn tự do lẫn chênh lệch điểm đơn giản. [Song và Soleymani, CVPR 2019, §3–4](https://openaccess.thecvf.com/content_CVPR_2019/papers/Song_Polysemous_Visual-Semantic_Embedding_for_Cross-Modal_Retrieval_CVPR_2019_paper.pdf)
