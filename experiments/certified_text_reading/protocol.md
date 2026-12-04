# Khi nào một RGB đủ bằng chứng để giải nghĩa sketch thành đúng một danh từ?

Lượt trước đo được rằng cho ứng viên tự chọn một trong tám text phù hợp có thể kích hoạt nhiều hơn ở ảnh sai lớp so với ảnh đúng. Ngược lại, danh từ đứng đầu do RGB tự nhận ra thường nằm trong tám từ sketch ở cặp đúng lớp. Câu hỏi là liệu có thể dùng cái mà RGB nhận ra **một cách ổn định** làm bằng chứng để thay cách đọc sketch. Quyết định không cần khớp hai phân bố từ vựng và không cộng điểm thưởng cho việc trùng tên.

## Một điều kiện hình học

Cho u là sketch đơn vị trong hệ tọa độ input của baseline, g là RGB đơn vị trong hệ CLIP gốc. Dùng 601 danh từ công khai, mỗi danh từ có một vector a trong hệ sketch và một vector b chuẩn hóa từ prompt photo gốc. Gọi h là danh từ có cosine lớn nhất với g.

- Chi phí của sketch, δ, là góc nhỏ nhất phải di chuyển u để h có thể đứng đầu trên cả 601 từ. Tính chính xác bằng phép chiếu lên nón quyết định như lượt trước.
- Bán kính của ảnh, μ, là góc nhỏ nhất phải di chuyển g để h mất vị trí dẫn đầu. Trong phân loại bằng cosine đơn vị, μ bằng arcsin của giá trị nhỏ nhất của g·(bₕ−bⱼ)/‖bₕ−bⱼ‖ trên j khác h. Nếu h hòa, bán kính bằng 0.
- Có một bán kính r mà **tồn tại** một cách đọc sketch là h trong bán kính ấy, trong khi **mọi** biến đổi của RGB nhỏ hơn r vẫn đọc là h, khi δ < μ. Nếu điều kiện này đúng, dùng một text h trong đúng hình học output baseline. Nếu không, dùng nguyên query baseline β = 30, k = 8. Điểm cuối luôn là cosine trực tiếp giữa một text đã chọn và embedding RGB gốc. Sai số so sánh là 10⁻¹⁰ radian. Không thêm hoặc trừ điểm vì hai phía chọn cùng danh từ.

Cho phép h vốn nằm ngoài top tám trên sketch. Điều đó kiểm tra khả năng sửa trường hợp tên đúng bị bước chuyển sang text loại sớm. Việc dùng chung đơn vị góc cho hai không gian CLIP là một giả thuyết cần được đo. Phương pháp chỉ nhận một danh từ và một bán kính từ phía RGB. Có thể tính một cặp hoàn toàn độc lập. Bản chấm full lưu đệm chi phí lặp lại của cùng một sketch và một danh từ. Nếu cận dưới từ đối thủ đứng đầu đã lớn hơn bán kính của chính RGB, có thể bỏ qua phép chiếu chính xác mà không đổi quyết định cho cặp đó.

## Đối chứng và điều kiện diễn giải

Chấm đủ baseline, quy tắc trên, một quy tắc chỉ cần h thuộc top tám, phiên bản yêu cầu đồng thời top tám và điều kiện bán kính, bản thay chi phí chính xác bằng biên đơn chặt nhất, và bản thay bán kính RGB bằng khoảng cách hai logit đầu chia √2 rồi đổi sang góc. Trên 1.024 sketch cố định, so với chỉ tin danh từ đứng đầu tuyệt đối của sketch, luôn dùng lời tự mô tả của RGB, và giữ nguyên mọi quyết định chuyển nhưng thay danh từ được chọn bằng hướng text khác có cùng góc với query ban đầu. Đo riêng tên đúng có trong top tám, ở ngoài top tám và vắng khỏi kho. Kiểm tra độc lập nhiều cặp, đặc biệt sát ngưỡng, để xác nhận bất biến khi chấm đơn lẻ. Dùng split và evaluator KD-SBIR đã khóa. Cả ba split đều đã được khảo sát.

Hình học vùng quyết định và phép tính bán kính cho một bộ phân loại prototype đã có tiền lệ. Đóng góp cần kiểm chứng ở đây là việc kết hợp hai phát biểu khác nhau trên hai miền bằng **một điều kiện tồn tại bán kính**, rồi dùng điều kiện này để chọn một query text thật cho SBIR, kể cả khi danh từ bị sketch bỏ ngoài top tám. Nếu quy tắc đơn giản kiểm tra top tám giải thích được mức tăng, chưa thể quy mức tăng ấy cho cơ chế bán kính. [Voráček và Hein, ICML 2022](https://proceedings.mlr.press/v162/voracek22a/voracek22a.pdf) · [PVSE, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Song_Polysemous_Visual-Semantic_Embedding_for_Cross-Modal_Retrieval_CVPR_2019_paper.pdf)
