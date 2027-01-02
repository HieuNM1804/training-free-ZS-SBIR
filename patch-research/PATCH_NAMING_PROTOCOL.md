# Photo sai có khiến sketch đổi tên?

[Ảnh cùng lớp](TRANSFER_CONTROL_RESULTS.md) giúp chọn patch. [NegLabel](https://proceedings.iclr.cc/paper_files/paper/2024/hash/40eff1670d6b08bb1bda48b0c5f30110-Abstract-Conference.html) gợi ý so với tên đối thủ. [FreeCP](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf) đặt vấn đề mơ hồ giữa lớp. Chỉ hậu kiểm sau chấm.

Trên [cặp sát điểm](TRANSFER_CONTROL_PROTOCOL.md), hỏi cùng hai tên thật ở FP, Q, patch sketch do photo đúng hoặc sai chọn. Đo ngược chiều trên photo. Loại tên thiếu, mỗi nguồn một phiếu. So cả khi Q đúng và sai.

Trên toàn mẫu sát điểm, không dùng tên thật khi tính điểm. So FP, P376, cực đại patch, độ trùng phân bố từ giữa patch đã chọn và Q, B. Chỉ ưu tiên nếu CI95 vượt 50% ở cả hai split.
