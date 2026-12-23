# Prior art và giới hạn novelty của các can thiệp CLIP

Ngày đọc: 30/11/2026. Đây là khảo sát phục vụ chọn cơ chế; không tuyên bố đã bao phủ toàn bộ literature. Truy cập web ở máy điều phối, còn mọi thí nghiệm chạy trên Kaggle offline.

| Họ cơ chế | Nguồn chính | Liên quan và giới hạn |
|---|---|---|
| Semantic inversion và domain conversion | [FreeDom, WACV 2025](https://arxiv.org/abs/2412.03297) | Chuyển ảnh thành mô tả qua bộ nhớ ảnh/từ rồi đưa sang miền đích. Dùng feedback hoặc đổi prompt không tự tạo novelty mới. |
| Đồ thị không nhãn | [ZLaP, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Stojnic_Label_Propagation_for_Zero-shot_Classification_with_Vision-Language_Models_CVPR_2024_paper.html) | Label propagation khai thác cấu trúc ảnh. Repo đã có nhiều graph, diffusion, 64-NN; cải thiện bằng truyền nhãn ngầm chưa giải thích cross-domain. |
| Dense feature surgery | [ClearCLIP, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6346_ECCV_2024_paper.php), [CLIP Surgery](https://arxiv.org/abs/2304.05653) | Sửa đường attention/residual để lấy đặc trưng cục bộ. Không thể suy từ segmentation sang retrieval; pilot xóa MLP riêng từng block đều không vượt baseline trên cả hai split. |
| Bộ nhớ phụ trong ViT | [Test-time registers, NeurIPS 2025](https://arxiv.org/abs/2506.08010) | Chuyển hoạt hóa neuron sang token bộ nhớ để giảm artifact. Audit ViT-B/32 hiện tại không thấy ratio norm >3 trong mẫu kiểm tra; đây là giới hạn của giả thuyết outlier, không phải tái lập toàn paper. |
| Phân rã neuron và circuit | [Second-order lens, ICLR 2025](https://arxiv.org/abs/2406.04341), [Dyslexify](https://arxiv.org/abs/2508.20570) | Neuron ảnh hưởng đầu ra qua các attention head phía sau; có prior art định vị và vô hiệu hóa circuit. Can thiệp sâu chỉ là điều kiện thực thi, không tự đồng nghĩa với novelty. |
| Sparse concept recovery | [SpLiCE, NeurIPS 2024](https://arxiv.org/abs/2402.10376) | Khôi phục hệ số khái niệm thưa bằng bài toán tái tạo embedding. Bản thích nghi dùng 601 từ và mean gallery đã hội tụ nhưng giảm điểm; không phải tái lập cấu hình từ điển gốc. |
| Phân rã projector | [IsoCLIP, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Magistri_IsoCLIP_Decomposing_CLIP_Projectors_for_Efficient_Intra-modal_Alignment_CVPR_2026_paper.html) | Repo đã khảo sát projector. Đổi hệ trục hoặc loại anisotropy không đủ độc lập nếu chỉ thay metric. |

Các hướng patch matching, partial transport và contour được khảo sát để hiểu lịch sử nhưng không phát triển tiếp sau yêu cầu loại edge của người dùng. Các phương pháp cần backbone, mô hình phụ hoặc gradient khác protocol chưa được chạy.
