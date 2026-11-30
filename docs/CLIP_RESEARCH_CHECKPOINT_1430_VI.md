# Checkpoint CLIP đóng băng, 30/11/2026

Mục tiêu method mới có contribution độc lập và tăng khoảng 4–5 mAP vẫn chưa đạt. Florence đã dừng theo phản hồi của người dùng. Các thử nghiệm trong checkpoint này chỉ dùng CLIP B/32, dữ liệu/WordNet đã có trên Kaggle, không gradient hay training. Mọi tính toán và kiểm chứng thực nghiệm chạy trên Kaggle offline; local chỉ đọc/sửa nguồn, chuyển job và lưu artifact. Không push.

## Bằng chứng mới

| Phép kiểm tra | Kết luận |
|---|---|
| [Lexical centroid](LEXICAL_CENTROID_RESULTS.md), 256 query/split, full gallery | Cả tên đơn và tên kèm định nghĩa WordNet đều giảm mạnh. Biến thể tốt nhất vẫn thấp hơn baseline 11,7–15,9 mAP. Đây chỉ là chuyển một thành phần của CaSED, không phải tái lập đầy đủ. |
| [Giới hạn ghép một–một](MATCHING_CAPACITY_RESULTS.md), toàn bộ mẫu | Với các phân hoạch cố định, oracle ghép một–một chỉ ưu tiên được 55,06/46,07/53,60% cặp cùng lớp. Đây là giới hạn coverage, không phải trần mAP hay kết quả method. |
| [Shared-concept agglomeration](SHARED_CONCEPT_RESULTS.md), 768 query/split | Suy luận chung và riêng có AP bằng nhau trên Sketchy; TU chỉ +0,000499 điểm. Bayes factor đồng nhất với log tích vô hướng posterior cộng hằng số. Posterior gần một-hot, nên chưa có nguyên lý semantic độc lập. |
| [Categorical agglomeration](CATEGORICAL_CONCEPT_RESULTS.md), 768 query/split | Cho nhóm một phân phối khái niệm thay vì một từ vẫn không tạo lợi ích riêng: joint so với independent -0,957/-0,005/+0,059 mAP. |

Tăng điểm so với baseline trong hai đối chứng gộp nhóm không chứng minh sửa được cross-domain: đối chứng suy luận riêng hoặc hoán vị vẫn giữ phần lớn/toàn bộ lợi ích. Không chạy full hay sweep tham số để nâng các đối chứng này thành contribution.

## Prior art đọc thêm và ranh giới

- [CaSED, NeurIPS 2023](https://arxiv.org/abs/2306.00917): tìm caption, tạo centroid và kết hợp xác suất image–text/text–text. Đối chứng WordNet chỉ kiểm tra centroid; khác kho dữ liệu và không có toàn bộ pipeline.
- [Unsupervised Cluster Matching, AAAI 2013](https://ojs.aaai.org/index.php/AAAI/article/download/8558/8417): đã có mô hình biến ẩn ghép nhiều–nhiều. Bản gốc học phép chiếu bằng stochastic EM, không được chạy trong protocol này. Bỏ ràng buộc một–một tự nó không mới.
- [Frolic, NeurIPS 2024](https://arxiv.org/abs/2410.19294): paper nêu dùng InMaP để căn chỉnh. Repo tác giả tại commit a42343948b7fa45dcf3a60602e5c894edaa956ff gọi image_opt từ utils chưa phát hành, nên chưa đủ để xác minh toàn bộ pipeline. Không tuyên bố đã tái lập hay đã chứng minh toàn bộ Frolic vi phạm ràng buộc.
- [CDPS, ECCV 2026](https://groups.inf.ed.ac.uk/vico/assets/pdf/Ye26.pdf): dùng nhãn few-shot để chọn patch theo tính nhất quán trong lớp và phân biệt giữa lớp, sau đó ghép với điểm text. Không chuyển trực tiếp kết quả few-shot đó thành bằng chứng cho ZS-SBIR không nhãn. [Mã tác giả](https://github.com/VICO-UoE/CDPS).

Không có method mới được chọn tại checkpoint này. Những kết quả âm chỉ giới hạn các cấu hình đã kiểm tra; chúng không chứng minh bài toán bất khả thi. Cần một giả thuyết khác về thông tin bị mất giữa sketch và photo, với phép kiểm tra phân biệt được cơ chế mới khỏi gộp nhóm hoặc đổi similarity.
