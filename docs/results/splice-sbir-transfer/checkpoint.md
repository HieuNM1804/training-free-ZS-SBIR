# SpLiCE trên tài nguyên SBIR đã duyệt

Theo yêu cầu mở rộng mục tiêu, lượt này triển khai một prior art trước rồi thử một mở rộng xuyên miền. SpLiCE, NeurIPS 2024, dùng hệ số khái niệm thưa không âm để tái dựng embedding CLIP. Mã ADMM tác giả được giữ tại commit cố định và được đối chiếu với bộ giải batched. [SpLiCE](https://proceedings.neurips.cc/paper_files/paper/2024/hash/996bef37d8a638f37bdfcac2789e835d-Abstract.html)

| Cấu hình, penalty 0,1 | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic hiện tại | 75,35 / 77,10 | 72,69 / 71,09 |
| SpLiCE, 601 từ, dictionary chung | 69,35 / 75,06 | 68,14 / 66,06 |
| 601 từ, phân rã drawing rồi tái dựng photo | 71,24 / 76,72 | 70,07 / 68,09 |
| SpLiCE, 20.931 từ, dictionary chung | 65,90 / 73,01 | 64,36 / 62,31 |
| 20.931 từ, phân rã drawing rồi tái dựng photo | 68,67 / 75,64 | 68,57 / 66,06 |

Full unseen gồm 14.179 sketch với 17.100 ảnh ở Ext-1 và 12.694 sketch với 12.552 ảnh ở Ext-2. Mọi lượt dùng CLIP ViT-B/32, seed 42 và hai T4 của Kaggle. Bản 601 từ còn thử penalties 0,025, 0,05, 0,25, truy hồi bằng hệ số và đưa embedding tái dựng qua Semantic. Các lựa chọn đều nằm trong báo cáo đầy đủ. Mức 0,1 được khóa cho kiểm tra từ điển lớn. TU chưa được chấm cho SpLiCE vì các kết quả Sketchy còn dưới đối chứng.

Đây là bản chuyển phương pháp sang từ điển Open Images đã duyệt và mean gallery không nhãn, có khác tài nguyên paper. Phần paired là giả thuyết giữ cùng hệ số nội dung qua hai dictionary. Nó cải thiện bản chung ở cả hai kích thước từ điển nhưng vẫn chưa vượt Semantic hoặc đạt cải thiện mục tiêu. Thay mean của sketch bằng chênh mean drawing–photo làm điểm giảm thêm.

Woodbury giữ nguyên hệ tuyến tính ADMM, đổi cách giải để phù hợp từ điển lớn. Điều kiện dừng đã được hiệu chỉnh và công khai. KKT tối đa của các batch đầy đủ là 9,87e-5. Kiểm tra 32 ảnh với 4.000 bước cho chênh objective tối đa 1,79e-7 và cosine tái dựng tối thiểu 0,99999964. Những kiểm tra này có phạm vi hữu hạn và không chứng minh mọi thứ hạng bất biến theo dung sai.

Phép nghịch đảo residual văn bản chạy riêng tìm được nhiều nghiệm thay thế có residual FP64 nhỏ dù cách xa trạng thái đầu vào thật. Điều này làm yếu phương án dùng riêng lỗi tái dựng để khôi phục nội dung. Các nghiệm đó có thể ngoài tập trạng thái của câu hợp lệ. Đây là chẩn đoán về solver, chưa phải kết quả retrieval. [Báo cáo nghịch đảo](../../../../text-residual-inverse-audit/docs/results/text-residual-inverse-audit/results.md)

Mục tiêu nghiên cứu vẫn chưa hoàn thành. Kết quả hiện tại chưa đủ để chọn SpLiCE hay bản paired làm contribution mới. Mã và artifact nằm ở research/splice-sbir-transfer và research/text-residual-inverse-audit. [Toàn bộ cấu hình](results.md) · [Giao thức](protocol.md) · [Nguồn và giấy phép](upstream.json) · [Kết quả theo query](full-results.zip) · [Mã phụ thuộc](dependency-snapshot.zip)
