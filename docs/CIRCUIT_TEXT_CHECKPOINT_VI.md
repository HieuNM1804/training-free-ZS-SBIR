# Checkpoint circuit và text readout

Mục tiêu vẫn chưa đạt: chưa có method độc lập đủ novelty và cải thiện khoảng 4–5 điểm mAP. Lượt này tạo bằng chứng thực nghiệm mới; không phải chỉ chờ hoặc nhắc lại trạng thái. Không ứng viên nào được chọn làm contribution, không chạy TU sau gate thất bại.

| Đối chứng chính | Ext-1 ΔmAP | Ext-2 ΔmAP@200 | Kết luận |
|---|---:|---:|---|
| Loại bốn head có tác dụng đọc chữ | -1,1850 | -1,0922 | Dừng |
| Thêm ba EOS, đọc EOS cuối | -0,0028 | -0,0256 | Dừng |
| Đọc riêng đóng góp noun→EOS | -9,1780 | -14,6993 | Dừng |

Ba pilot dùng 768 query seed 42 mỗi split, full gallery, cùng OpenAI CLIP ViT-B/32 và 601 concept. Toàn bộ inference, tính toán và chấm điểm trên Kaggle offline, hai T4. Local chỉ source, truyền job, kiểm tra checksum và lưu artifact. Không gradient, optimizer hoặc training; parameters khóa, eval/inference_mode và hash trước/sau không đổi.

## Bằng chứng cơ chế và giới hạn

Head được chọn bằng tác động forward-only trên 64 từ công khai, trước scoring SBIR. Trên 537 từ giữ lại, nhận dạng top-1 giảm 94,23% xuống 59,59%, trong khi nhóm ngẫu nhiên cùng tầng còn 91,81%. Có bằng chứng vai trò đọc chữ, nhưng không có bằng chứng loại circuit này sửa lỗi sketch. Không dùng đối chứng ngẫu nhiên suy yếu để tuyên bố cải thiện so baseline. [Báo cáo](LEXICAL_CIRCUIT_RESULTS_VI.md), commit `88b4bd4`.

Repeated EOS giữ nguyên EOS đầu theo causal mask nhưng không tăng mAP. Zero-padding cùng vị trí kém rõ. Không đồng nhất số query được cải thiện với tăng mean AP. [Báo cáo](POST_EOS_RESULTS_VI.md), commit `bf65deb`.

Noun contribution kém cả all-source contribution. Raw contribution không phải attribution chính xác xuyên LayerNorm. Lần chạy ban đầu dừng vì 14 tên có dấu ngoặc bị BPE gộp `).`; đã lưu nguồn/log thất bại, sửa span theo token thực tế rồi kiểm chứng lại. [Báo cáo](NOUN_EOS_RESULTS_VI.md), commit `b493bec`.

## Tính tái lập và quyết định

Replay toàn bộ per-query AP/P của các cấu hình đã báo đều sai số 0. Kiểm chứng head selection, additive decomposition, causal-prefix identity và source/evidence hashes được lưu trong từng thư mục results. Đây là pilot một seed, không phải full benchmark hay chứng minh phủ định toàn bộ prior art.

Các nhánh branch-conditioned-query-readout, rival-context-readout, causal-noun-context và hidden-moment-transfer đã được đọc lại để tránh lặp cơ chế cũ. Không mở lại stochastic-routing bằng confidence gate trái với protocol đã dừng. Không gộp các đối chứng âm thành một tập tricks.

Hướng mới chưa được khóa. Khoảng trống cần giải quyết vẫn là nhận diện bằng chứng nội dung hữu ích xuyên miền khi quan sát sketch thiếu thông tin; chỉ loại component, đọc token khác hoặc phân rã vector chưa cung cấp cơ chế đó. Giữ goal active và giữ nguyên mục tiêu đầy đủ.

## Audit theo tầng và đối chứng oracle

[Audit layer separability](LAYER_SEPARABILITY_RESULTS_VI.md) dùng 768 sketch/2.048 photo original-view mỗi split, 32 cặp cùng lớp/khác lớp cho mỗi anchor. Đây là diagnostic có nhãn ở evaluator, không phải benchmark mAP. Semantic vượt toàn bộ 24 readout CLS/patch-mean và native visual trên bốn hướng ở cả hai split. Independent FP64 replay của 32 anchor đầu mỗi hướng, toàn bộ 26 representation, có sai số win-rate 0. Không tuyên bố full replay từ kiểm tra subset này.

Trên các cặp sketch→photo semantic sai, oracle chọn readout bằng nhãn sửa 96,0514%/93,8392% lỗi. Đối chứng đảo chung dấu margin của mọi readout theo từng cặp có kỳ vọng chính xác 96,8320%/94,5530%. Oracle quan sát không vượt kỳ vọng null này. Đây là bằng chứng rằng trần chọn tầng cao có thể xuất hiện chỉ do bất đồng giữa nhiều readout, chưa cung cấp cơ chế chọn được đáp án đúng. Không suy ra mọi readout vô ích hoặc gắn kết quả này với mAP full gallery. Commits `f04d568` và `54df7de`.

Rà lại nhánh spectral-object-retrieval xác nhận đã có TokenCut và đối chứng vị trí; pipeline cũ còn kết hợp smoothing/fusion nên không dùng làm chứng minh phủ định mọi foreground method. FGA-CLIP mới chỉ tìm được mô tả, trang toàn văn trả 403; chưa triển khai từ mô tả tìm kiếm. Những phương pháp cần DINOv2 hoặc prompt learning không được đưa vào phiên offline hiện tại.

[Kiểm tra integrity cuối](results/layer-separability/final-integrity.json) xác minh lại manifest nguồn và evidence hashes cho cả bốn nhóm thí nghiệm của lượt này. Lúc kiểm tra chỉ còn tiến trình notebook PID 50 giữ bộ nhớ GPU; không có pilot còn chạy. Features, posterior banks và tensors lớn vẫn ở Kaggle, không có numerical work local. Chưa đạt mục tiêu method mới +4–5 mAP và không đánh dấu goal complete.
