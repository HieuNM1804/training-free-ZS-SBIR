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
