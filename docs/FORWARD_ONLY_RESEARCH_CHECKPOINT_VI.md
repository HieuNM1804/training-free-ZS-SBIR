# Checkpoint: kiểm chứng prior art, chưa đạt contribution

Mục tiêu vẫn đang hoạt động: một cơ chế mới cho ZS-SBIR, tuyệt đối không gradient/training, toàn bộ thí nghiệm trên Kaggle offline, đạt khoảng +4–5 điểm mAP trên semantic baseline. Các đối chứng trong checkpoint này không đạt mục tiêu và không được gọi là contribution mới.

## Bằng chứng mới đã xác minh

| Đối chứng | Ext-1 ΔmAP | Ext-2 ΔmAP | Quyết định |
|---|---:|---:|---|
| uCLIP adaptation: 16 stochastic visual forwards, mean posterior | -1,9648 | -1,6949 | Dừng, novelty thấp |
| TraceCLIP contribution readout gộp toàn ảnh, thay cả hai phía | -5,7237 | -6,5861 | Dừng, novelty thấp |
| Dictionary 601 từ được render qua visual encoder | -34,8030 | -31,1800 | Dừng, diagnostic |

Cùng pilot 768 query seed 42, full gallery, CLIP ViT-B/32 hiện có. Mỗi thí nghiệm chạy song song hai GPU T4 cho hai split. Hash parameter trước/sau bất biến; eval/inference_mode và không gradients. Replay per-query AP/P sai số 0. Không đánh giá TU, không chọn cấu hình bằng oracle, không tune tiếp sau gate âm.

Nguồn và kết quả chi tiết: [stochastic routing](STOCHASTIC_ROUTING_RESULTS_VI.md), [contribution readout](CONTRIBUTION_READOUT_RESULTS_VI.md), [visual word dictionary](VISUAL_WORD_DICTIONARY_RESULTS_VI.md). Commits local `66c02fc`, `eb719ac` và `da925c7`; không push. Dictionary chữ nhận dạng đúng từ top-1 khoảng 95–97% nhưng thất bại cho retrieval. Không đồng nhất OCR identity với semantic geometry phù hợp cross-domain.

## Rà lại nhánh cũ

`hidden-moment-transfer/research/moments/intervention.py` đã triển khai chuyển mean/std kiểu AdaIN ở các block 0, 3, 6, 9 bằng thống kê gallery. Không coi việc thay tên thành normalization alignment là một cơ chế chưa thử. `causal-noun-context/research/noun_context/text_intervention.py` đã thử thay trạng thái noun trong text tower giữa prompt miền. `paired-prompt-head-intervention` đã có hướng giảm ảnh hưởng depiction prompt bằng can thiệp head; không coi prompt sensitivity riêng nó là novelty mới.

Các dữ kiện này chỉ loại các biến thể thực sự đã chạy. Không suy rộng thành chứng minh mọi normalization, text intervention hoặc head mechanism đều thất bại.

## Prior art bổ sung và kiểm tra ràng buộc

- [TraceCLIP, 2026](https://arxiv.org/abs/2607.26107): đóng góp patch→CLS và dense reconstruction là prior art. Pilot mới chỉ dùng readout từ phương trình 1–2 và phép gộp toàn ảnh; không tái lập full segmentation pipeline.
- [SamplingTAR, ECCV 2026](https://arxiv.org/html/2607.02494v1): phần introduction và information-flow attribution nêu rõ dùng gradient để xác định circuit. Không triển khai pipeline này, dù tên bài dùng training-free.
- [Label-Free Localization and Test-Time Suppression of CLIP's Typographic Circuits, 2026](https://arxiv.org/abs/2611.01513): dùng head-decomposed sparse dictionary learning. Không phù hợp ràng buộc không training; không thêm dictionary checkpoint khác.
- [TIE, 2026](https://arxiv.org/html/2610.32407v1): điều khiển token embedding trong conditional text-to-image generation. Không phải bằng chứng phương pháp retrieval SBIR và không mang các thành phần diffusion sang protocol hiện tại.

## Giới hạn và trạng thái

Chưa có ứng viên mới vượt đồng thời novelty và hiệu quả. Oracle stochastic cao chỉ là upper bound dùng nhãn, không cung cấp thuật toán chọn draw. Phân rã native thành phần riêng không mặc nhiên sửa cross-domain gap. Không có cơ sở để ghép hai đối chứng âm với weighting, fusion hoặc neighbor smoothing rồi tuyên bố một nguyên lý mới.

Hướng nghiên cứu kế tiếp chưa khóa. Cần một giả thuyết nhận dạng được lỗi cross-domain cụ thể, có đối chứng phân biệt nội dung với nuisance mà không dùng gradient hay nhãn trong thuật toán. Không mở lại các phương pháp đã fail chỉ bằng đổi tên. Giữ trạng thái goal active; không đánh dấu complete hoặc blocked.
