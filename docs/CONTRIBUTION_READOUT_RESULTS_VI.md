# Đối chứng đọc đóng góp patch→CLS: không đạt

**Kết luận:** dừng adaptation này, không tune hoặc chạy TU. Trên pilot 768 query mỗi split và toàn bộ gallery, primary giảm **5,7237 điểm mAP ở Ext-1** và **6,5861 điểm ở Ext-2**. Đây là đối chứng novelty thấp theo một thành phần của [TraceCLIP](https://arxiv.org/abs/2607.26107), không phải tái lập segmentation hay method mới.

Đọc đóng góp từ 49 patch vào CLS attention cuối, bỏ phần bias đúng theo readout đã định nghĩa; gộp thành vector rồi qua text bank 601 concepts. Không sửa attention, không thêm trọng số hoặc fusion. Checkpoint OpenAI ViT-B/32 được khóa; chỉ forward trong inference_mode, mọi module eval, mọi parameter requires_grad false. Chạy hai GPU T4 trong Kaggle offline.

| Cấu hình | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic baseline cache | 76,4591 | — | 71,6336 | — |
| Native forward lại | 76,4618 | +0,0027 | 71,6311 | -0,0025 |
| **Đóng góp patch ở cả hai phía** | **70,7354** | **-5,7237** | **65,0474** | **-6,5861** |
| Chỉ thay query | 73,5519 | -2,9072 | 66,9545 | -4,6791 |
| Chỉ thay gallery | 72,7176 | -3,7415 | 69,5353 | -2,0983 |

Class bootstrap 10.000 lần cho primary Δ: CI95 Ext-1 [-8,9397; -2,3806], Ext-2 [-11,8874; -1,4775]. Hai phía đều có thể mất thông tin hữu ích khi đọc riêng contribution; phía nào giảm mạnh hơn phụ thuộc split. Kết quả không chứng minh residual hoặc MLP luôn có ích, và không bác bỏ TraceCLIP cho tác vụ/backbone khác. Phép gộp toàn ảnh ở đây không triển khai affinity reconstruction hay topology gate của bài gốc.

Kiểm chứng decomposition có sai số tối đa 4,77e-6 so với attention native khi cộng lại các bias và CLS source bị tách. Hash parameter trước/sau không đổi. Feature native-cache không đồng nhất tuyệt đối: sai số max sketch 0,00383, photo 0,06067; vì vậy báo native retrieval riêng, không tuyên bố identity với cache. Chênh mAP native so với baseline dưới 0,003 điểm ở cả hai split, nhỏ hơn nhiều mức suy giảm primary.

Phát lại primary từ posterior đã lưu cho per-query AP/P sai số 0, query indices và labels evaluator khớp, source và evidence hashes khớp. Encoding gồm loading/checks: 71,10 giây Ext-1 và 52,10 giây Ext-2; evaluation 8,03/2,40 giây. Không coi đây là benchmark latency thuần.

Artifacts: [verification](results/contribution-readout/verification.json), [Ext-1](results/contribution-readout/sketchy_1.json), [Ext-2](results/contribution-readout/sketchy_2.json). Per-query tensors và nguồn thực thi được lưu cùng thư mục. Posterior tensors lớn giữ tại Kaggle `/kaggle/working/clip-rank/contribution-readout-control/`. Archive SHA-256: `1afa90634c1161ae17bc52d6a08d8e3bfeb9befe4e8786f894b4f563881dd1ee`.

Mục tiêu contribution mới tăng 4–5 điểm mAP vẫn chưa đạt. Không nâng đối chứng này thành novelty claim.
