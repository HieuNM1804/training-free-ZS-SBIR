# Stochastic routing: đối chứng prior art thất bại

**Kết luận:** không phát triển cấu hình này thành contribution. Trung bình 16 lần forward làm giảm mAP trên cả hai split; không vượt điều kiện pilot +2 điểm ở cả hai split đã đặt trước. Không tune dropout, không thêm confidence gate và không chạy TU. Mục tiêu method mới +4–5 điểm mAP vẫn chưa đạt.

Nguồn cơ chế: [Over the Top-1, UAI 2025](https://proceedings.mlr.press/v286/gomez25a.html), [mã MC dropout chính thức](https://github.com/lluisgomez/uCLIP/blob/main/eval_mscoco.py). Đây là adaptation forward-only có **novelty thấp**, không phải tái lập đầy đủ: chỉ visual tower ngẫu nhiên, 16 draws thay vì 50, và đánh giá retrieval SBIR thay vì uncertainty/selective rejection. Không dùng nhánh adversarial có gradient.

## Thiết lập và giả thuyết

Giả thuyết kiểm chứng: trung bình semantic evidence qua các đường attention ngẫu nhiên có thể giảm phụ thuộc của sketch vào một lần định tuyến bất lợi. Bernoulli dropout p=0.2 áp dụng vào attention probabilities của 12 visual blocks; xác suất giữ được chia 0.8. Toàn bộ modules vẫn eval, parameters bị khóa, tất cả phép tính trong inference_mode. Không optimizer, backward hay gradient. Text bank 601 concepts và gallery gốc không đổi.

Chạy hoàn toàn trên hai T4 của phiên Kaggle offline. Mỗi split 768 query seed 42, toàn bộ gallery: 17.100 ảnh Ext-1 và 12.552 ảnh Ext-2. Query original và flip độc lập; mask seed theo query ID, draw, view và layer. FP32, TF32 tắt. Mean embedding được chuẩn hóa lại trước softmax; primary là mean posterior, không có chuẩn hóa này. Ext-1 mAP all; Ext-2 mAP@200 theo evaluator đã audit.

| Cấu hình | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic cache baseline | 76.4591 | — | 71.6336 | — |
| Native FP32 replay | 76.4637 | +0.0046 | 71.6202 | -0.0134 |
| Mean posterior, 1 draw | 71.1378 | -5.3213 | 66.5363 | -5.0973 |
| Mean posterior, 4 draws | 73.9261 | -2.5330 | 68.4667 | -3.1669 |
| **Mean posterior, 16 draws** | **74.4943** | **-1.9648** | **69.9387** | **-1.6949** |
| Mean embedding, 16 draws | 73.7312 | -2.7279 | 68.4502 | -3.1833 |
| Oracle chọn draw bằng nhãn, không deployable | 83.3244 | +6.8653 | 86.0264 | +14.3929 |

Class bootstrap 10.000 lần của Δ primary: Ext-1 CI95 [-2.9747, -0.9684]; Ext-2 [-3.1734, -0.3379]. Đây là bất định trên mẫu pilot, không phải kết quả full benchmark hay nhiều seed. Encoding 114.52/106.04 giây mỗi GPU gồm loading và checks; evaluation 34.45/6.66 giây. Đây không phải latency benchmark thuần inference.

## Giới hạn suy luận

Dropout có mean giữ nguyên attention probabilities tại một block khi condition trên đầu vào; điều đó không đảm bảo embedding hoặc posterior cuối mạng không chệch vì các block sau phi tuyến. Cải thiện từ 1 lên 16 draws phản ánh giảm biến thiên, chưa chứng minh hội tụ về baseline hay hiệu quả cross-domain. Không suy rộng thất bại này thành phủ định toàn bộ uCLIP hoặc mọi xác suất dropout.

Oracle cao không xác nhận giả thuyết averaging và không phải bằng chứng novelty. Việc dùng nhãn chọn draw không hợp lệ cho retrieval. Muốn phát triển hướng chọn latent route cần một nguồn bằng chứng độc lập có nguyên lý nhận dạng; thí nghiệm này chưa cung cấp nguồn đó.

## Kiểm chứng và artifacts

Zero-dropout identity sai số 0; kiểm tra mask đổi batch/thứ tự khớp bit; feature permutation error 0 và singleton error <2.43e-7. Công thức dropout trực tiếp so với hook sai số 7.16e-7. Hash parameters trước/sau không đổi, toàn bộ modules eval và không có gradients. Native-cache feature sai số tối đa 0.00383; mức lệch mAP native nhỏ đã báo riêng.

Replay primary từ features lưu tại Kaggle cho AP và precision sai số 0 ở cả hai split. Source manifest và evidence SHA-256 đã xác minh; archive SHA-256 `d63a60bb3514b13b9502fde47e36755bae26add4bc3ede2eab77ceb760811863`. [Artifacts](results/stochastic-routing/verification.json) gồm per-query AP/P, query indices, configs, logs, nguồn thực thi và kiểm chứng. Feature tensors lớn giữ tại `/kaggle/working/clip-rank/stochastic-routing-control/`, không tải về chạy local.
