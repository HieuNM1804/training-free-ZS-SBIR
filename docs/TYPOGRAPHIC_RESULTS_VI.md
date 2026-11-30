# Tương tác chữ–hình: không qua kiểm chứng tiền đề

**Quyết định:** dừng cấu hình đã định trước, novelty thấp. Primary giảm 8,0233/13,2846 điểm mAP ở Ext-1/Ext-2 và kém cả additive-null. Không đảo dấu score, tune layout/font hoặc fusion sau kết quả âm; không chạy TU. Mục tiêu contribution mới +4–5 điểm chưa đạt.

| Cấu hình | Ext-1 mAP | Ext-2 mAP@200 |
|---|---:|---:|
| Baseline đầy đủ | 75,3171 | 71,1520 |
| Baseline cùng 16 khái niệm | 74,6323 | 70,6178 |
| Ảnh đã đặt vào khung | 73,0211 | 67,8216 |
| **Tương tác factorial** | **67,2938** | **57,8674** |
| Additive embedding null | 71,1103 | 62,0096 |
| Tương tác với chữ đảo | 64,0851 | 53,3500 |

256 query seed 42 mỗi split, full gallery 17.100/12.552 ảnh. Cùng 601 khái niệm và 16 nominees lấy từ baseline không dùng nhãn. Sketch được đặt 192x192 phía trên canvas 224x224, chữ ở strip dưới 32 pixel. Chỉ lật sketch, giữ chữ đọc được. Điểm primary là âm của tương tác đã đăng ký trước, nhân 100 và softmax trên cùng nominees. Không lấy kết quả dương của dấu ngược để chọn lại giả thuyết.

CLIP nhận dạng đúng tên của word strip 97,0050%; chữ đảo 11,6473%. Có tín hiệu đọc chữ nhưng điều đó không đủ tạo một score hợp lệ cho semantic retrieval. Primary tốt hơn chữ đảo không chứng minh cơ chế có ích: nó vẫn kém baseline cùng support, ảnh cùng framing và additive null. Các đối chứng tách được mất thông tin do support/framing khỏi phần mất thêm của interaction. Chưa có bằng chứng cho giả thuyết semantic redundancy theo dấu subadditive trong cấu hình này.

Nguồn động lực là [Multimodal neurons, OpenAI](https://openai.com/index/multimodal-neurons/). Không tuyên bố ảnh chữ, factorial subtraction hoặc prompt rendering là mới; cũng không suy từ hiệu ứng Stroop ở người sang CLIP.

Mọi render, inference và evaluation chạy trên Kaggle offline hai T4. Eval/inference_mode, requires_grad false; hash parameters trước/sau bất biến. Replay AP/P từng query của năm điều kiện khớp 0 ở cả hai split. Nominees và support được dựng lại từ cache, khớp chính xác. Blank interaction sai số 6,855e-7; permutation error 0; singleton posterior error 1,163e-6. FP32, TF32 tắt. Không gradient, optimizer hay training.

[Verification](results/typographic-interaction/verification.json), [Ext-1](results/typographic-interaction/sketchy_1.json), [Ext-2](results/typographic-interaction/sketchy_2.json). Nguồn thực thi, font/strip hashes, logs và tensors từng query lưu cùng thư mục; posterior lớn ở Kaggle. Archive SHA-256 `895753b6f8331eb0835c6fdb3be10812319cad844448d43685dfec31a1019008`. Encoding gồm loading/checks 63,57/58,47 giây; không coi là benchmark latency thuần.
