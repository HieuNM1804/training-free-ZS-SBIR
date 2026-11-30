# Hai quan sát gallery không đủ dư địa trên pilot Ext-1

**Quyết định:** không phát triển riêng họ chọn/trộn hai posterior ảnh gốc và ảnh lật thành contribution. Trung bình hai view tăng rất ít; ngay cả cận dùng nhãn ở Ext-1 chỉ tăng khoảng 1,84 điểm, dưới mục tiêu 4–5 điểm. Đây là diagnostic, không phải method mới hoặc kết luận trên mọi augmentation.

| Cấu hình | Ext-1 mAP | Ext-2 mAP@200 |
|---|---:|---:|
| Semantic cache baseline | 76,4591 | 71,6336 |
| Gallery gốc encode lại | 76,4570 | 71,6482 |
| Gallery lật | 76,3551 | 71,9930 |
| Trung bình hai posterior | 76,5996 | 71,8758 |
| Chọn view bằng nhãn, không deployable | 78,3002 | 74,6145 |
| Cận trên có xử lý tie/cutoff | 78,3002 | 75,8647 |

768 query seed 42 mỗi split, full gallery 17.100/12.552 ảnh. Query vẫn dùng posterior original/flip hiện có. CLIP ViT-B/32, 601 concept và evaluator không đổi. Họ được chặn gồm mọi lựa chọn hoặc tổ hợp lồi riêng từng ảnh của **hai posterior cố định**, giữ query và semantic dot. Cận không áp dụng cho normalize lại, thêm quan sát, đổi text bank hoặc thuật toán ngoài họ này.

## Cận và mẫu số AP@200

Full AP được chặn bằng cách cho positive điểm lớn nhất và negative điểm nhỏ nhất, xử lý tie ưu tiên positive. Ở Ext-2, mẫu số là số positive trong top-200 nên cần xét mọi prefix positive. Cận đầu tiên cho phép bỏ positive tùy ý đạt 80,6231, quá lỏng. Ràng buộc số positive tối thiểu có thể có trong top-200 giảm cận còn 75,8647, tức +4,2166 điểm so gallery gốc encode lại. Cận này chưa chứng minh có thuật toán đạt được hoặc loại được mục tiêu 4 điểm ở Ext-2. Ext-1 mới là căn cứ dừng họ hai-view trên pilot.

## Kiểm chứng và giới hạn

Mọi inference/số học/evaluation chạy trên Kaggle offline hai T4, eval/inference_mode, parameters khóa và không gradient/training. Assertions hash trước/sau đã qua trước khi lưu features. Ext-1 không lưu được giá trị hash/duration vào report vì assertion scoring dừng sau đó; không điền giả thông tin bị thiếu. Ext-2 có hash trong report.

Assertion yêu cầu cận bằng oracle trong 2e-6 AP bị chặn ở query có tie: max gap 2,0266e-6. Đã lưu bản nguồn/log trước sửa ở `scoring-v1`, bỏ yêu cầu bằng nhau không cần thiết và chỉ chấm lại features, không encode lại. Cận vẫn phải bao phủ các cấu hình thực tế. Native-cache feature max error 0,06067 nên bảng báo native replay riêng.

Replay AP/P cả bốn cấu hình và hai split sai số 0. Cận thô được kiểm tra trên 512 lựa chọn hữu hạn; cận siết thêm qua 512 cấu hình, gồm tie, không vi phạm. Đây là kiểm chứng implementation hữu hạn, không thay cho lập luận cận trong protocol. Ví dụ synthetic cho thấy đưa thêm positive vào top-200 giảm AP từ 1 xuống 0,91409.

[Replay](results/gallery-mirror/verification.json), [cận siết](results/gallery-mirror/constrained-bound.json), [vét cạn](results/gallery-mirror/constrained-verification.json). Features/posteriors lớn giữ tại Kaggle. Archive SHA-256 `195f6c83a6156c0ddd83def7db3ee8fd25c65d01a82c918d3d01ddbb9d42477d`. Không chạy TU. Mục tiêu contribution độc lập +4–5 mAP vẫn chưa đạt.

## Kiểm tra toàn bộ Ext-1

Đã mở rộng phép tính cận sang **toàn bộ 14.179 query, 25 lớp**, vẫn cùng gallery 17.100 ảnh. Hai phần 7.090/7.089 query được kiểm tra index không trùng và không thiếu. Không thêm inference ảnh; dùng feature đã lưu. Đây là kiểm tra giới hạn của họ hai posterior, không phải một phương pháp được chọn bằng nhãn.

| Toàn bộ Ext-1 | mAP |
|---|---:|
| Semantic cache baseline | 75,348536 |
| Gallery gốc encode lại | 75,347287 |
| Trung bình hai posterior | 75,493786 |
| Cận lạc quan, positive ưu tiên khi tie | 77,098185 |

Mức tăng thực tế của trung bình hai view là **0,145250 điểm**. Mức tăng tối đa bị chặn ở **1,749649 điểm so với cache baseline**, hoặc 1,750898 so với ảnh gốc encode lại. Do đó mọi phương pháp chỉ chọn hoặc trộn lồi hai posterior cố định này, giữ query và semantic dot, không thể đạt +4 điểm mAP trên Ext-1 hiện tại. Kết luận không áp dụng cho các phép biến đổi ngoài họ đã nêu.

Evaluator KD gốc đã kiểm tra mọi query cho cả bốn điều kiện; sai số công thức AP lớn nhất 2,29374e-7. Với cận có tie lạc quan, kiểm tra yêu cầu cận không nhỏ hơn AP canonical của extreme assignment, không đồng nhất hai cách xử lý tie. [Bảng gộp đầy đủ](results/gallery-mirror/full-summary.json), [kiểm chứng toàn bộ bằng KD](results/gallery-mirror/full-canonical-summary.json). Các tensors full được giữ ở Kaggle, kèm SHA-256 trong reports.

Lần chạy full đầu dừng vì API `argsort` với `stable=True` yêu cầu `dim` là keyword. Đã lưu nguồn/log ở `full-api-failure`, xác nhận PID terminal, sửa đúng hai lời gọi rồi chạy lại từ features. Không thay score hay giao thức. Archive full canonical source/report/log SHA-256 `5184b0e6b8d1a442d14b6b737fc70d9469be4b7daec12dbbbad8f3734ad17bbf`.

Đã sao chép thêm tensors full về kho local: `full-summary.pt` chứa AP theo công thức và cận tie-lạc-quan; `full-canonical-merged.pt` chứa AP do KD tính trên toàn bộ query, cùng indices. File `full-per-query.zip` kích thước 657.058 byte có SHA-256 `25c513b5daa1425652b7293add44da28f74c081f1c64bbb34eec88c25167e23d`. Truyền sáu phần qua bridge, ghép và kiểm tra checksum bằng thao tác file; không chạy numerical evaluation local. Bản gốc vẫn giữ tại Kaggle.
