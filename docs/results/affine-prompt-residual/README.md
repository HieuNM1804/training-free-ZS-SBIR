# Một hướng chung có giải thích được tác động của prompt?

[Phép thay nội dung tiền tố](../fixed-prefix-routing/paths.md) cho thấy vector value chiếm phần lớn thay đổi của cách gọi tên khi đổi câu. Nhưng năm token đầu ở mỗi câu có cùng trạng thái cho mọi danh từ. Chúng có thể chỉ tạo ra một hướng dịch chuyển chung trước chuẩn hóa. Nếu vậy, một phần tưởng là riêng từng tên có thể hoàn toàn do hệ số chuẩn hóa mà CLIP áp lên các vector khác nhau.

[Trager và cộng sự, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Trager_Linear_Spaces_of_Meanings_Compositional_Structures_in_Vision-Language_Models_ICCV_2023_paper.pdf) phân tích biểu diễn tổ hợp bằng các thành phần tuyến tính. Tách một vector trung bình của thuộc tính đã có tiền lệ. Ở đây kiểm tra cụ thể mô hình cộng tính tại đầu vào của lần chuẩn hóa cuối và đo xem hạng thay đổi qua đường nội dung hay qua hai mẫu số.

## Hai vị trí can thiệp

Dùng đúng `a drawing of a {t}.` và `a photo of the {t}.` với cùng 601 từ. Gọi Xᴅ và Xᴘ là hai bảng trạng thái token kết thúc câu sau block 12, trước LayerNorm cuối. Đặt M = (Xᴅ + Xᴘ)/2, Δ = Xᴘ − Xᴅ. Với mỗi phương án U, nạp M−U/2 và M+U/2 vào quy trình chuẩn hóa, chiếu, chuẩn hóa đơn vị của CLIP.

- U = Δ khôi phục hai bảng gốc.
- U = trung bình Δ trên 601 từ chỉ giữ thay đổi chung của prompt.
- U = Δ trừ trung bình chỉ giữ phần riêng từng tên.
- U = Δ của tên khác trong cùng nhóm số token. Một hoán vị cố định seed 42, không có tên nào giữ nguyên chỉ số. Tráo một lần chưa đủ để ước lượng biến thiên theo hoán vị.

Để phân biệt hiệu ứng sửa trước chuẩn hóa với hệ số riêng của từng phép tính, thực hiện một phép phân rã độc lập. Ở mỗi tên và miền, a là X đã trừ trung bình tọa độ, nhân gain của LayerNorm và chiếu tuyến tính. s là nghịch đảo căn của phương sai cộng epsilon, b là bias sau chiếu, h = sa+b. Đặt t là nghịch đảo độ dài của h và y=th là vector từ đơn vị. Δ trong công thức dưới là photo trừ drawing, ký hiệu ngang là trung bình hai miền, μ là trung bình Δa trên 601 tên.

```text
Δy = t̄ s̄ μ + t̄ s̄ (Δa−μ) + t̄ ā Δs + h̄ Δt
```

Đẳng thức này dùng Δ(uv)=ūΔv+v̄Δu hai lần. Bốn số hạng gồm thay đổi chung, phần riêng theo tên, thay đổi tỷ lệ do LayerNorm và thay đổi tỷ lệ do chuẩn hóa L2. So thêm hai đường chấm chỉ dùng hai số hạng đầu hoặc hai số hạng cuối để thay đổi logit quanh cùng trung điểm. Không chuẩn hóa lần nữa ở đây vì mục tiêu là đo trực tiếp ảnh hưởng của các số hạng đã tách. Cộng cùng một vector vào mọi tên sau chuẩn hóa đơn vị không làm đổi xác suất từ.

Trừ trung bình 601 logit của mỗi ảnh để đo phần có thể thay đổi softmax. Tỷ lệ của một thành phần được tính bằng tổng tích vô hướng với thay đổi toàn phần chia cho tổng bình phương thay đổi toàn phần. Tổng bốn tỷ lệ bằng 1. Tỷ lệ âm hoặc vượt 1 có thể xảy ra khi các phần bù nhau. Không diễn giải các số này như phần trăm phương sai giải thích bởi một mô hình được khớp.

## Đối chứng truy hồi

Đặc trưng của ảnh ở đây là CLS gốc, cùng 100 lần cosine và tích vô hướng hai phân bố tên. Mỗi hàng thử đúng vai sketch và photo, sau đó đảo hai vai. Không biết nhãn khi tính điểm, không dùng sketch khác, gradient, augmentation, ảnh mốc hoặc TU. Giữ nguyên mọi hàng gallery, kể cả ảnh trùng. Tên test chỉ dùng để chấm và để lấy mẫu lại theo lớp.

| Độ thay đổi logit có dấu, % | Phần chung | Phần riêng | Hệ số LN | Hệ số L2 |
|---|---:|---:|---:|---:|
| Sketch Ext-1 | 0,21 | 106,85 | 7,84 | −14,90 |
| Sketch Ext-2 | 0,07 | 106,89 | 7,41 | −14,37 |
| Photo Ext-1 | 1,28 | 103,36 | 11,12 | −15,76 |
| Photo Ext-2 | 1,71 | 103,13 | 10,83 | −15,68 |

Trong không gian vector từ đã trừ trung bình, phần riêng theo tên chiếm 99,35% theo cùng phép đo. Khi chỉ giữ dịch chuyển chung trong X, sai số bình phương của thay đổi logit so với thay đổi thật bằng 101,4% / 101,3% năng lượng thật ở sketch và 104,6% / 103,5% ở photo. Chỉ giữ phần riêng giảm sai số còn 3,9% / 3,8% và 13,2% / 12,8%.

| Can thiệp W trên toàn gallery | Ext-1 đúng / đảo | Δ mAP | Ext-2 đúng / đảo | Δ mAP |
|---|---:|---:|---:|---:|
| Hai câu gốc | 74,587 / 71,383 | +3,204 | 71,589 / 68,237 | +3,353 |
| Dịch chuyển chung trước LN | 74,334 / 74,256 | +0,078 | 70,929 / 71,451 | −0,522 |
| Phần riêng theo tên trước LN | 74,735 / 71,749 | +2,986 | 72,091 / 68,144 | +3,947 |
| Tráo trong nhóm cùng độ dài | 73,048 / 72,666 | +0,382 | 70,087 / 70,200 | −0,113 |
| Hai thay đổi hệ số | 73,249 / 74,597 | −1,348 | 70,777 / 70,975 | −0,197 |
| Hai thay đổi nội dung | 74,703 / 70,181 | +4,523 | 71,831 / 68,269 | +3,562 |
| Chỉ cộng chung sau chuẩn hóa | 74,220 / 74,220 | 0 | 71,035 / 71,035 | 0 |

**Cả ba dự đoán về chiều đều đạt.** Trong bảng, Δ mAP là đúng vai trừ đảo vai của **cùng can thiệp**, không phải mức tăng so với B1. Chênh lệch giữa ưu thế đúng vai của phần riêng và ưu thế đúng vai của phần chung là +2,908 [0,649, 5,586] / +4,469 [0,519, 8,415] điểm. So với tráo danh từ cùng độ dài, chênh lệch +2,604 [−0,320, 5,534] / +4,060 [−2,565, 9,823] còn bất định. Khoảng danh nghĩa 95% lấy mẫu lại theo lớp 5.000 lần với seed 42.

Cùng một tiền tố ở mọi danh từ có tác động khác nhau theo danh từ trước cả chuẩn hóa cuối. Một vector dịch chung qua đầu ra phi tuyến chưa đủ để giải thích ưu thế đặt đúng prompt. Thí nghiệm không chứng minh độ lệch giữa hai miền ảnh hoàn toàn do văn bản. Cả hai kết quả đúng và đảo vai khớp AP, P của lượt trước ở từng truy vấn.

## Đưa can thiệp vào hệ đầy đủ

Loại phần dịch chuyển trung bình **trước LayerNorm cuối**. Với mỗi từ, cộng nửa trung bình Δ vào trạng thái drawing và trừ cùng vector đó khỏi trạng thái photo. Trung điểm từng cặp không đổi. Tính lại cả hình học B1 lẫn phiếu tên từng patch, các xác suất photo và các phép chiếu phần dư theo tên. Thao tác chỉ dùng từ điển cố định. Giữ nguyên 4.096 photo seen ở đường thị giác của hệ đầy đủ, k=601, β=30 và β prior=10. Không dùng nhãn để hiệu chỉnh. [Thiết kế và mã chạy thử](../../../experiments/affine_prompt_residual/pilot.py).

| Pilot 32 sketch mỗi lớp | mAP Ext-1 / Ext-2 | Thắng cùng lớp (%) | Trúng nguồn top 10 | Trượt |
|---|---:|---:|---:|---:|
| Hệ đầy đủ theo prompt quy định | 77,416 / 76,179 | 64,134 / 60,473 | 20 / 18 | 54 / 35 |
| Bỏ dịch chuyển chung | 77,518 / 76,389 | 64,190 / 60,505 | 20 / 18 | 53 / 36 |
| Chỉ giữ dịch chuyển chung | 76,457 / 75,616 | 62,759 / 59,805 | 24 / 22 | 62 / 39 |
| Tráo giữa các tên cùng độ dài | 76,619 / 75,891 | 62,589 / 60,271 | 22 / 24 | 60 / 38 |
| Chỉ thay hình học B1 | 77,469 / 76,306 | 64,168 / 60,422 | 21 / 18 | 54 / 35 |
| Chỉ thay bằng chứng từ | 77,469 / 76,290 | 64,153 / 60,544 | 20 / 18 | 53 / 37 |

Pilot tăng 0,102 [−0,092, 0,278] / 0,210 [−0,445, 0,864] điểm mAP. Đủ điều kiện kiểm tra trên toàn bộ dữ liệu, dù cả hai khoảng vẫn chứa 0 và đối chứng tráo có nhiều lượt trúng nguồn hơn. Khóa tiêu chí cho [lượt đầy đủ trên Sketchy](../../../experiments/affine_prompt_residual/full.py) trước khi chạy.

## Kiểm tra toàn bộ và quyết định

Cả 14.179 / 12.694 truy vấn với 17.100 / 12.552 photo. Trong cột trúng nguồn, ảnh nguồn thật của sketch phải nằm trong 10 photo đầu của toàn gallery. Trượt lớp khi không có ảnh đúng lớp trong 100 / 200 ảnh đầu. Các mô tả dành cho so sánh mới dùng cùng một bảng vector trên cả hai nhánh, trừ những hàng ghi rõ chỉ thay một nhánh.

| Phương án | mAP Ext-1 / Ext-2 | Thắng cùng lớp (%) | Trúng nguồn | Trượt lớp |
|---|---:|---:|---:|---:|
| B1 | 68,803 / 69,727 | 63,534 / 61,377 | 378 / 383 | 1.183 / 688 |
| B1 sau thay đổi | 68,842 / 69,878 | 63,602 / 61,209 | 373 / 379 | 1.108 / 664 |
| B1 × trùng từ gốc | 74,668 / 72,256 | 62,006 / 60,377 | 312 / 361 | 1.361 / 970 |
| B1 × trùng từ sau thay đổi | 74,821 / 72,762 | 61,960 / 60,396 | 311 / 346 | 1.335 / 948 |
| Hệ đầy đủ theo cặp quy định | 77,040 / 75,735 | 63,552 / 61,141 | 504 / 507 | 1.152 / 726 |
| Bỏ dịch chuyển chung | 77,125 / 75,941 | 63,525 / 61,111 | 487 / 496 | 1.140 / 719 |
| Chỉ giữ phần chung | 76,241 / 75,053 | 62,483 / 60,327 | 461 / 484 | 1.263 / 775 |
| Tráo trong nhóm cùng độ dài | 76,264 / 75,279 | 62,598 / 60,806 | 470 / 491 | 1.267 / 750 |
| Chỉ thay hình học B1 | 77,079 / 75,762 | 63,576 / 61,056 | 499 / 503 | 1.139 / 723 |
| Chỉ thay bằng chứng từ | 77,090 / 75,925 | 63,502 / 61,200 | 487 / 506 | 1.148 / 723 |

**Dừng ở Sketchy.** Trung bình mAP 76,533, hơn hệ đầy đủ trước đó 0,145 [−0,161, 0,489] điểm, gồm +0,085 / +0,206. Có 19 lượt trượt lớp ít hơn nhưng số trúng nguồn giảm 28. Tỷ lệ thắng cùng lớp thay đổi −0,028 [−0,163, 0,131] điểm phần trăm. Khoảng ước lượng còn chứa 0, nên chưa kết luận có tổn hại thật. Tuy nhiên, trung bình này không đạt điều kiện không giảm đã ghi trước. Không chuyển sang TU hoặc chọn đối chứng thay thế.

Kiểm tra riêng truy vấn từ các ID photo chưa có sketch nào trong pilot còn 10.081 / 9.039 truy vấn từ 1.799 / 1.518 nguồn. Chênh lệch mAP +0,155 [−0,153, 0,508]. Đây là tập con cùng lớp và cùng gallery, đã từng được dùng để nghiên cứu CLIP. Không gọi đó là kiểm định độc lập.

Cùng thay đổi đầu vào cải thiện phép nhân đơn giản 0,154 / 0,506 điểm, nhiều hơn hệ đầy đủ. Khoảng cách giữa hệ đầy đủ và phép nhân do đó thu hẹp 0,069 [−0,187, 0,058] / 0,300 [0,026, 0,595] điểm. Thay hình học B1 tính trung bình hai thứ tự đóng góp +0,037 / +0,022, thay bằng chứng từ đóng góp +0,048 / +0,184 điểm trong hệ đầy đủ. Hiệu ứng ở công thức truy hồi cuối chưa đủ lớn để xem là đóng góp chính.

[Số liệu theo lớp](sensitivity.csv) dùng 42 tên lớp sau khi cho bốn tên chung giữa hai split cùng trọng số lấy mẫu. Mỗi lượt tính mAP theo truy vấn trong từng split rồi lấy trung bình hai split bằng nhau, 5.000 lượt seed 42. Khoảng 95% chưa hiệu chỉnh cho số lần thử. Đối chứng B1 dùng tích vector đơn vị để tính nhanh. Đường chấm chính có [vòng lặp cosine gốc](../fixed-prefix-routing/README.md). Đối chứng theo bảng gốc được kiểm tra với lượt trước. Hai phép tính phần riêng ở đầu đọc W dùng độ chính xác khác nhau trước softmax, nên hạng sát nhau có thể đổi do làm tròn.

[Mã kiểm chứng](../../../experiments/affine_prompt_residual/verify_full.py) · [Ext-1](results/full-sketchy_1.json) · [Ext-2](results/full-sketchy_2.json) · [Phân tích riêng bốn trục của B1](spectrum.md)

## Tái lập

Lượt đầu ở `028eb4e9` dừng trước khi đọc ảnh vì truy cập sai mô-đun chứa đường dẫn chỉ mục gốc. [Lượt đã sửa](../../../experiments/affine_prompt_residual/study.py) ở `4131f2d7` dùng cùng điều kiện. [Mã phân rã](../../../tf_sbir/affine_prompt_residual.py) chỉ dùng hai đường truyền của câu quy định, kiểm tra tổng và dấu khi đảo hai miền. Từ vị trí token cuối và giá trị trước chuẩn hóa, so đầu ra với [lượt CLIP gốc](../fixed-prefix-routing/README.md). Sai số L2 ở đầu ra dưới 3 × 10⁻⁷. Cần chỉ mục pixel, các mô-đun dùng chung, bảng văn bản và kết quả chạy từ ảnh của lượt trước trong thư mục `/kaggle/working/fixed-prefix-routing`.

[Kết quả Ext-1](results/shift-sketchy_1.json) · [Kết quả Ext-2](results/shift-sketchy_2.json) · [Pilot Ext-1](results/pilot-sketchy_1.json) · [Pilot Ext-2](results/pilot-sketchy_2.json)

```text
python -m pytest tests/test_affine_prompt_residual.py -q
python -m experiments.affine_prompt_residual.verify
python -m experiments.affine_prompt_residual.verify_pilot
python -m experiments.affine_prompt_residual.verify_full
python -m experiments.affine_prompt_residual.sensitivity
python -m experiments.affine_prompt_residual.verify_spectrum
```

Trong môi trường GPU đã có dữ liệu, thay <split> bằng sketchy_1 hoặc sketchy_2 khi chạy.

```text
python -m experiments.affine_prompt_residual.study <split> 4131f2d75a11bf82d2eb78a2f135be6377b55e7a
python -m experiments.affine_prompt_residual.pilot <split> 9c40788c81279e60a81fb632fc7d52f2b003a4d2
python -m experiments.affine_prompt_residual.full <split> 4e6312c2756468aa073a98dcce6ad2a86bf272ec
python -m experiments.affine_prompt_residual.spectrum <split> b0d24aaa67fbd02ad406bd3e95ada5c91be303ec
```
