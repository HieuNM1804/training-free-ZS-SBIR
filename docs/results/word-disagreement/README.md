# Chỉ đổi lựa chọn từ khi ảnh và text bất đồng

**Kết quả pilot.** mAP tăng 0,050 / 0,231 điểm và trượt giảm 1 / 5 lượt. Tuy nhiên trung bình mAP thấp hơn đối chứng tráo mốc đã định trước. Không đưa phương án này sang TU.

## Vì sao kiểm tra bất đồng?

Trong [phép chọn hai từ](../visual-word-choice/README.md), đường thị giác thường xác nhận cả những từ gây trượt. Đường text xác nhận chúng mạnh hơn nữa. Khi so trong cùng từ và cùng log odds, chênh giữa hai xác suất thắng có dấu nhất quán hơn mỗi xác suất riêng. Quan sát thăm dò đó dẫn đến câu hỏi liệu có thể dùng đường thị giác để sửa những thiên lệch mà đường text đang khuếch đại.

Giữ nguyên B1, phép đọc V, phân bố từ ban đầu p của sketch, bằng chứng photo và 4.096 mốc seen. Hai đề xuất từ độc lập theo p. Mỗi từ đề xuất một photo seen theo xác suất của từ ở từng mốc, chuẩn hóa trên mốc. Cả V lẫn T so sánh cùng cặp mốc với sketch. Nếu hai đường xếp thứ tự ngược nhau, chọn theo V. Nếu đồng ý, coi cả hai đề xuất ngang nhau. Trường hợp bằng điểm được chia đôi trên mỗi đường.

Gọi h(a,b) bằng 1 khi a > b, 0 khi a < b và 1/2 nếu bằng nhau. Với mốc i và j, xác suất chọn từ thứ nhất là (1 + h(Vᵢ,Vⱼ) − h(Tᵢ,Tⱼ))/2. Tính chính xác kỳ vọng theo hai đề xuất thay vì sinh cặp. Với Aᵥ(w) và Aₜ(w) là xác suất từ w thắng đối thủ ngẫu nhiên khi xét riêng từng đường, phân bố mới bằng

```text
p′(w) = p(w)[1 + Aᵥ(w) − Aₜ(w)].
```

Theo đối xứng, p′ tổng bằng 1 và p² ≤ p′ ≤ 2p−p². Điểm W′ = p′ᵀy vẫn tính độc lập cho từng photo đích có phân bố y. Đảo vai trò V với T cho 2p−p′. Đáng lưu ý là p′ cũng bằng trung bình phân bố từ thắng theo V và phân bố từ thua theo T. Một diễn giải bằng so sánh cặp không làm thay đổi đẳng thức này. Cần kiểm tra lợi ích của từng phần và đối chứng độ lớn.

## Kiểm tra trên 800 / 672 sketch

| Điểm dùng cho trùng từ | mAP Ext-1 / Ext-2 | Trượt top 100 / 200 |
|---|---:|---:|
| p gốc | 77,124 / 76,355 | 58 / 35 |
| Chọn theo V khi bất đồng | 77,173 / 76,586 | 57 / 30 |
| Đảo V và T | 76,918 / 75,918 | 56 / 36 |
| Chỉ dùng từ thắng theo V | 77,086 / 76,215 | 58 / 35 |
| Chỉ dùng từ thua theo T | 76,490 / 76,270 | 51 / 27 |
| Dùng hiệu V − T để chọn | 77,089 / 76,529 | 53 / 28 |
| Tráo điểm V giữa mốc, giữ T | 77,128 / 76,767 | 50 / 27 |
| Thắng theo V, khớp mức dịch | 77,116 / 76,284 | 57 / 35 |
| Thua theo T, khớp mức dịch | 77,145 / 76,549 | 57 / 29 |
| Tráo V, khớp mức dịch | 77,155 / 76,560 | 55 / 28 |

Với đối chứng khớp mức dịch, nội suy từ p tới phân bố đối chứng sao cho khoảng cách biến phân toàn phần tới p bằng khoảng cách của p′. Nếu đích gần hơn, giữ nguyên đích. Có 99,5% lượt khớp ở hàng thắng theo V trên Ext-1, còn lại 100%. Khoảng cách tới p trung bình 0,0440 / 0,0444, từ đầu thay đổi 8,00 / 7,59%. Chênh mAP so với p là +0,050 [−0,135, 0,239] / +0,231 [−0,095, 0,527]. So với hàng thua theo T có cùng mức dịch chỉ còn +0,029 / +0,037, cả hai khoảng chứa 0. Sửa 3 / 5 ca trượt và làm mất 2 / 0 ca trúng.

[Tiêu chí trước khi chạy](../../../experiments/word_disagreement/study.py) so cả với phép tráo **không** khớp mức dịch. Trung bình của đề xuất là 76,880, thấp hơn trung bình 76,947 của phép tráo. Giữ nguyên kết luận dừng dù các đối chứng khớp độ dài cho điểm thấp hơn đề xuất. Không thay dấu, dò tham số hoặc lấy một trong các hàng này làm phương pháp chính.

[Mã](../../../tf_sbir/word_disagreement.py) · [Ext-1](results/contest-pilot-sketchy_1.json) · [Ext-2](results/contest-pilot-sketchy_2.json)

## Tính đối chứng trung bình trên mọi hoán vị

Dùng cùng hai đề xuất mốc. Nếu hai mốc khác dòng, hoán vị đều toàn bộ điểm V khiến xác suất V ưu tiên mốc i hơn mốc j bằng 1/2 khi chia đôi hòa. Nếu cả hai cùng dòng, cũng được 1/2. Kết quả vẫn đúng khi có những ảnh trùng. Suy ra E[Aᵥ(w)] = 1/2 với mọi từ. Do điểm cuối tuyến tính theo phân bố từ của sketch khi giữ nguyên G, có thể tính **trung bình điểm** trên toàn bộ hoán vị bằng một lần chấm với p(w)[1,5 − Aₜ(w)]. Đây là mAP của điểm trung bình. Kỳ vọng mAP sau từng phép tráo có thể khác.

Để kiểm tra vai trò từng phần, đặt v(w) = Aᵥ(w) − 1/2 và t(w) = 1/2 − Aₜ(w). Bốn phép đọc dùng p nhân lần lượt với 1, 1+v, 1+t và 1+v+t. Cả bốn là phân bố xác suất vì Eₚ[Aᵥ] = Eₚ[Aₜ] = 1/2. Đây là đối chứng khác với phiên bản chỉ dùng từ thắng hoặc từ thua trong bảng đầu, vì mỗi lần chỉ thêm một trong hai phần của cùng quy tắc bất đồng.

### Tương ứng giữa thay đổi trọng số từ và chênh lệch bằng chứng theo lớp

Với mỗi photo i đặt Wᵢ = ∑ p(w)yᵢ(w) và Rᵢ(w) = p(w)yᵢ(w)/Wᵢ. Gọi D(w) là trung bình Rᵢ(w) trên lớp đúng trừ trung bình trên mọi photo khác lớp. Từ W′ᵢ/Wᵢ = ∑ [1+z(w)]Rᵢ(w) suy ra

```text
Eđúng[W′/W − 1] − Esai[W′/W − 1] = ∑w D(w) z(w).
```

Đẳng thức đúng với z bằng 0, v, t hoặc v+t. Vế phải cộng được trên từng từ và hai đường. Đo riêng chênh lệch log tỉ lệ cùng cách và chênh mAP. AP có tương tác vì phép xếp hạng và ngưỡng là phi tuyến. D chỉ được tính sau khi tính điểm, dùng để chẩn đoán trên **toàn bộ** truy vấn pilot và mọi photo, không chọn theo sự kiện trượt. Đẳng thức không yêu cầu điểm G dương vì chỉ lấy tỉ lệ ở phần W.

| z | Chênh trung bình W′/W giữa lớp đúng và sai, nhân 100 | Chênh log tỉ lệ, nhân 100 | mAP |
|---|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 | 77,124 / 76,355 |
| v | +23,828 / +24,105 | +23,047 / +23,501 | 77,121 / 76,266 |
| t, điểm trung bình mọi phép tráo V | −31,402 / −32,511 | −33,780 / −35,118 | 77,117 / 76,678 |
| v + t | −7,575 / −8,406 | −7,424 / −8,355 | 77,173 / 76,586 |

Sai số đại số lớn nhất dưới 1,3 × 10⁻¹⁴. Phần v tăng chênh lệch trung bình tỉ lệ bằng chứng ở 25/25 và 21/21 lớp. Tuy nhiên khi cộng v vào t, mAP đổi **+0,056 [−0,110, 0,228] / −0,092 [−0,656, 0,426]**. Lấy trung bình cả hai thứ tự thêm v, đóng góp vào mAP chỉ +0,027 / −0,090 điểm. Chênh lệch trung bình giữa hai lớp ảnh có thể tăng khi rất nhiều ảnh sai vốn đã xếp thấp ngày càng tụt xa, còn các ảnh gây nhầm ở đầu bảng ít bị tác động.

[Kế hoạch đối chứng](../../../experiments/word_disagreement/null.py) · [Kiểm tra đẳng thức](../../../tf_sbir/word_preference_null.py) · [Ext-1](results/null-pilot-sketchy_1.json) · [Ext-2](results/null-pilot-sketchy_2.json)

## Tách hạng và ngưỡng đánh giá

Trong mỗi thứ hạng, gọi Rⱼ là vị trí của ảnh đúng thứ j. Hai thứ hạng có thể cho ảnh khác nhau ở cùng thứ tự j. Số ảnh sai đứng trước ảnh đó là Rⱼ − j. Gọi M là số ảnh đúng nằm trong cửa sổ AP, a = 1/max(M,1), B là tổng j/Rⱼ với j từ 1 tới M. AP theo giao thức là aB. Ở Ext-1 dùng tất cả ảnh nên M cố định, ở Ext-2 dùng 200 ảnh đầu nên M có thể đổi.

Dùng chỉ số 0 và 1 cho trước và sau can thiệp. Đặt ΔAP = ā ΔB + B̄ Δa, với gạch ngang là trung bình hai đầu. Tách tiếp ā ΔB cho những thứ tự j có ở cả hai bên và những thứ tự đi vào hoặc đi ra khỏi cửa sổ. Với thứ tự có ở cả hai, đóng góp là ā j(R₀ⱼ−R₁ⱼ)/(R₀ⱼR₁ⱼ). Đây là phép chia chính xác thành ba phần. Các phần qua ngưỡng và mẫu số có thể gần triệt tiêu nhau.

Đo thêm với mẫu số cố định min(200, số ảnh đúng lớp) trên Ext-2 để chẩn đoán. Giữ nguyên evaluator chính. Để biết chênh lệch log W có giữ được ở đầu bảng không, dùng điểm **ban đầu** lấy K photo đúng cao nhất và K photo sai cao nhất cho mỗi truy vấn. Nếu số photo đúng ít hơn K, dùng hết nhóm đó. Tính lại hiệu trung bình log(W′/W) giữa hai nhóm. K bằng 100 / 200 theo cửa sổ precision. Đây là phép đo có nhãn trên cùng thứ tự ban đầu, không lấy ứng viên làm đầu vào cho điểm.

| z | Hiệu trung bình log tỉ lệ, toàn bộ, nhân 100 | Trong nhóm đầu, nhân 100 | Nhóm đầu trừ toàn bộ, số lớp dương |
|---|---:|---:|---:|
| v | +23,047 / +23,501 | +5,247 / +4,575 | 0/25 và 0/21 |
| t | −33,780 / −35,118 | −7,607 / −6,599 | 25/25 và 21/21 |
| v + t | −7,424 / −8,355 | +0,217 / +0,136 | 25/25 và 21/21 |

Hiệu ứng quan sát trên toàn bộ photo yếu đi rõ rệt khi xét đối thủ mạnh. Khi dùng cả hai phần, chênh lệch ở đầu bảng còn +0,217 [−1,754, 2,048] / +0,136 [−1,719, 1,917] sau khi nhân 100. Ngay cả ở đầu bảng, lấy trung bình theo lớp đúng và sai không cho biết có bao nhiêu cặp đổi thứ tự. Một ảnh đúng đã xếp cao có thể được tăng điểm mạnh mà thứ hạng không đổi.

| Phần thay đổi AP của v + t so với gốc | Ext-1 | Ext-2 |
|---|---:|---:|
| Tăng ở các thứ tự j chung | +0,440 | +0,637 |
| Giảm ở các thứ tự j chung | −0,390 | −0,444 |
| Số hạng vào hoặc rời cửa sổ | 0 | +0,163 |
| Thay đổi mẫu số | 0 | −0,125 |
| Tổng theo giao thức | +0,050 | +0,231 |
| Đối chứng mẫu số cố định | +0,050 | +0,282 |

Trên Ext-2, thay đổi số hạng chung đóng góp +0,193 điểm, mẫu số làm **giảm** mức tăng. Điểm cao hơn ở lần chạy này không thể giải thích bằng việc thu nhỏ mẫu số. Khi cố định mẫu số, khoảng 95% vẫn chứa 0 [−0,115, 0,653]. Mọi AP theo thứ tự ảnh đúng đã được đối chiếu với evaluator tham chiếu ở từng lô. Sai khác lớn nhất dưới 1,9 × 10⁻⁷ trên thang 0–1.

[Chương trình](../../../experiments/word_disagreement/rank.py) · [Phép tách AP](../../../tf_sbir/word_rank_effect.py) · [Ext-1](results/rank-pilot-sketchy_1.json) · [Ext-2](results/rank-pilot-sketchy_2.json)

Các phép thử dùng CLIP ViT-B/32 đóng băng, seed 42, hai T4 Kaggle và cùng mẫu phát triển. Mỗi truy vấn được so với toàn bộ 17.100 / 12.552 photo, giữ mọi bản trùng. Không điều chỉnh k, β hay từ điển. Các khoảng là bootstrap ghép cặp theo lớp, 5.000 lần, chưa hiệu chỉnh chọn phương pháp. Ưu tiên tiếp theo là kiểm tra những cặp có biên hẹp giữa ứng viên khó, với dữ liệu nhãn chỉ dùng để đo sau chấm. Không lấy trung bình trên gallery để điều chỉnh một truy vấn.

```powershell
python -m pytest -q tests/test_word_disagreement.py
python -m experiments.word_disagreement.verify
python -m experiments.word_disagreement.verify_null
python -m experiments.word_disagreement.verify_rank
```
