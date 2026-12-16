# Sketchy Ext‑1 · Mất AP ở đâu khi chỉ dùng thị giác?

**Kết quả ngày 16/12/2026.** Đã thử độc lập sáu cơ chế thuần thị giác. Không cơ chế nào đạt ngưỡng 71,39. Điểm cao nhất là **70,022**. Chênh lệch giữa hai hướng có điểm cao nhất là 0,033 [−0,693, +0,743] mAP khi bootstrap ghép cặp theo lớp. Không có căn cứ để chọn một hướng thắng. Xem [kết quả từng phép thử](trials.csv), [AP từng lớp](class-ap.csv) và [biểu đồ theo lớp](source.html).

| Cơ chế | mAP | Δ với zero-data [95%] | Δ với 69,389 [95%] | Kết luận |
|---|---:|---:|---:|---|
| [Độ phủ attention theo nét](mvp.md) | 69,989 | +0,830 [+0,433, +1,258] | +0,600 [−2,286, +3,742] | Loại |
| [Chiếu bỏ trục chi tiết](mvp.md) | 65,436 | −3,723 [−5,346, −2,278] | −3,953 [−7,289, −0,536] | Loại |
| [Đối sánh theo vị trí](mvp.md) | 53,165 | −15,994 [−19,207, −12,587] | −16,225 [−20,226, −11,951] | Loại |
| [Giảm ảnh hưởng của ô phẳng lặp tại block 11](depth.md) | 68,173 | −0,986 [−1,436, −0,487] | −1,216 [−4,348, +2,008] | Loại |
| [Tương tác giữa các head](cross-head.md) | 68,207 | −0,952 [−1,612, −0,349] | −1,182 [−4,068, +1,860] | Loại |
| [Chuẩn hóa theo đáp ứng của trọng số](shift.md) | **70,022** | +0,863 [+0,279, +1,440] | +0,633 [−2,387, +3,937] | Loại |

[Mã tổng hợp](../../../experiments/ext1_visual_error_audit/trial_report.py) sử dụng toàn bộ truy vấn, không chọn kết quả tốt nhất riêng theo lớp hay ảnh. Các khoảng 95% mô tả bất định trên tập phát triển, chưa điều chỉnh cho việc khảo sát nhiều giả thuyết. Không có kết quả đánh giá trên tập độc lập. Ba phép thử đầu bám sát [đề xuất đã khóa](proposals.md). Ba giả thuyết kế tiếp được ghi riêng trước khi lập trình. Mọi phép thử đều thay một cơ chế trên cùng baseline, không ghép nhánh.

**Phát hiện cần giữ.** Trên đủ 17.100 photo, đối sánh theo vị trí tăng tỷ lệ tìm đúng nguồn trong top 10 từ 3,76% lên 7,98% (+4,22 [2,84, 5,74] điểm phần trăm) trong khi mAP theo lớp giảm 15,99 điểm. Cả hai biến đổi cùng xảy ra ở 21/25 lớp. Khi chỉ so với các photo cùng lớp, tỷ lệ đúng nguồn trong top 10 tăng từ 5,11% lên 10,62%. Tối ưu hóa độ giống ảnh nguồn có thể làm mất bất biến cần thiết để nhận dạng cả lớp. Cosine tuyệt đối cũng không đủ để đánh giá năng lực phân biệt. Xem [bảng kiểm tra](source.md) cùng [các bước tái lập](restore.md).

**So riêng với B1.** Bản cũ dùng bank ban đầu đạt 68,460 mAP. B1 với hai prompt đã sửa theo quy định, k = 601 và β = 30, đạt 68,803. Tệp [explicit](../fixed-prefix-routing/results/explicit-sketchy_1.json) và lượt [compare](../fixed-prefix-routing/results/compare-sketchy_1.json) có cùng thứ tự ảnh, prompt và P@100 từng truy vấn. Chênh lệch AP từng truy vấn tối đa 0,0000287 trên thang 0–1, phù hợp bản kê đã lưu. Chênh lệch mAP tuyệt đối dưới 0,000001 điểm. So với B1 đã sửa, kết quả cao nhất tăng 1,219 điểm [−3,009, +6,155]. Xem [bảng đối chiếu](comparison-b1.csv). B1 chỉ tham gia so sánh sau khi chấm. Không suy ra điểm kết hợp B1 hoặc mức trung bình nhiều tập từ bảng này.

### Lệnh kiểm tra kết quả

Chạy tại gốc nhánh Git, chỉ cần NumPy.

~~~powershell
python -m experiments.ext1_visual_error_audit.mvp.gate coverage detail fields multiplicity cross shift
python -m experiments.ext1_visual_error_audit.trial_report
python -m experiments.ext1_visual_error_audit.source_figure
python -m experiments.ext1_visual_error_audit.full_report
python -m experiments.ext1_visual_error_audit.reference_check
python -m experiments.ext1_visual_error_audit.verify
~~~

Các lệnh kiểm tra mã băm, kết quả từng truy vấn, ID theo thứ tự gốc, bảng theo lớp và đồng nhất thức AP. Biểu đồ được tạo từ các tệp NPZ cục bộ, không có phụ thuộc mạng.

## 1. Hai mốc cần phân biệt

Mỗi lượt dùng đúng 14.179 sketch và 17.100 photo gốc thuộc 25 lớp của Sketchy Ext‑1. Tất cả ảnh trùng giữ nguyên chỉ số và số lần xuất hiện. Mỗi lớp có số photo riêng. Ảnh nguồn không bị loại khỏi gallery. Chỉ số chính là trung bình AP trên truy vấn, xét toàn bộ gallery, tính theo thang 100. Ext‑1 là tập phát triển.

| Cấu hình thị giác | Photo seen cho phép chuẩn hóa | mAP | P@100 | Số truy vấn không có ảnh đúng trong top 100 |
|---|---:|---:|---:|---:|
| Lịch sử, phát lại đúng chỉ mục | 4.096 | **69,38909** | 77,84752 | 641 |
| Zero-data, mã hóa lại từng ảnh | 0 | **69,15898** | 76,85422 | 688 |

[Phần chuẩn hóa của thí nghiệm gốc](../../../experiments/static_patch_read/study.py#L52-L65) dùng trung bình và [whitening có điều chuẩn](../../../tf_sbir/single_noun.py#L9-L15) từ 4.096 photo seen. Cột lịch sử trả lời câu hỏi về mốc 69,39. Không dùng các ảnh seen đó để xây biểu diễn, phân tích không gian hay thiết kế phương pháp zero-data.

Lượt zero-data mã hóa lại 31.279 ảnh trên Kaggle với CLIP ViT-B/32 đóng băng. [Bộ đọc hiện hành](../../../tf_sbir/static_patch_read.py) dùng query cố định từ CLS đầu vào, khóa và giá trị của 49 patch sau block 11, 12 head của block cuối. Không token tên lớp, không huấn luyện, không augmentation. Mọi thống kê để tính embedding chỉ thuộc về ảnh đang xét. Điểm truy vấn là cosine. Chỉ khi đã có điểm mới dùng nhãn, ánh xạ bản vẽ tới ảnh gốc và các bản vẽ khác để phân tích.

## 2. Mỗi cặp bị đảo thứ tự làm mất bao nhiêu AP?

Với một sketch, gọi $P$ là số ảnh đúng lớp, $r_j$ là hạng của ảnh đúng thứ $j$, đếm từ 1. Mỗi ảnh sai đứng trước ảnh đúng này nhận chi phí $1/(P r_j)$. Ví dụ, nếu có 4 ảnh đúng và ảnh đúng thứ hai ở hạng 5, ba ảnh sai phía trước mỗi ảnh gây mất $1/20$ AP. Tổng trên mọi ảnh đúng thỏa mãn

$$
1-\mathrm{AP}=\frac{1}{P}\sum_{j=1}^{P}\frac{r_j-j}{r_j}.
$$

Với **cùng hai ảnh gallery** bị đảo, quan sát lại thứ tự khi truy vấn lần lượt là photo nguồn và một bản vẽ khác của chính photo đó. “Đúng” nghĩa là ảnh đúng lớp đứng trên ảnh sai trong cặp đang xét. Mỗi cặp được chia đều chi phí qua tất cả bản vẽ lại, luôn loại chính truy vấn khỏi tập bản vẽ lại. Mỗi lần đối chiếu thuộc đúng một ô trong bảng. Có 2.500 ảnh nguồn, trong đó 2.499 có ít nhất hai bản vẽ. Một truy vấn không có bản vẽ đối chứng được giữ riêng.

| Thứ tự khi đổi truy vấn | Điểm mất tại 69,39 | % mất tại 69,39 | Điểm mất zero-data | % mất zero-data | Khoảng 95% của tỷ trọng zero-data |
|---|---:|---:|---:|---:|---:|
| **A** · Photo đúng, bản vẽ lại đúng | **19,8126** | 64,72% | **19,2772** | 62,51% | 59,26–66,17% |
| **B** · Photo đúng, bản vẽ lại sai | **7,9561** | 25,99% | **8,7160** | 28,26% | 25,66–30,51% |
| **C** · Photo sai, bản vẽ lại sai | **1,6850** | 5,50% | **1,8536** | 6,01% | 4,05–8,01% |
| Photo sai, bản vẽ lại đúng | 1,1508 | 3,76% | 0,9893 | 3,21% | 2,06–4,45% |
| Không có bản vẽ lại | 0,0063 | 0,02% | 0,0050 | 0,02% | 0,00–0,05% |
| **Tổng** | **30,6109** | 100% | **30,8410** | 100% | |

Ba nhóm lớn chiếm **96,22%** mức mất tại mốc gốc và **96,78%** ở zero-data. A đứng đầu ở 25/25 lớp trong cả hai chế độ. Ở zero-data, chênh lệch A−B, B−C và C−nhóm thứ tư lần lượt là 10,56 [8,91, 12,22], 6,86 [5,08, 8,79] và 0,86 [0,57, 1,18] điểm. Các khoảng 95% dùng 5.000 mẫu bootstrap theo cụm lớp truy vấn, seed 42. Lấy lại 25 lớp có hoàn lại, giữ tất cả truy vấn trong lớp, gallery cố định. Không coi hàng tỷ cặp là các quan sát độc lập.

- **A gắn với cách thể hiện của truy vấn.** Hai truy vấn đối chứng có thể phân biệt cặp đó. Một bản vẽ kém chi tiết và một bản vẽ khó nhận dạng đều có thể gây hiện tượng này.
- **B gợi ý thông tin bị mất khi chuyển sang nét vẽ.** Một chi tiết màu hữu ích hoặc góc nhìn đặc trưng cũng có thể giải thích kết quả. Chưa xác định đó là lỗi do texture.
- **C là nhầm lẫn còn tồn tại ngay cả với photo.** Đây là nhóm khó giải thích chỉ bằng chênh lệch hai miền. Toàn bộ 1,85 điểm của C vẫn thấp hơn mức tăng cần thiết nếu chỉ sửa đúng nhóm này.

Ba nhóm là các hiện tượng quan sát được. Không thể đồng nhất chúng với ba nguyên nhân nhân quả, hoặc coi điểm mất là mức tăng thu hồi được. Khi thay biểu diễn, thứ tự hàng nghìn ảnh khác cũng có thể đổi.

## 3. Đối chứng để tránh suy diễn

- Khi thay bản vẽ lại bằng bản vẽ **khác nguồn nhưng cùng lớp**, mức mất lặp lại của bản vẽ cùng nguồn cao hơn **2,79 điểm** [2,09, 3,48]. Riêng B giải thích 2,42 điểm [1,83, 2,99] chênh lệch. Dùng bốn lần lấy mẫu, seed 42–45. Mỗi lần chọn 12 nguồn khác nhau cho mỗi truy vấn rồi chọn ngẫu nhiên một bản vẽ mỗi nguồn. Khoảng bootstrap điều kiện trên bốn lần lấy mẫu. Đối chứng cho thấy cùng ảnh nguồn có ý nghĩa ngoài độ khó chung của lớp.
- Chỉ trừ **khoản chi phí** mà ảnh đúng chính là photo nguồn, A còn 19,2482 thay vì 19,2772. Cho các nguồn trọng số bằng nhau, A còn 19,0097. Không lần nào xóa ảnh hay thay thứ tự để tính mAP.
- Trong zero-data, cặp lớp lạc đà → ngựa gây mất 0,963 điểm toàn tập. A, B và C lần lượt chiếm 0,445, 0,376 và 0,102 điểm trong số này. Sóc → gấu bông mất 0,602 điểm. Xem toàn bộ 600 cặp có hướng tại [zero-data](zero-pairs.csv) và [mốc lịch sử](recorded-pairs.csv). Không suy ra nguyên nhân hình dạng chỉ từ tên lớp.

## 4. Nút thắt đáng thử nhất ở zero-data

Trên lưới 7 × 7, $e_i$ là tổng độ lớn sai phân ngang và dọc của trung bình ba kênh RGB trong ô, chuẩn hóa tổng bằng 1. Đây là đại lượng thay thế cho lượng nét. $m_i$ là trung bình attention của 12 head trên ô đó. Với một phân bố $p$, **số ô hiệu dụng** là $N(p)=1/\sum_i p_i^2$. Phân bố đều trên 8 ô có $N=8$, dù lưới có 49 ô. Đây là độ tập trung của khối lượng, không đo bán kính vật thể.

| Trung bình trên từng ảnh | Sketch | Photo |
|---|---:|---:|
| Số ô hiệu dụng của sai phân $N(e)$ | 12,10 | 32,04 |
| Số ô hiệu dụng của attention $N(m)$ | 17,51 | 19,67 |
| Độ lệch $D=N(m)-N(e)$ | **+5,42** | **−12,37** |
| Tỷ lệ ô có sai phân bằng 0 | 64,66% | 4,69% |
| Attention trên các ô đó | 29,85% | 1,41% |

Ở **94,13%** sketch, $D>0$. CLIP đã giảm attention trên vùng phẳng so với phân bố đều, dù vẫn dành gần 30% attention cho các ô đó. Một ô phẳng có thể mang thông tin từ các vùng khác sau 11 block. Độ biến thiên của photo còn gồm texture và nền. Một photo phẳng toàn ảnh được giữ nguyên, dùng phân bố đều duy nhất khi cần chuẩn hóa lượng cạnh cho thống kê.

Trong từng nguồn, lấy mọi cặp bản vẽ, tính AP của bản có đại lượng lớn hơn trừ AP của bản có đại lượng nhỏ hơn. Lấy trung bình trong nguồn rồi lấy trung bình đều các nguồn, bootstrap theo lớp nguồn. Tổng cộng có 35.852 cặp của 2.499 nguồn. Cột cuối chỉ xét 2.225 cặp có **cùng số ô phẳng** thuộc 1.389 nguồn, giữ cả 25 lớp.

| Đại lượng cao hơn | ΔAP toàn bộ cặp [95%] | ΔAP cùng số ô phẳng [95%] |
|---|---:|---:|
| $D$, độ lệch số ô hiệu dụng | **−4,89 [−6,55, −3,25]** | **−6,38 [−8,56, −4,29]** |
| Tỷ trọng attention ở ô phẳng | −4,04 [−5,76, −2,36] | −4,32 [−6,60, −2,06] |
| Bán kính RMS của attention trừ bán kính RMS của nét | −4,24 [−5,44, −3,09] | −4,76 [−6,78, −2,89] |
| Khoảng cách biến phân toàn phần giữa $m$ và $e$ | +0,65 [−0,74, 2,13] | −0,23 [−3,07, 2,17] |

Trong mức −6,38 có **−5,43** điểm gắn với A. Khi chọn các cặp gần nhất trong nguồn theo tổng chênh hạng của lượng cạnh, độ trải attention, độ khác nhau giữa các head và độ lệch kích thước so với photo nguồn, $D$ cao hơn vẫn gắn với **−3,75 điểm** [−5,30, −2,26] trên 3.986 cặp kể cả đồng hạng. Phép ghép gần nhất không triệt tiêu hết yếu tố gây nhiễu. Các khoảng này dùng cho thăm dò nhiều đại lượng, chưa điều chỉnh cho chọn giả thuyết.

**Vì sao chưa ưu tiên tách head theo hình dạng?** Độ khác biệt giữa head, đo bằng trung bình khoảng cách Hellinger bình phương tới $m$, cao hơn gắn với +2,77 điểm [0,63, 5,24]. Nhưng trong 6.353 cặp mà bản có các head khác nhau hơn cũng ít nét và có attention trải rộng hơn, tương quan đổi dấu thành −4,91 [−8,42, −1,20]. Chưa đủ căn cứ nhận diện head hình dạng hay texture.

**Hai dấu hiệu yếu hơn.** Trên các cặp đảo, lấy tổng lượng cạnh ảnh sai trừ ảnh đúng, có trọng số mất AP, rồi trừ chênh lệch kỳ vọng của hai nhóm ảnh trong cùng truy vấn. Kết quả −0,149 [−0,272, −0,021] theo đơn vị tổng sai phân trung bình các ô. Ảnh sai có xu hướng ít biến thiên hơn. Trong các cặp bản vẽ cùng nguồn, bản có bán kính nét gần bán kính cạnh photo nguồn hơn đạt +2,14 AP [0,97, 3,30]. Khi so hai bản cực trị theo độ lệch tâm nét với ảnh nguồn, khoảng 95% của ΔAP chứa 0. Các phép đo không có mặt nạ vật thể nên chưa thể kết luận nền ảnh chi phối, hay cam kết sửa tỷ lệ sẽ cải thiện mAP.


### Kiểm tra riêng độ phủ nét và attention trước MVP

Ký hiệu $M=N(m)$ và $E=N(e)$. Trong mỗi cặp, gọi bản vẽ có $M$ lớn hơn là bản thứ nhất. Tính $\Delta$ bằng bản thứ nhất trừ bản thứ hai. Ba dòng sau phân hoạch đủ 35.852 cặp, không đổi ảnh hay điểm. Lấy trung bình trong nguồn, sau đó lấy trung bình đều theo nguồn và tính bootstrap cụm lớp ghép cặp.

| Điều kiện | Cặp | ΔAP [95%] |
|---|---:|---:|
| Nét tập trung hơn, $\Delta E<0$ | 7.967 | −7,57 [−9,92, −5,19] |
| Độ phủ attention tăng mạnh hơn nét, $0<\Delta E<\Delta M$ | 16.591 | −3,50 [−5,71, −1,38] |
| Độ phủ nét tăng mạnh hơn attention, $\Delta E>\Delta M$ | 11.294 | +5,34 [2,97, 7,60] |

Khi chỉ giữ các cặp có cùng số ô phẳng và $|\Delta E|\le1$ ô hiệu dụng, 1.018 cặp thuộc 771 nguồn còn lại có $\Delta M=+2,86$, $\Delta E=+0,07$ và **ΔAP −5,36 [−8,01, −2,97]**. Giá trị âm ở 20/25 lớp. Ngược lại, với cùng số ô phẳng và $|\Delta M|\le1$, bản có $E$ nhỏ hơn mất 3,35 điểm [−6,67, −0,13] trên 462 cặp thuộc 411 nguồn. Một ô là dung sai mô tả của phép so sánh, không phải tham số của thuật toán.

Giới hạn của bằng chứng rất quan trọng. Trong 11.898 cặp mà bản có $D$ lớn hơn lại có ít attention hơn trên ô phẳng, ΔAP tính theo chiều tăng $D$ chỉ là −1,26 [−3,31, 0,69]. Tác dụng riêng của độ phủ so với attention trên vùng phẳng chưa rõ. Đây là phân tích quan sát bổ sung, không có bảo đảm về mức tăng của phép chiếu. Xem [script](../../../experiments/ext1_visual_error_audit/disentangle.py) và [bảng đầy đủ](support-contrasts.csv).

## 5. Chạy lại

Tại gốc nhánh nghiên cứu, ba lệnh sau chỉ cần NumPy và các bảng đã lưu. Lệnh đầu in xếp hạng lỗi và khoảng 95% theo **điểm**. Lệnh hai kiểm tra mã băm và kết quả lịch sử rồi ghi lại hai bảng CSV. Lệnh ba tính các đối chứng trong cùng nguồn. Với lệnh ba, bốn số trong ngoặc vuông lần lượt là ΔAP tổng, phần đóng góp vào ΔAP của A, B và C.

~~~powershell
python -m experiments.ext1_visual_error_audit.summary
python -m experiments.ext1_visual_error_audit.details
python -m experiments.ext1_visual_error_audit.paired
~~~

[Script ngắn](../../../experiments/ext1_visual_error_audit/summary.py) có hàm one_query minh họa cách phân rã trực tiếp từ thứ hạng. [Bộ đếm GPU](../../../experiments/ext1_visual_error_audit/inversions.py) được kiểm tra với phép đếm vét cạn. [Audit](../../../experiments/ext1_visual_error_audit/audit.py) kiểm tra số ảnh sai trước **từng** ảnh đúng, giữ thứ tự chính thức trước khi đệm bảng đếm và kiểm tra tổng mất khớp $1-\mathrm{AP}$ với sai số tối đa dưới $1{,}90\times10^{-7}$ trên thang 0–1. P@100 từng truy vấn trùng tệp lịch sử, sai số AP từng truy vấn dưới $1{,}73\times10^{-5}$.

Để tái tạo từ ảnh cần bộ nhớ đệm Ext‑1 của phiên Kaggle, checkpoint CLIP và đường dẫn trong [capture.py](../../../experiments/ext1_visual_error_audit/capture.py). Chạy capture cho sketch và photo, sau đó audit ở chế độ zero. Chế độ recorded chỉ đọc trường visual của chỉ mục lịch sử đúng SHA-256 và có thể chạy riêng. Sau zero chạy spatial, support và peers với hai seed đầu 42, 44. Các lệnh audit, spatial và peers nhận thêm mã commit làm đối số cuối. Các chương trình này sinh thư mục results tại gốc bản chạy Kaggle. Đặt nó cạnh báo cáo này để phân tích trên CPU. Kho lưu trữ báo cáo chỉ chứa kết quả số và mã kiểm tra, không kèm ảnh, trọng số hoặc cache embedding. Tất cả các chẩn đoán không gian chỉ chạy với zero-data.
