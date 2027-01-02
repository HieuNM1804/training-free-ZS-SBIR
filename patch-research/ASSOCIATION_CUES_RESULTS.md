# Hai gợi ý chỉ tìm lại 11,9% và 19,5% tên bị bỏ sót

[Thiết kế 4ffb06c8](ASSOCIATION_CUES_PROTOCOL.md) · [Đọc dữ liệu 4af1d924](patchstudy/association_usf.py) · [Chấm điểm 1cc05b6d](patchstudy/association_cues.py) · [Ext-1](patchstudy/association_cues_1.json) · [Ext-2](patchstudy/association_cues_2.json)

**Dừng cơ chế này.** Trên P376 bốn bản, thêm hai gợi ý làm mAP đổi −0,099 / −0,058 điểm. Cả hai khoảng tin cậy chứa 0. Không thấy lợi thế nhất quán trước đối chứng một gợi ý cùng tổng trọng số hoặc tráo từ. Toàn cấu hình đạt 78,520 / 78,842. Phần tăng +2,078 / +3,520 so với P376 gốc đến từ việc đã dùng bốn bản. Không dùng FP để quy công cho phép chấm qua từ.

## Giả thuyết và cách kiểm tra

Dùng CLIP ViT-B/32 đóng băng. Mỗi đầu vào gồm một sketch và một photo. P376 bốn bản lấy trung bình đều bốn phân bố sketch, giữ cách đọc B phía photo. Với mỗi tên w do photo đưa vào top 32 mà sketch xếp sau 32, hỏi liệu có hai từ khác nhau trong 32 từ đầu của sketch cùng gợi w trong bảng liên tưởng công khai của [Nelson, McEvoy và Schreiber](https://digitalcommons.usf.edu/psy_facpub/2437/). Dùng số người trả lời chia cho số được hỏi trực tiếp trong [bảng USF dạng CSV](https://networks.skewed.de/net/word_assoc_usf). Với aᵢ bằng xác suất từ i trên sketch nhân tỷ lệ trả lời w khi đọc i, lượng cộng cho w là xác suất photo của w nhân căn bậc hai của (tổng aᵢ)² − tổng aᵢ². Chỉ số i chạy qua 32 từ của sketch. Nếu không có hai gợi ý khác nhau, phần cộng bằng 0.

Tham khảo [truy hồi từ một số gợi ý trong Remote Associates Test](https://doi.org/10.1111/cogs.13145). Các gợi ý do CLIP tạo có thể rất tương quan. Thống kê tiếng Anh là tài nguyên bên ngoài, không thêm mô hình và không dùng dữ liệu ảnh khi lập bảng. Khớp với từ điển 32.875 token của P376, giữ 61.318 liên hệ trực tiếp từ 4.492 từ gợi ý đến 7.397 từ trả lời. Bỏ liên hệ tự thân, không đi qua từ trung gian.

Đối chứng một gợi ý dùng tổng aᵢ. Đối chứng khớp tổng trọng số chuẩn hóa lại tổng phần thêm theo từng sketch trước khi xét danh sách của photo. Đối chứng tráo hoán vị 4.492 từ gợi ý bằng seed 42, giữ các từ trả lời. Hàng bỏ giới hạn photo xét tất cả từ bên ngoài 32 vị trí đầu của sketch. Không dò trọng số.

## Kết quả không dùng nhãn trong suy luận

| Cấu hình | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
|P376 gốc|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 bốn bản|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|
|Một gợi ý|78,190 / 84,805 / 5,875 / 60,155|78,259 / 76,143 / 4,742 / 34,105|
|Một gợi ý, khớp tổng trọng số|78,581 / 85,049 / 5,656 / 57,460|78,799 / 76,745 / 4,593 / 32,907|
|Tráo từ gợi ý|78,536 / 85,051 / 5,600 / 56,801|78,894 / 76,847 / 4,561 / 32,660|
|Bỏ giới hạn 32 phía photo|78,527 / 85,012 / 5,663 / 57,278|78,838 / 76,799 / 4,601 / 33,028|
|Hai gợi ý khác nhau|78,520 / 85,015 / 5,656 / 57,294|78,842 / 76,804 / 4,593 / 33,007|

Mọi dòng giữ cùng photo. Trắng nghĩa là không có ảnh đúng trong top 200. Hạng đầu tính từ 1.

| Hai gợi ý trừ từng mốc | Δ mAP Ext-1 [95%] | Δ mAP Ext-2 [95%] |
|---|---:|---:|
| P376 gốc | +2,078 [1,012 đến 3,406] | +3,520 [1,805 đến 5,380] |
| P376 bốn bản | −0,099 [−0,301 đến 0,159] | −0,058 [−0,123 đến 0,006] |
| Một gợi ý | +0,331 [−0,008 đến 0,606] | +0,583 [0,079 đến 1,422] |
| Một gợi ý, khớp tổng trọng số | −0,060 [−0,152 đến 0,038] | +0,044 [−0,057 đến 0,208] |
| Tráo từ gợi ý | −0,015 [−0,262 đến 0,287] | −0,052 [−0,116 đến 0,012] |
| Bỏ giới hạn 32 phía photo | −0,007 [−0,014 đến 0,000] | +0,004 [0,001 đến 0,007] |

Mọi hiệu dưới đây trừ P376 bốn bản. Phần tăng và phần mất cộng trên các truy vấn được lợi hoặc bị hại, cùng chia cho toàn bộ số truy vấn.

| Cách chấm | Ext-1 tăng / mất / ròng | Lớp tăng | Ext-2 tăng / mất / ròng | Lớp tăng |
|---|---:|---:|---:|---:|
| Một gợi ý | +0,429 / −0,858 / −0,429 | 4/25 | +0,226 / −0,867 / −0,641 | 6/21 |
| Một gợi ý, khớp tổng trọng số | +0,126 / −0,164 / −0,039 | 6/25 | +0,057 / −0,159 / −0,101 | 9/21 |
| Tráo từ gợi ý | +0,001 / −0,085 / −0,084 | 2/25 | +0,000 / −0,007 / −0,006 | 7/21 |
| Bỏ giới hạn 32 phía photo | +0,154 / −0,246 / −0,092 | 6/25 | +0,074 / −0,136 / −0,062 | 8/21 |
| Hai gợi ý khác nhau | +0,141 / −0,240 / −0,099 | 6/25 | +0,074 / −0,132 / −0,058 | 8/21 |

## Độ phủ và chi phí của đề cử nhầm

| Split | Sketch có tên sau 32 | Tên có thể nhận liên tưởng | Tên đúng được hai từ gợi ra | Số tên được gợi ra TB | Photo đúng tăng điểm TB | Photo sai tăng điểm TB |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | 3588 | 3284 | 427 (11,9%) | 9,81 | 181,2 (26,5%) | 677,1 (4,1%) |
| Ext-2 | 3964 | 3768 | 773 (19,5%) | 10,86 | 182,8 (30,3%) | 819,5 (6,9%) |

Độ phủ lấy mẫu số là số sketch có tên lớp một token sau hạng 32 trong P376 bốn bản. Việc đo tên được gợi ra diễn ra trước khi xét từng photo. Số tên được gợi và số photo tăng điểm lấy trung bình trên toàn bộ truy vấn. Tỷ lệ ở hai cột cuối tính trong từng loại cặp đúng hoặc sai. Photo đúng có tỷ lệ được cộng điểm cao hơn nhưng photo sai có số lượng tuyệt đối lớn. Không thể suy trực tiếp biến động mAP từ số cặp được cộng điểm vì còn phụ thuộc độ lớn và vị trí. Phần AP ròng ở đúng 427 / 773 sketch quy tắc gợi được tên thật là +0,109 / +0,029 điểm trên toàn tập. Cộng cả nhóm có tên sau hạng 32 cho +0,055 / −0,032.

## Đánh giá giả định có đáp án

Dùng lại phép X ngoài của [lần trước](NAME_EXCHANGE_RESULTS.md). Đổi chỗ xác suất tên thật của sketch với từ dẫn đầu chỉ khi tên thật đứng ngoài 32 ở sketch và ở trong 32 của photo đang xét. Hàng thứ hai còn buộc hai từ sketch cùng gợi đúng tên này. Cả hai hàng dùng nhãn chỉ trong evaluator. Hiệu sau chỉ đo phần cơ hội bao phủ được dưới phép đổi đã chọn.

| Can thiệp dùng đáp án | Δ so P376 bốn bản Ext-1 | Δ so P376 bốn bản Ext-2 |
|---|---:|---:|
| Dùng đúng tên ngoài 32 khi photo đề cử | +9,809 [7,169 đến 12,831] | +12,879 [7,839 đến 18,729] |
| Tương tự, chỉ khi hai gợi ý cùng chỉ đúng tên | +0,584 [0,094 đến 1,401] | +0,747 [0,257 đến 1,350] |

Ngay cả hiệu của phép đổi có đáp án giới hạn theo độ phủ cũng thấp hơn phần còn thiếu 2,82 / 1,42 tới P376 gốc cộng 5. Đây không phải cận trên cho các thuật toán khác. Dừng theo tiêu chí đã khóa, không chỉnh trọng số.

## Tái lập

Từ môi trường và các đầu ra của [đổi thứ tự tên](NAME_EXCHANGE_RESULTS.md), chạy `python -u ../patchstudy/association_usf.py > association_usf.log` và `python -u ../patchstudy/association_cues.py > association_cues.log` trong thư mục `out`. Khi runtime không có tokenizer OpenAI CLIP, tạo nội dung `usf_dictionary.dat` bằng hàm `dictionary()` trên máy có tokenizer và đặt cạnh script trong runtime. Mã băm của cả hai CSV và bảng đã ánh xạ được kiểm trong mã. SHA-256 của danh sách token đã giải mã là `b29fb2cecd84aae288a1d434ab0b24f3f9e57ca00369a9d9888d31d45090c8ce`. Không xuất bản bảng, ảnh hay cache.

Chạy qua training-free.ipynb trên A100-SXM4-40GB. Cố định bảy ma trận điểm bằng SHA-256 trước khi nạp nhãn cho evaluator. Trong kiểm tra độc lập, dùng 12 sketch mỗi split có thay đổi thật ở cặp thử, thêm ảnh điểm cao hơn, nhân bản, đảo thứ tự và bỏ ứng viên, thay sketch khác và mã hóa lại từ pixel. Sai số dưới 6,42 × 10⁻⁷. Phép tính cặp gợi ý khớp cách liệt kê dưới 1,22 × 10⁻¹⁵ trên mẫu. Không có photo nào dùng thông tin từ photo khác.

Giữ mọi ảnh trùng. Hoán vị phá hòa seed 42. Chạy lại KD-SBIR với 9 tiến trình, gồm cả hai hàng dùng nhãn trong đánh giá. Khoảng 95% ghép theo lớp bằng 10.000 lần bootstrap seed 42. Hai split đã dùng để phát triển, chưa hiệu chỉnh nhiều lựa chọn và chưa đánh giá chuyển giao. Không dùng TU-Berlin.

Sai khác giữa năm chỉ số trung bình của các mốc được chấm lại và tệp đã khóa dưới 3 × 10⁻¹³. Sai số lớn nhất từng truy vấn giữa cách tính trực tiếp và KD-SBIR dưới 0,000020 điểm. Ext-1 có 14.179 sketch và 17.100 photo. Ext-2 có 12.694 sketch và 12.552 photo.
