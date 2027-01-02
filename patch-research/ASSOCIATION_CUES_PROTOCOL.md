# Hai từ của sketch có cùng gợi lại một tên do photo đề xuất?

## Giả thuyết và ranh giới

Trong [thí nghiệm dùng đáp án](NAME_EXCHANGE_RESULTS.md), đổi đúng một tên sau hạng 32 của sketch với tên đứng đầu khi photo đề cử nó tăng 9,81 / 12,88 điểm so với **P376 bốn bản**. [Cứ nhận các đề cử FP](FP_ADMISSION_RESULTS.md) lại nâng cả ảnh sai. Thử duy nhất một cơ chế không nhãn. Nếu hai từ khác nhau được sketch gợi lên đều khiến người đọc nghĩ đến cùng một từ w, kiểm tra xem đó có phải tín hiệu riêng cho photo đề cử w không.

Dùng bảng thống kê trực tiếp của [Nelson, McEvoy và Schreiber](https://digitalcommons.usf.edu/psy_facpub/2437/) từ [bản CSV USF](https://networks.skewed.de/net/word_assoc_usf). Đây là dữ liệu từ vựng bổ sung, không có mô hình hay ảnh bổ sung. Không dùng tên các lớp đích. Chỉ dùng số người trả lời w khi đọc i chia cho số người được hỏi i. Không lan truyền qua từ trung gian, không có đường đi qua ảnh. [Nghiên cứu về Remote Associates Test](https://doi.org/10.1111/cogs.13145) đã xem xét phục hồi một từ từ nhiều gợi ý. Điểm cần kiểm tra riêng cho truy hồi là tác dụng của ràng buộc hai gợi ý khác nhau trong sketch đối với từ một photo đề xuất. Chưa nhận đóng góp mới từ sử dụng liên tưởng. Hạn chế là gợi ý do CLIP sinh ra có thể tương quan cao, không tương đương gợi ý độc lập của người.

## Công thức duy nhất

Giữ mốc q·p từ [P376 bốn bản](MATCHED_BASELINES_RESULTS.md). Gọi I và J là 32 từ đứng đầu sketch và photo. Với i thuộc I, aᵢ(w) = qᵢ n(i,w)/N(i) khi hai chuỗi có đối ứng chính xác trong từ điển CLIP, và bằng 0 nếu vắng. Bỏ tự liên hệ, không phân phối lại khối lượng còn thiếu. Đặt r(w) = √[∑ᵢ∑ⱼ≠ᵢ aᵢ(w)aⱼ(w)]. Tổng trong căn là xác suất hai lần lấy từ độc lập từ q cho ra hai gợi ý khác nhau thuộc I và cùng được trả lời là w. Căn bậc hai chuyển về cùng bậc theo xác suất sketch. Nếu chỉ có một gợi ý, r bằng 0. Tính chính xác, không lấy mẫu.

Điểm kiểm tra là q·p + ∑_{w thuộc J và không thuộc I} p(w) r(w). Không dò hệ số hay số lượng từ. Tính hạng bằng float64, top 32 khóa theo kiểm tra trước. Giữ nguyên mọi hạng tử cũ. Tín hiệu thêm có thể giúp ảnh sai. Không đổi thứ tự từ bằng nhãn khi suy luận.

## Đối chứng

- Mốc P376 bốn bản để trừ phần tăng riêng. So toàn cấu hình với P376 gốc. Không báo mức tăng của cơ chế so với FP.
- Bỏ yêu cầu hai gợi ý khác nhau cho r bằng tổng aᵢ. Thêm đối chứng một gợi ý có cùng tổng r trên toàn bộ các từ ngoài I cho từng sketch trước khi đối chiếu J.
- Tráo ID các từ gợi ý có trong bảng, seed 42, giữ mỗi dòng thống kê và mỗi cột đích. Tách tầm quan trọng của liên hệ thật.
- Giữ hai gợi ý, bỏ giới hạn J phía photo nhưng vẫn yêu cầu ngoài I. Hỏi việc để photo đề cử có cần thiết không.
- Sau khi khóa toàn bộ điểm, kiểm tra số sketch có tên đích ngoài I mà quy tắc phục hồi được, phần tăng và phần hại AP. Đo hậu kiểm nếu chỉ cho dùng phép X ngoài của lần trước khi ít nhất hai từ ủng hộ tên đích. Đây là đo độ phủ bằng nhãn tại mức đổi chỗ tối đa cố định của phép trước, không phải điểm hệ thống.

## Quyết định

Muốn tiếp tục, điểm thật phải tăng trên cả hai split so với bốn bản, có lợi thế trước đối chứng một gợi ý cùng khối lượng và tráo, đồng thời độ phủ phải đủ để có triển vọng bù thiếu hụt +2,82 / +1,42 từ bốn bản tới mục tiêu P376 gốc cộng 5. Nếu không, dừng cơ chế này, không điều chỉnh trọng số. Sketchy Ext-1 mAP@all và P@100, Ext-2 mAP@200 và P@200, trắng top 200, hạng đúng đầu trung bình, mọi bản trùng. CLIP ViT-B/32 cùng checkpoint, A100 qua training-free.ipynb. Bootstrap lớp ghép cặp 10.000 lần seed 42, KD-SBIR phát lại, kiểm điểm độc lập khi thay đổi các ảnh khác từ pixel trong sai số 2 × 10⁻⁴, không mở TU-Berlin. Không đưa nguyên liệu từ vựng, ảnh hay đặc trưng lên Git.
