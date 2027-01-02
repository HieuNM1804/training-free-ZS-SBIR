# Một đề xuất của photo có được cùng vị trí trên sketch xác nhận theo hai cách?

## Chọn cơ chế

[Giới hạn một đề xuất](PROPOSAL_BOUNDS_RESULTS.md) nâng một từ ngoài 32 đầu sketch lên mức hạng 32, không đổi bất kỳ từ mạnh nào. Biết chính tên cần tìm cho +4,76 / +7,31 điểm. Nâng đề xuất có lợi nhất về điểm cho mọi photo gây lỗi lớn. Cần bằng chứng để từ chối. [P490](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P490/README.md) từng quan sát trên một nhóm có đối chứng tên đúng được đọc từ patch dễ trở lại top 32 hơn. [Xóa riêng ô mực](STROKE_WITNESS_RESULTS.md) chọn giữa hai từ gần nhau không đủ dư địa. [Chỉ số nhạy](INK_GEOMETRY_RESULTS.md) còn kém cách dùng hai bản không cần 16 lượt phụ. Chỉ kiểm một cơ chế trên hai bảng đặc trưng đã tính, không thử các ngưỡng sau chấm.

## Dự đoán vị trí và phép thử

Mọi từ w ngoài 32 của q P376 đều có thể do một photo đề xuất. Với từng ô có mực (ngưỡng 128 của [mã xóa](patchstudy/stroke_erase.py)), đọc vector value chiếu như [FP từng patch](patchstudy/allpatch.py), lấy phân bố từ l_i với cùng bảng chữ và hệ số 90. Vị trí chứng kiến là argmax_i l_i(w). Độc lập với phép chọn vị trí đó, tìm vị trí mà xóa ô khỏi RGB làm **giảm xác suất q(w) nhiều nhất**, tức argmin_i q_{−i}(w) với đầu đọc Q của P376. Các đầu đọc đều có ngữ cảnh chung. Chúng không phải hai mẫu độc lập xác suất.

Chấp nhận w nếu chính cùng một ô đạt hai cực trị, w nằm trong 32 từ cao nhất trên ô này và xóa nó thực sự làm q(w) giảm. Phá hòa theo thứ tự raster. Sketch không có ô mực thì bỏ qua đề xuất. Mỗi photo đề cử 32 tên p lớn nhất. Lấy điểm P376 cộng đúng một mức tăng lớn nhất p[w](q_hạng32 − q[w]) trong các tên đủ điều kiện. Nếu không có thì giữ nguyên. Không đổi tử số các từ mạnh hay chuẩn hóa lại. Một sketch chỉ cần lập danh sách hợp lệ một lần.

## Đối chứng và điều kiện dừng

So FP, P376, hai bản. Bỏ điều kiện vị trí bằng cách cho mọi tên có mặt trong 32 từ đầu của ít nhất một ô mực, báo thêm bỏ xóa nhưng vẫn yêu cầu nằm trong 32 của ô chứng kiến. Bỏ điều kiện top 32 trên ô, giữ trùng vị trí và giảm xác suất. Tráo ánh xạ vị trí xóa trong từng sketch bằng hoán vị đều trên ô mực seed 42, ngẫu nhiên cố định theo số ô, không phụ thuộc chỉ số truy vấn. Đối chứng cùng số tên trên từng sketch, chọn theo q trong các ứng viên của ô chứng kiến. Hàng nâng vô điều kiện. Không dùng hàng phụ như đề xuất riêng.

Hậu kiểm sau xếp hạng. Đếm tỷ lệ tên đích trong các tên được chấp nhận khi nó vắng khỏi 32 từ đầu q, báo tách theo hạng 33–512 và sau 512. Tách chính xác mức thay đổi AP từ việc chỉ nâng điểm các photo đúng và chỉ nâng điểm photo sai bằng trung bình hai thứ tự can thiệp, kể cả mẫu số @200. Hai hàng này dùng đáp án, chỉ xác định phần hại. So thay đổi [nhóm đích C chỉ photo](INVERSION_TERMS_RESULTS.md) theo quyết định P376 gốc, nhóm 111 C có tên ở cả hai. Dừng nếu kém P376, hai bản, tráo hoặc chọn theo q cùng số lượng, nếu không giảm phần mất ở nhóm đích, hoặc thiếu bằng chứng cho chi phí thêm nhiều lượt. Kiểm tra từ pixel, bao gồm trường hợp có nâng điểm nếu có trên mẫu. Sai khác điểm tối đa cho phép 2 × 10⁻⁴. A100, đủ hai gallery, KD-SBIR, giữ ảnh trùng, phá hòa và bootstrap ghép lớp 10.000 lượt seed 42. Không dùng TU-Berlin.

[Zeiler và Fergus](https://arxiv.org/abs/1311.2901) đã phân tích đáp ứng qua che vùng. [Phân rã CLIP bằng text](https://arxiv.org/abs/2310.05916) và [CLIP Surgery](https://arxiv.org/abs/2304.05653) đã nghiên cứu mối liên hệ vị trí và tên. [Can thiệp cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/3449f586/experiments/patch_necessity/experiment.json) bỏ thông điệp value trong block cuối. Ở đây dùng cực trị của hai đầu đọc và xóa từ pixel để cho phép tăng một từ yếu giữa một cặp ảnh. Chưa xem đó là bằng chứng tính mới hoặc định vị đúng bộ phận.
