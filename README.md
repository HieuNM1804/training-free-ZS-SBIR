# CLIP ảnh–ảnh · P107 đến P160

[Tra theo phép toán và tìm các hàng trùng nhau](docs/results/visual-study/operations.md)

[Chấm chuyển giao P117](docs/results/visual-study/P117/README.md) · [Kiểm định P131](docs/results/visual-study/P131/README.md)

| Cấu hình | Ext‑1 @all | Ext‑2 @200 | TU @all | Trung bình |
|---|---:|---:|---:|---:|
| CLIP | 30.161 | 36.176 | 29.087 | 31.808 |
| FP | 69.159 | 64.692 | 65.640 | 66.497 |
| Qproj | 70.186 | 65.504 | 67.037 | 67.576 |
| P01 | 70.326 | 66.157 | 68.338 | 68.273 |
| Psham | 70.353 | 66.234 | 68.737 | 68.441 |

Psham là đối chứng tráo vị trí. P01 không vượt đối chứng này. P117 là kiểm tra chuyển giao thăm dò. P131 bị loại trên Ext‑1.

Các báo cáo giữ nội dung thí nghiệm. Tệp phiên, dữ liệu từng ảnh và các gói chạy cục bộ được nhắc tới trong báo cáo nằm ngoài bản công khai. Mỗi liên kết mã trỏ tới một commit cố định.

| Lượt | Báo cáo | Mã |
|---|---|---|
| P107 | [Cắt đường attention vào MLP cuối làm sketch mất thông tin](docs/results/visual-study/P107/README.md) | [visual-edge-audit](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/93338854ecdfd190725ce5c674f4d55dee53b714/experiments/visual_edge_audit) |
| P108 | [Chọn patch và đọc vector cuối tương tác với nhau](docs/results/visual-study/P108/README.md) | [visual-readout-separation](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/0297aa67ed9768ed4b84020468c9127b1a6511ed/experiments/visual_readout_separation) |
| P109 | [CLS làm tăng tổn thất khi tự chọn patch](docs/results/visual-study/P109/README.md) | [visual-routing-mediation](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/d49e6451febbc5eb47c05f81f97466d85680a47e/experiments/visual_routing_mediation) |
| P110 | [Bỏ cùng một thành phần cho sketch và photo tác động trái dấu](docs/results/visual-study/P110/README.md) | [visual-cls-direction](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/93683f6e9376c3510c4dc4aba8d2fbf209d9d382/experiments/visual_cls_direction) |
| P111 | [Hướng cố định nào có thể giải thích tác động của CLS?](docs/results/visual-study/P111/README.md) | [visual-cls-origin](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/b53cc3d9535afb3f1f1278e8f1b915eaaff1932b/experiments/visual_cls_origin) |
| P112 | [Tách đường CLS vào patch tại block 11](docs/results/visual-study/P112/README.md) | [visual-cls-relay](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/69bf6164ee0b558f94ac97708f7d388f316a1df4/experiments/visual_cls_relay) |
| P113b | [Cùng cặp sai ở các tầng nào?](docs/results/visual-study/P113b/README.md) | [visual-depth-trace](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/c29226f30c66f826ae13e8f014e8deebe01a3317/experiments/visual_depth_trace) |
| P114 | [Giữ đường vào MLP 11 không vượt đối chứng tráo vị trí](docs/results/visual-study/P114/README.md) | [visual-context-write](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/04a0bfa18e16fb09e58ffcebad88a3f201620234/experiments/visual_context_write) |
| P115 | [Biên lớn hơn, lỗi mới cũng nhiều hơn](docs/results/visual-study/P115/README.md) | [visual-rank-loss](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/ce945f4271a161b03ffc306cbe7e7f355aa772f6/experiments/visual_rank_loss) |
| P116b | [Hướng của logit trong value mang thông tin nhận lớp](docs/results/visual-study/P116b/README.md) | [visual-selection-write](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/b010e1889492b5ada88371895dd7c15ec4ea90a6/experiments/visual_selection_write) |
| P117 | [Cắt đường cộng attention phía photo có chuyển giao?](docs/results/visual-study/P117/README.md) | [visual-locked-transfer](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/8542ca242018ac9619d37586ea504e0eec38d9ea/experiments/visual_locked_transfer) |
| P118 | [Cùng mAP có sửa cùng lỗi trên Ext‑1?](docs/results/visual-study/P118/README.md) | [visual-flip-overlap](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/2fd04576c7418d72f92c44cf206ba739569c5d9d/experiments/visual_flip_overlap) |
| P119 | [Tách tác động cặp patch trong MLP 11](docs/results/visual-study/P119/README.md) | [visual-patch-interaction](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/56835161ab85856d8c1d89e7a091045871300b41/experiments/visual_patch_interaction) |
| P120 | [Hướng thay đổi do đúng vị trí chưa cải thiện toàn bảng](docs/results/visual-study/P120/README.md) | [visual-angle-exchange](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/7ee6c8f5203f671a52f20676eb41a09d3bffa725/experiments/visual_angle_exchange) |
| P121 | [Ảnh sai lặp giữa các lớp sketch](docs/results/visual-study/P121/README.md) | [visual-photo-recurrence](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/b136d74fe736b084b42818ae1e7c79d27e42639c/experiments/visual_photo_recurrence) |
| P122 | [Những photo sai lặp lại giữa các lớp sketch](docs/results/visual-study/P122/README.md) | [visual-recurrence-path](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/d255f8e0cd93faa3eaf03cf44a7131553c8ffbe7/experiments/visual_recurrence_path) |
| P123 | [Thay cách đọc sketch có làm một photo hấp dẫn nhiều lớp cùng lúc?](docs/results/visual-study/P123/README.md) | [visual-role-change](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/40758175f9b846daebd4c2526997ba89f4be9c3b/experiments/visual_role_change) |
| P124 | [Dịch chung có khiến ảnh sai vượt ảnh đúng?](docs/results/visual-study/P124/README.md) | [visual-secant](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/4ce5688ad0a748a44892c8b82b35ee29001e0637/experiments/visual_secant) |
| P125 | [Đổi nguồn trong lớp](docs/results/visual-study/P125/README.md) | [visual-source-switch](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/a5e311eb6e6af146259136d277c0ae21a2ddb7c3/experiments/visual_source_switch) |
| P126 | [Tín hiệu khi đổi bản vẽ](docs/results/visual-study/P126/README.md) | [visual-redraw](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/65feb17553dee5fce6f906130721c1522a6ec8f4/experiments/visual_redraw) |
| P127 | [Độ nhạy của patch không dự báo đúng mức cải thiện](docs/results/visual-study/P127/README.md) | [visual-patch-dispersion](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/07d8f8e6e728557b9b976dc8cb1e6c3add4cf318/experiments/visual_patch_dispersion) |
| P128 | [Lợi ích trên cặp sai CLIP gốc khi đổi sketch](docs/results/visual-study/P128/README.md) | [visual-fixed-errors](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/001b24d48657bb4427973ff90d83e7b02f1a8b99/experiments/visual_fixed_errors) |
| P129 | [Mức tăng gần nhau đến từ những cặp nào?](docs/results/visual-study/P129/README.md) | [visual-shared-pairs](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/cb9e074c9faa5f8bd276f9c7eec344b4ab0b4ed5/experiments/visual_shared_pairs) |
| P130 | [Đối chứng trên ảnh âm liền hạng](docs/results/visual-study/P130/README.md) | [visual-local-null](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/1ad0d0a47ae8735dc70287e0a2d612938fffbd0f/experiments/visual_local_null) |
| P131 | [Tách tín hiệu chọn patch khỏi nội dung đọc](docs/results/visual-study/P131/README.md) | [visual-selection-axis](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/e9a637a68bf18c86d3e781c0b0600a9e21746525/experiments/visual_selection_axis) |
| P132 | [Bất đối xứng sketch và photo khi bỏ tọa độ chọn patch](docs/results/visual-study/P132/README.md) | [visual-side-contrast](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/92b4684a015d45d3b44c246115b0e0a39bf28347/experiments/visual_side_contrast) |
| P133 | [Tín hiệu độ tập trung có giải thích hai phía?](docs/results/visual-study/P133/README.md) | [visual-concentration](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/76bd543a3cfed1486573806debd502d112ee86fd/experiments/visual_concentration) |
| P134 | [Xếp đúng riêng từng chiều và phân biệt hai lớp](docs/results/visual-study/P134/README.md) | [visual-reciprocal-test](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/c9e6489020ad2ae2ffb7a4c0bddd3db75f928bbc/experiments/visual_reciprocal_test) |
| P135 | [Tổng biên đã dương trước khi sửa](docs/results/visual-study/P135/README.md) | [visual-contrast-ceiling](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/4d00aa4d8413690bef4567218daa0efba713bf49/experiments/visual_contrast_ceiling) |
| P136 | [Giới hạn của một dịch điểm cộng chung cho mỗi photo](docs/results/visual-study/P136/README.md) | [visual-conflicts](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/adb5f28cffc6386a2903d9c61885698afc9c099e/experiments/visual_conflicts) |
| P137 | [Xung đột mới xuất hiện thế nào khi đọc patch?](docs/results/visual-study/P137/README.md) | [visual-conflict-flow](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/0965b6b74d29d90f905a65ad4d45b59c0b65c66f/experiments/visual_conflict_flow) |
| P138 | [Đối chứng thay photo trong cùng cặp lớp](docs/results/visual-study/P138/README.md) | [visual-conflict-control](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/f0881b5ca436e5182e7b9ccb8e3a3cc04f77ca3f/experiments/visual_conflict_control) |
| P139 | [Làm đều các hướng chung giữa head làm mất điểm](docs/results/visual-study/P139/README.md) | [visual-head-geometry](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/3eb14c60756c4fd89d2d82e7ecf928e786e37021/experiments/visual_head_geometry) |
| P140 | [Các khoảng điểm giao nhau](docs/results/visual-study/P140/README.md) | [visual-monotone-conflict](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/f178622b3321c3f996b951e47e2201fbcca68673/experiments/visual_monotone_conflict) |
| P141 | [Cặp sai đòi ưu tiên trái chiều](docs/results/visual-study/P141/README.md) | [visual-interval-packing](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/0854d2afcd0331725f5cc7de911ec3525fd9405d/experiments/visual_interval_packing) |
| P142 | [Kết luận đảo chiều khi giữ cả cặp đúng](docs/results/visual-study/P142/README.md) | [visual-dominance](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/7b2f3c0f736dee343ddc8e4d7cf1d90ce61eb2c8/experiments/visual_dominance) |
| P143 | [Độ dài patch và lỗi đảo hạng tại attention 11](docs/results/visual-study/P143/README.md) | [visual-radius-carry](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/798940e688787f349dadb01ea77b947897b6e9fd/experiments/visual_radius_carry) |
| P144 | [Vai trò của ngữ cảnh trong QuickGELU, kế hoạch đã khóa](docs/results/visual-study/P144/README.md) | [visual-gate-evidence](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/c37b26af1b8c9c6b161889b20cb9d845024abb2f/experiments/visual_gate_evidence) |
| P145 | [Hai phía cùng thay đổi ở attention 11](docs/results/visual-study/P145/README.md) | [visual-depth-interaction](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/6805b7ba8a09ea00b08a64f3a39fb0a358e3dc8e/experiments/visual_depth_interaction) |
| P146 | [Lỗi xuất hiện ở nhiều tầng khi CLIP gốc cũng sai](docs/results/visual-study/P146/README.md) | [visual-depth-selection](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/fdca5c9ce176ea7183f333495b000b025ff022c3/experiments/visual_depth_selection) |
| P147 | [Dịch toàn bộ patch mà vẫn giữ Gram](docs/results/visual-study/P147/README.md) | [visual-rigid-translation](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/6867897823dccf1365215649f7768621bb50e102/experiments/visual_rigid_translation) |
| P148 | [Bỏ CLS hay tăng tín hiệu patch?](docs/results/visual-study/P148/README.md) | [visual-prior-audit](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/6831de1073d167b048f59d2b5d9d6ff14712afb2/experiments/visual_prior_audit) |
| P149 | [Mất thứ hạng của ảnh nguồn ở attention 11](docs/results/visual-study/P149/README.md) | [visual-source-contrast](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/c9fe6a4119202a8527ec2693d350a455092b31ba/experiments/visual_source_contrast) |
| P151 | [Chuyển thứ hạng giữa các tầng](docs/results/visual-study/P151/README.md) | [visual-rank-transport](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/c2cdc3ca989cbda7edf3faf664466f4dde6e6e7c/experiments/visual_rank_transport) |
| P150 | [Sketch và photo ở attention 11](docs/results/visual-study/P150/README.md) | [visual-source-side](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/f2efd988f97f046106bd7bccc3c68078941e4f1a/experiments/visual_source_side) |
| P152 | [Hướng can thiệp có phụ thuộc từng sketch?](docs/results/visual-study/P152/README.md) | [visual-side-reversal](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/02ade6cbba11ae7c98c6574d337297c46b0dc2d1/experiments/visual_side_reversal) |
| P153 | [Còn bao nhiêu lỗi sau khi MLP 11 đã sửa?](docs/results/visual-study/P153/README.md) | [visual-repair-budget](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/d65edb651266dc8c4c49e97a6839c0a74872ae48/experiments/visual_repair_budget) |
| P154 | [Các patch cùng được ưu tiên có gây hại?](docs/results/visual-study/P154/README.md) | [visual-swap-audit](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/069c1b39a9de7f25f55c7d5cb5ef4440ac10515b/experiments/visual_swap_audit) |
| P155 | [Dấu hiệu về độ khó và lợi ích riêng của prefix](docs/results/visual-study/P155/README.md) | [visual-query-specificity](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/e3f938f0f77cead3724be5d7136d3d0db4145110/experiments/visual_query_specificity) |
| P156 | [Đổi value làm mất hạng kể cả khi cố định attention](docs/results/visual-study/P156/README.md) | [visual-value-contrast](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/971bb3f6c9a2d14857496ce0ad2bc05fbac58f8c/experiments/visual_value_contrast) |
| P157 | [Giữ lại hướng cập nhật có báo trước lỗi?](docs/results/visual-study/P157/README.md) | [visual-value-survival](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/2981c0161ae0a18e80826c8f988d28b76562f69a/experiments/visual_value_survival) |
| P158 | [Giữ phần cập nhật trong không gian tương phản cũ](docs/results/visual-study/P158/README.md) | [visual-value-support](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/4f0d819432b5c8ee58d77fe9ca49d44fd31298fc/experiments/visual_value_support) |
| P159 | [Hai dịch chuyển bù một phần biên cosine, chưa bù thứ hạng](docs/results/visual-study/P159/README.md) | [visual-value-interaction](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/b4efebb799c039e4f588f09bd23870ea9fbaf3a7/experiments/visual_value_interaction) |
| P160 | [Đảo thứ tự attention không dự báo đáng tin cậy lợi ích AP](docs/results/visual-study/P160/README.md) | [visual-query-invariance](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/0977147231127faf752b70896b1c0136563e69f8/experiments/visual_query_invariance) |
