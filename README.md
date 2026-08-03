# ValuDrive AI — Tài liệu chuyên sâu về ba mô hình AI

ValuDrive sử dụng ba pipeline học máy cho hai bài toán khác nhau:

1. **Extra Trees Regressor + TargetEncoder**: mô hình chính để định giá xe cũ.
2. **CNN 1D + LSTM**: mô hình định giá neural, hiện đóng vai trò dự phòng và phục vụ trực quan hóa cách mạng neural xử lý chuỗi vòng đời xe.
3. **TF-IDF ký tự + Logistic Regression**: mô hình NLP phân loại đánh giá của người dùng thành tích cực hoặc tiêu cực; mô hình này **không tham gia tính giá xe**.

Tài liệu này chỉ tập trung vào dữ liệu, cách học, cách suy luận, kết quả, giới hạn và cách chạy ba mô hình trên.

## 1. Ba mô hình nằm ở đâu trong quá trình xử lý?

| Pipeline | Đầu vào | Đầu ra | Vai trò khi ứng dụng chạy |
|---|---|---|---|
| Extra Trees | 13 đặc trưng của xe | Tỷ lệ giá còn lại, sau đó quy đổi thành triệu VNĐ | Mô hình định giá chính |
| CNN 1D + LSTM | Chuỗi vòng đời giả lập gồm 6 bước × 14 đặc trưng | Tỷ lệ giá còn lại, sau đó quy đổi thành triệu VNĐ | Dự phòng khi Extra Trees không nạp được; đồng thời tạo activation cho trang mô hình AI |
| TF-IDF + Logistic Regression | Nội dung đánh giá bằng tiếng Việt | Nhãn `tich_cuc`/`tieu_cuc` và xác suất tích cực | Phân tích cảm xúc đánh giá, độc lập với giá xe |

Luồng chọn mô hình định giá trong `predictor/views.py` là:

```text
Thông tin xe
    |
    v
car_extra_trees.pkl nạp thành công?
    | Có                              | Không
    v                                  v
Extra Trees                      car_cnn_lstm.keras nạp được?
    |                                  | Có
    v                                  v
Giá dự đoán                      CNN 1D + LSTM
                                       |
                                       v
                                  Giá dự đoán
```

Hai mô hình định giá không được ensemble, không lấy trung bình và không bỏ phiếu. Khi cả hai artifact đều có mặt, kết quả giá trên website đến từ **Extra Trees**. Mô hình cảm xúc chạy ở một luồng riêng khi người dùng gửi đánh giá.

## 2. Dữ liệu chung cho hai mô hình định giá

### 2.1 Tập dữ liệu và đơn vị

Hai mô hình đọc `predictor/cars_dataset.csv`. Snapshot hiện tại có **16.845 dòng** và 13 cột nguồn:

| Nhóm | Cột | Ý nghĩa |
|---|---|---|
| Danh mục | `hang_xe`, `ten_xe` | Hãng và dòng xe |
| Danh mục | `nhien_lieu`, `hop_so` | Nhiên liệu và hộp số |
| Danh mục | `tinh_trang`, `xuat_xu`, `mau_xe` | Tình trạng, xuất xứ và màu xe |
| Số | `nam_san_xuat` | Năm sản xuất |
| Số | `km_da_di` | Tổng quãng đường đã đi |
| Số | `so_chu_so_huu` | Số chủ sở hữu |
| Số | `gia_goc_trieu_vnd` | Giá gốc/tham chiếu, đơn vị triệu VNĐ |
| Nhãn | `gia_ban_trieu_vnd` | Giá bán dùng làm nhãn, đơn vị triệu VNĐ |
| Nguồn nhãn | `nguon_gia` | `gia_uoc_luong` hoặc `gia_giao_dich_thuc` |

Snapshot hiện tại có 16.845/16.845 dòng mang nguồn `gia_uoc_luong`; chưa có dòng `gia_giao_dich_thuc`. Điều này rất quan trọng: mô hình đang học để tái tạo quy luật ước lượng trong dữ liệu nhiều hơn là học trực tiếp từ giao dịch thị trường đã xác minh. Chỉ số test cao vì thế không đồng nghĩa với độ chính xác tương đương trên thị trường thực.

`predictor/prepare_cars_dataset.py` giữ lại nguồn của nhãn, loại năm sản xuất ở tương lai, loại bản ghi trùng và chuẩn hóa schema. Khi phải ước lượng giá, script dùng ánh xạ giá theo hãng/dòng cùng hàm khấu hao theo tuổi và số kilomet. `predictor/generate_dataset.py` cũng có thể sinh dữ liệu mô phỏng từ các quy tắc khấu hao. Đây là lý do cần đánh giá mô hình trên dữ liệu giao dịch thật trước khi dùng cho quyết định mua bán thực tế.

### 2.2 Hai đặc trưng dẫn xuất

Từ dữ liệu nguồn, hệ thống tạo thêm:

```text
tuoi_xe    = max(nam_tham_chieu - nam_san_xuat, 0)
km_per_year = km_da_di / (tuoi_xe + 1)
```

`+1` ở mẫu số ngăn chia cho 0 đối với xe mới. Khi dự đoán hiện tại, `nam_tham_chieu` là năm hệ thống. Khi ước tính giá ở một năm tương lai, code có thể truyền năm tham chiếu khác để tuổi xe thay đổi.

### 2.3 Vì sao mô hình dự đoán tỷ lệ thay vì dự đoán giá trực tiếp?

Cả Extra Trees và CNN–LSTM đều học mục tiêu:

```text
target_ratio = gia_ban_trieu_vnd / gia_goc_trieu_vnd
```

Khi suy luận:

```text
ratio_du_doan = clip(model_output, 0.05, 1.20)
gia_du_doan   = ratio_du_doan × gia_goc
```

Giới hạn `[0,05; 1,20]` ngăn kết quả âm, quá sát 0 hoặc vượt quá 120% giá gốc. Học tỷ lệ giúp mô hình biểu diễn mức giữ giá/khấu hao trên nhiều phân khúc; giá gốc đóng vai trò neo quy mô tiền. Đổi lại, sai số hoặc thiên lệch trong `gia_goc` truyền thẳng vào giá cuối cùng.

Khi website chạy, `gia_goc` không được người dùng nhập trực tiếp. `load_car_options()` lấy **trung vị** `gia_goc_trieu_vnd` của từng cặp hãng–dòng trong dataset. Vì vậy hai xe cùng hãng/dòng dùng chung mốc giá gốc, còn năm, kilomet, tình trạng và các thuộc tính khác chủ yếu tác động lên tỷ lệ còn lại.

## 3. Mô hình 1 — Extra Trees Regressor + TargetEncoder

### 3.1 Vai trò

Đây là mô hình định giá mặc định của dự án, được nạp từ `predictor/car_extra_trees.pkl`. Artifact là một `scikit-learn Pipeline` gồm:

```text
DataFrame 13 đặc trưng
    -> ColumnTransformer
       -> TargetEncoder cho 7 cột danh mục
       -> giữ nguyên 6 cột số
    -> ExtraTreesRegressor gồm 150 cây
    -> tỷ lệ giá còn lại
    -> nhân với giá gốc
    -> giá dự đoán (triệu VNĐ)
```

### 3.2 Đầu vào thực tế

Mô hình nhận đúng 13 đặc trưng:

```text
7 danh mục:
hang_xe, ten_xe, nhien_lieu, hop_so, tinh_trang, xuat_xu, mau_xe

6 số:
nam_san_xuat, km_da_di, so_chu_so_huu, gia_goc_trieu_vnd,
tuoi_xe, km_per_year
```

Các biến như tài khoản người dùng, giá rao trên marketplace, điểm đánh giá, cảm xúc đánh giá và chi phí sở hữu không phải đầu vào của mô hình.

### 3.3 TargetEncoder biến dữ liệu danh mục thành số như thế nào?

Cây quyết định chỉ xử lý số, trong khi các giá trị như `Toyota`, `Tự động` hay `Như mới` là chuỗi. `TargetEncoder` thay từng danh mục bằng một thống kê liên quan đến nhãn `target_ratio`.

Ví dụ trực giác: nếu các xe thuộc một hãng trong tập train thường giữ lại khoảng 70% giá gốc, mã số học được cho hãng đó sẽ gần xu hướng này. Giá trị thực tế còn được **smoothing** với trung bình toàn cục; nhóm ít mẫu bị kéo gần trung bình hơn để hạn chế học thuộc nhiễu.

Pipeline cấu hình:

- `smooth="auto"`: tự ước lượng mức làm trơn.
- cross-fitting 5 fold khi `fit_transform`: mỗi dòng train được mã hóa bằng thống kê học từ các fold khác, giảm rò rỉ trực tiếp nhãn của chính dòng đó.
- khi suy luận, encoder dùng mapping đã học trên toàn bộ tập train; danh mục chưa từng gặp được đưa về giá trị gần trung bình toàn cục thay vì tạo một cột mới.

Target encoding gọn hơn one-hot encoding khi số hãng/dòng xe lớn và đưa trực tiếp tín hiệu giữ giá vào đặc trưng. Tuy nhiên nó có thể che khuất quan hệ chi tiết nếu một danh mục có quá ít mẫu, và chất lượng mã hóa phụ thuộc mạnh vào chất lượng nhãn.

### 3.4 Extra Trees học quy luật ra sao?

`ExtraTreesRegressor` là tập hợp nhiều cây hồi quy cực kỳ ngẫu nhiên. Mỗi cây liên tục chia dữ liệu thành các vùng, chẳng hạn xe tuổi thấp/cao, kilomet ít/nhiều hoặc mã hãng có mức giữ giá khác nhau. Tại một nút:

1. mô hình xem các đặc trưng ứng viên;
2. tạo ngẫu nhiên ngưỡng chia cho từng đặc trưng;
3. chọn phép chia tốt nhất trong các ngưỡng ngẫu nhiên đó theo mức giảm sai số bình phương;
4. lặp lại cho đến khi đạt điều kiện dừng;
5. giá trị ở lá là trung bình target của các mẫu rơi vào lá.

Dự đoán cuối cùng là trung bình của 150 cây:

```text
ratio_hat = (tree_1(x) + tree_2(x) + ... + tree_150(x)) / 150
```

Tham số đang dùng trong source:

| Tham số | Giá trị | Tác dụng |
|---|---:|---|
| `n_estimators` | 150 | Tạo 150 góc nhìn ngẫu nhiên rồi lấy trung bình |
| `min_samples_leaf` | 3 | Mỗi lá có ít nhất 3 mẫu, giảm học thuộc từng bản ghi |
| `max_features` | 1.0 | Mỗi lần chia có thể xem toàn bộ đặc trưng |
| `random_state` | 42 | Tái lập kết quả huấn luyện |
| `n_jobs` | -1 | Dùng mọi CPU khả dụng |

Khác Random Forest, Extra Trees ngẫu nhiên hóa cả ngưỡng chia thay vì luôn tìm ngưỡng tối ưu trên từng đặc trưng. Độ ngẫu nhiên làm các cây bớt tương quan; lấy trung bình nhiều cây thường giảm phương sai và cho kết quả ổn định hơn một cây đơn.

### 3.5 Huấn luyện và kiểm tra

`predictor/train_extra_trees.py` thực hiện các bước:

1. đọc và kiểm tra schema;
2. ép kiểu số, xóa giá trị thiếu/không hợp lệ, năm tương lai và dòng trùng;
3. tạo `tuoi_xe`, `km_per_year`, nhóm `hang_xe|ten_xe` và `target_ratio`;
4. đánh giá độc lập theo ba chiến lược chia dữ liệu;
5. sau khi đánh giá, huấn luyện lại artifact triển khai trên **toàn bộ dữ liệu hợp lệ**.

Kết quả đang lưu trong `predictor/model_metrics.json`:

| Cách chia | Train | Validation | Test | MAE (triệu) | MAPE | RMSE (triệu) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 13.476 | 1.684 | 1.685 | 8,72 | 2,54% | 21,98 | 99,89% |
| Theo thời gian | 11.134 | 1.538 | 4.173 | 46,21 | 6,08% | 97,37 | 98,85% |
| Hãng–dòng chưa gặp | 13.626 | 0 | 3.219 | 26,33 | 5,92% | 45,33 | 99,60% |

Artifact chọn **temporal split** làm kết quả chính: train dùng các năm trước 2025, validation là 2025 và test là 2026 trong snapshot hiện tại. Cách này khó hơn random split và gần tình huống dùng dữ liệu cũ để dự đoán xe ở năm mới hơn.

Cách đọc chỉ số:

- **MAE 46,21 triệu**: trung bình độ lệch tuyệt đối trên test temporal là 46,21 triệu VNĐ.
- **MAPE 6,08%**: trung bình sai số tuyệt đối tương đối là 6,08%.
- **RMSE 97,37 triệu**: phạt mạnh các lỗi lớn, cao hơn MAE cho thấy có một số dự đoán sai đáng kể.
- **R² 98,85%**: mô hình giải thích phần lớn biến thiên giá trong tập test này; R² cao không xóa được thiên lệch do nhãn ước lượng.

Không nên chỉ nhìn R² tổng. Báo cáo còn chia theo phân khúc giá, hãng, nguồn nhãn và hãng–dòng đã gặp/chưa gặp. Một số nhóm ít mẫu có R² âm hoặc không xác định; đây là dấu hiệu hiệu năng không đồng đều giữa các phân khúc dù chỉ số tổng cao.

### 3.6 Cách tạo “độ tin cậy” trên website

Độ tin cậy không phải xác suất thống kê rằng giá là đúng. Với một xe, hệ thống lấy dự đoán riêng của 150 cây, quy đổi từng tỷ lệ thành giá và tính độ lệch chuẩn:

```text
model_std  = std(gia_cay_1, ..., gia_cay_150)
test_mae   = MAE chính trong model_metrics.json
uncertainty = sqrt(model_std² + test_mae²)
relative_uncertainty = uncertainty / gia_du_doan
confidence = clip((1 - relative_uncertainty) × 100, 0, 99)
```

Khi các cây bất đồng nhiều hoặc MAE test lớn so với giá xe, điểm giảm. Điểm bị chặn tối đa ở 99 và là heuristic để giao diện biểu diễn mức bất định tương đối, không phải khoảng tin cậy đã hiệu chỉnh theo thống kê.

### 3.7 Mô hình làm tốt việc gì và không biết điều gì?

Extra Trees phù hợp với dữ liệu bảng, học được quan hệ phi tuyến và tương tác như “tuổi cao + kilomet cao + tình trạng kém” mà không cần viết công thức tay. Nó suy luận nhanh, cho phép đo mức bất đồng giữa các cây và ít yêu cầu chuẩn hóa thang số.

Mô hình không tự biết giá thị trường thời gian thực, lịch sử tai nạn, bảo dưỡng, phiên bản option, khu vực, cung cầu, lạm phát hay biến động chính sách nếu các yếu tố đó không có trong dataset. Cây cũng chủ yếu nội suy từ vùng dữ liệu đã thấy; dự đoán cho hãng/dòng hoặc cấu hình quá khác tập train cần được xem là tham khảo.

## 4. Mô hình 2 — CNN 1D + LSTM

### 4.1 Vai trò thật trong hệ thống

Mô hình được lưu tại `predictor/car_cnn_lstm.keras`. Nó có hai vai trò:

- làm mô hình định giá **fallback** khi `car_extra_trees.pkl` không nạp được;
- cung cấp activation CNN/LSTM cho trang “Phòng mô hình AI” dành cho tài khoản staff.

Khi Extra Trees đang hoạt động, API định giá vẫn trả giá của Extra Trees. Trang trực quan hóa sau đó lấy cùng thông tin xe để chạy neural model và hiển thị activation. Vì vậy heatmap CNN/LSTM giải thích phản ứng nội bộ của mạng neural, nhưng **không phải lời giải thích trực tiếp cho giá Extra Trees đang hiển thị**.

### 4.2 Mã hóa 13 đặc trưng nền

Bảy biến danh mục được đổi thành số bằng `LabelEncoder`; sáu biến số giữ giá trị số. Thứ tự vector nền là:

```text
0  hang_xe_ma              7  so_chu_so_huu
1  ten_xe_ma               8  xuat_xu_ma
2  nam_san_xuat            9  mau_xe_ma
3  km_da_di               10  gia_goc_trieu_vnd
4  nhien_lieu_ma          11  tuoi_xe
5  hop_so_ma              12  km_per_year
6  tinh_trang_ma
```

`LabelEncoder` gán mỗi chuỗi một số nguyên. Số này chỉ là mã định danh, không có nghĩa hãng mã 4 “lớn hơn” hãng mã 2. Dùng mã nguyên trong neural network có thể vô tình tạo cảm giác thứ tự; embedding hoặc one-hot là hướng cải tiến phù hợp khi mở rộng mô hình.

Ở runtime, nếu giá trị danh mục chưa có trong encoder, hàm `encode()` trả về `0`. Đây là fallback kỹ thuật, không bảo đảm mã 0 có ý nghĩa “không biết”, nên dự đoán cho danh mục lạ có thể bị kéo về nhóm đầu tiên của encoder.

### 4.3 Từ một ảnh chụp xe thành chuỗi vòng đời 6 bước

Dataset chỉ chứa một ảnh chụp trạng thái hiện tại của mỗi xe, không có lịch sử thật theo thời gian. `build_lifecycle_sequences()` tạo chuỗi giả lập 6 bước với tiến độ:

```text
progress = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
```

Ở mỗi bước:

```text
km(step)       = km_hien_tai × progress
tuoi(step)     = tuoi_hien_tai × progress
so_chu(step)   = 1 + max(so_chu_hien_tai - 1, 0) × progress
km_nam(step)   = km(step) / (tuoi(step) + 1)
```

Các đặc trưng khác được lặp lại ở cả 6 bước. Một cột `progress` được nối thêm, nên tensor cuối có kích thước:

```text
(số mẫu, 6 bước, 14 đặc trưng)
```

Bước đầu biểu diễn trạng thái giả lập lúc xe gần như mới: tuổi 0, km 0, một chủ. Bước cuối đúng với tuổi, km và số chủ hiện tại. Đây là **quỹ đạo nội suy nhân tạo**, không phải sáu lần quan sát lịch sử thực của xe. CNN và LSTM vì vậy đang học trên quy luật tạo chuỗi do lập trình viên thiết kế.

Sau khi tạo chuỗi, `StandardScaler` đã fit trên các bước thuộc tập train chuẩn hóa từng đặc trưng. Tỷ lệ `gia_ban/gia_goc` cũng được một `StandardScaler` riêng chuẩn hóa trước khi làm nhãn cho mạng.

### 4.4 Kiến trúc mạng

```text
Input (6, 14)
    |
    v
GaussianNoise(0.02) — chỉ hoạt động khi training
    |
    +---------------- CNN branch ----------------+
    | Conv1D(64, kernel=2, same, ReLU)            |
    | BatchNormalization                          |
    | Conv1D(32, kernel=2, same, ReLU)            |
    | GlobalAveragePooling1D -> vector 32         |
    |                                             |
    +---------------- LSTM branch ----------------+
    | LSTM(48, dropout=0.1) -> vector 48          |
    |                                             |
Input đã scale -> lấy bước cuối -> vector 14 -----+
                                                  |
                                                  v
                                      Concatenate: 32 + 48 + 14 = 94
                                                  |
                                      Dense(64, ReLU, L2=1e-5)
                                                  |
                                      Dropout(0.15)
                                                  |
                                      Dense(32, ReLU)
                                                  |
                                      Dense(1) -> ratio đã scale
```

Ý nghĩa từng nhánh:

- **CNN 1D** dùng cửa sổ hai bước liền nhau để phát hiện mẫu biến đổi cục bộ dọc vòng đời giả lập, chẳng hạn tốc độ tăng kilomet đi cùng tăng tuổi. Hai lớp convolution tạo đặc trưng bậc cao hơn; global average pooling gom sáu bước thành 32 giá trị.
- **LSTM** đọc sáu bước theo thứ tự và cập nhật trạng thái nhớ qua các cổng input, forget và output. Vector 48 chiều cuối tóm tắt toàn bộ quỹ đạo từ bước đầu đến hiện tại.
- **Latest-state branch** chuyển thẳng 14 giá trị ở bước cuối vào phần quyết định. Nhánh này giúp mạng không phải nén mất các thông tin hiện tại quan trọng chỉ qua CNN/LSTM.
- **Dense head** hợp nhất ba góc nhìn để hồi quy một tỷ lệ giá còn lại.

### 4.5 Cách huấn luyện

`predictor/train_model.py` dùng random split 80% train, 10% validation, 10% test với `random_state=42`. Scaler chỉ fit trên train để tránh dùng thống kê test.

Các thiết lập chính:

| Thành phần | Cấu hình |
|---|---|
| Optimizer | Adam, learning rate ban đầu `1e-3` |
| Loss | Huber loss |
| Metric lúc fit | MAE trên target đã scale |
| Epoch tối đa | 80 |
| Batch size | 128 |
| Early stopping | dừng sau 8 epoch `val_loss` không cải thiện, khôi phục trọng số tốt nhất |
| Giảm learning rate | sau 4 epoch không cải thiện, nhân 0,5; tối thiểu `1e-5` |

Huber loss xử lý lỗi nhỏ gần giống squared error nhưng tăng gần tuyến tính với lỗi lớn, nhờ đó ít bị outlier chi phối hơn MSE thuần. Gaussian noise, dropout và L2 regularization cùng hạn chế việc học thuộc tập train.

Khi test, output được inverse-transform về tỷ lệ, chặn trong `[0,05; 1,20]`, rồi nhân giá gốc.

### 4.6 Kết quả artifact neural

`predictor/neural_model_metrics.json` đang ghi:

| Thuộc tính | Giá trị |
|---|---:|
| Số mẫu | 17.096 |
| Train / validation / test | 13.676 / 1.710 / 1.710 |
| Epoch đã chạy | 74 |
| MAE | 24,85 triệu VNĐ |
| MAPE | 7,81% |
| R² | 99,65% |
| Thời điểm train | 2026-07-31 09:40:19 |

Metadata neural có 17.096 mẫu trong khi dataset hiện tại có 16.845 mẫu; artifact này được huấn luyện trên snapshot cũ hơn. Ngoài ra neural dùng random split, còn chỉ số chính của Extra Trees dùng temporal split. Vì khác dữ liệu và cách chia, không thể dựa vào bảng này để tuyên bố CNN–LSTM tốt hơn hay kém hơn Extra Trees. Muốn so sánh công bằng phải cố định cùng snapshot, cùng train/validation/test và cùng báo cáo theo phân khúc.

### 4.7 Độ tin cậy khi neural làm fallback

Code lặp cùng input 20 lần và gọi mạng với `training=True`. Khi đó Dropout và GaussianNoise tạo các forward pass ngẫu nhiên; BatchNormalization cũng chạy ở chế độ training. Sau khi đổi 20 output thành giá, hệ thống tính độ lệch chuẩn và kết hợp với MAE test bằng cùng công thức của Extra Trees.

Cách này gần với Monte Carlo Dropout và cho một chỉ báo về độ nhạy của mạng trước nhiễu/ngẫu nhiên. Nó vẫn chỉ là heuristic, chưa phải khoảng dự đoán được calibration. Việc bật đồng thời GaussianNoise và BatchNormalization cũng có nghĩa độ phân tán không chỉ đến từ dropout.

### 4.8 Cách hiểu heatmap CNN và LSTM

API trực quan hóa lấy output lớp `cnn_conv_2` và dựng một LSTM probe có cùng trọng số nhưng `return_sequences=True`. Với mỗi nhánh, code chọn 16 filter/unit có trung bình trị tuyệt đối activation lớn nhất rồi trả ma trận `6 × 16`.

- Mỗi **hàng** là một bước của chuỗi vòng đời giả lập.
- Mỗi **cột CNN** là activation của một filter convolution được chọn.
- Mỗi **cột LSTM** là trạng thái của một unit LSTM được chọn.
- Màu đậm/nhạt biểu diễn cường độ activation sau chuẩn hóa giao diện, không phải số tiền và không phải phần trăm đóng góp vào giá.

Heatmap cho biết mạng phản ứng khác nhau như thế nào qua sáu bước. Nó không chứng minh quan hệ nhân quả, không phải feature importance và không thể cho kết luận “ô này làm giá tăng X triệu”. Muốn giải thích đóng góp đầu vào cần thêm phương pháp như permutation importance, SHAP hoặc Integrated Gradients và phải kiểm chứng riêng.

### 4.9 Điểm mạnh và giới hạn

Mạng có thể học đồng thời mẫu cục bộ và quan hệ có thứ tự, đồng thời latest-state branch giữ thông tin hiện tại. Tuy nhiên chỉ có 6 bước giả lập từ một snapshot nên lợi thế “học chuỗi thời gian” còn hạn chế. Mã danh mục dạng số nguyên, fallback danh mục lạ về 0 và dataset nhãn ước lượng là ba nguồn rủi ro chính. Một mô hình neural phức tạp cũng khó giải thích, tốn tài nguyên và phụ thuộc TensorFlow hơn mô hình cây.

## 5. Mô hình 3 — TF-IDF ký tự + Logistic Regression

### 5.1 Bài toán và dữ liệu

Pipeline NLP đọc `predictor/sentiment_dataset.csv`, gồm 80 câu tiếng Việt được gán nhãn cân bằng:

```text
40 tich_cuc
40 tieu_cuc
```

Đầu vào là `noi_dung`; đầu ra gồm:

- `cam_xuc`: `tich_cuc` nếu xác suất tích cực từ 0,5 trở lên, ngược lại là `tieu_cuc`;
- `diem_cam_xuc`: xác suất của lớp `tich_cuc`, làm tròn 4 chữ số.

Điểm này không phải điểm sao và không đi vào hai mô hình giá. Khi một đánh giá được tạo/cập nhật, `review_create_view()` gọi `analyze_sentiment()` rồi lưu nhãn và điểm vào cơ sở dữ liệu.

### 5.2 TF-IDF character n-gram tạo đặc trưng như thế nào?

`TfidfVectorizer` dùng:

```python
analyzer="char_wb"
ngram_range=(2, 5)
min_df=1
sublinear_tf=True
```

Pipeline tách từng từ theo ranh giới khoảng trắng rồi tạo các chuỗi ký tự dài 2 đến 5 bên trong ranh giới từ. Ví dụ, từ “tốt” có thể đóng góp các mảnh như `tố`, `ốt`, `tốt` cùng các biến thể có đệm biên.

Với mỗi n-gram, TF-IDF tăng trọng số khi mảnh xuất hiện trong câu nhưng hiếm trên toàn bộ tập dữ liệu. `sublinear_tf=True` thay tần suất thô bằng dạng gần `1 + log(tf)`, nên lặp lại một cụm quá nhiều lần không làm trọng số tăng tuyến tính. Vector cuối mặc định được chuẩn hóa L2.

Đặc trưng ký tự phù hợp với tập tiếng Việt nhỏ vì:

- không cần tokenizer tách từ chuyên dụng;
- nhận ra hậu tố, biến thể gõ và một phần lỗi chính tả;
- các cụm như “rất tốt”, “tệ”, “êm”, “lỗi” tạo ra mẫu ký tự khác nhau.

Đổi lại, mô hình khó hiểu ngữ cảnh dài, phủ định phức tạp, châm biếm hoặc câu vừa khen vừa chê.

### 5.3 Logistic Regression tạo xác suất ra sao?

Sau TF-IDF, mỗi câu là vector thưa `x`. Bộ phân loại học trọng số `w` và bias `b`; trực giác cho lớp tích cực là:

```text
z = w·x + b
p(tich_cuc | x) = 1 / (1 + exp(-z))
```

N-gram có trọng số dương đẩy xác suất về tích cực; trọng số âm đẩy về tiêu cực. Pipeline dùng `LogisticRegression(C=4, max_iter=1000, random_state=42)`. `C=4` tương ứng regularization L2 nhẹ hơn mức mặc định `C=1`, cho phép mô hình bám dữ liệu hơn nhưng vẫn phạt trọng số quá lớn.

So với luật dò từ khóa, Logistic Regression kết hợp bằng chứng của nhiều n-gram và cho xác suất. Tuy nhiên xác suất trên tập dữ liệu 80 câu chưa được calibration, nên `0,90` không nên được hiểu là bảo đảm 90% đúng ngoài thực tế.

### 5.4 Huấn luyện, đánh giá và refit

`predictor/train_sentiment.py` chia dữ liệu có stratify thành 75% train và 25% holdout với seed 42. Pipeline đầu tiên được fit trên train và đạt:

| Thuộc tính | Giá trị |
|---|---:|
| Tổng mẫu | 80 |
| Holdout | 20 |
| Accuracy holdout | 75% |

Sau khi đo accuracy, code **fit lại trên toàn bộ 80 câu** rồi mới lưu `sentiment_model.pkl`. Nhờ vậy artifact triển khai tận dụng toàn bộ dữ liệu, nhưng không còn một tập test độc lập mới để đánh giá artifact cuối. Với chỉ 20 câu holdout, một câu đúng/sai làm accuracy thay đổi 5 điểm phần trăm; con số 75% chỉ mô tả bản demo nhỏ.

Nếu artifact không nạp được, `analyze_sentiment()` trả fallback `('tich_cuc', 0.5)`. Đây là giá trị mặc định để ứng dụng tiếp tục chạy, không phải kết quả do AI suy luận; khi vận hành cần theo dõi trạng thái nạp model để tránh lưu nhãn mặc định như dự đoán thật.

### 5.5 Mô hình làm được gì và chưa làm được gì?

Pipeline phù hợp cho demo phân loại nhanh các câu khen/chê tương đối rõ. Nó nhẹ, suy luận nhanh và có thể xem trực tiếp trọng số n-gram. Nó chưa đủ dữ liệu để bao phủ tiếng lóng, sai chính tả đa dạng, phủ định, châm biếm, nhiều chủ đề hoặc thay đổi miền dữ liệu. Mô hình cũng không dùng số sao để phân loại và hoàn toàn không điều chỉnh giá dự đoán.

## 6. Artifact và source code liên quan trực tiếp

| Tệp | Chức năng |
|---|---|
| `predictor/cars_dataset.csv` | Dữ liệu của hai mô hình định giá |
| `predictor/prepare_cars_dataset.py` | Chuẩn hóa dữ liệu và giữ nguồn nhãn giá |
| `predictor/train_extra_trees.py` | Huấn luyện, đánh giá và lưu Extra Trees |
| `predictor/car_extra_trees.pkl` | Pipeline Extra Trees đang triển khai |
| `predictor/model_metrics.json` | Audit và chỉ số theo nhiều cách chia của Extra Trees |
| `predictor/neural_features.py` | Tạo và scale chuỗi vòng đời 6 bước |
| `predictor/train_model.py` | Huấn luyện CNN 1D + LSTM |
| `predictor/car_cnn_lstm.keras` | Trọng số và kiến trúc neural model |
| `predictor/neural_preprocessor.pkl` | Feature scaler, target scaler và kích thước tensor |
| `predictor/encoders.pkl` | LabelEncoder cho bảy cột danh mục của neural model |
| `predictor/neural_model_metrics.json` | Chỉ số của artifact neural |
| `predictor/sentiment_dataset.csv` | 80 câu gán nhãn cảm xúc |
| `predictor/train_sentiment.py` | Huấn luyện pipeline NLP |
| `predictor/sentiment_model.pkl` | TF-IDF và Logistic Regression đã fit |
| `predictor/sentiment_metrics.json` | Chỉ số holdout NLP |
| `predictor/sentiment.py` | Nạp artifact và suy luận cảm xúc |
| `predictor/views.py` | Chọn mô hình định giá, tính confidence và gọi mô hình cảm xúc |

Artifact được nạp khi tiến trình Django import `predictor/views.py` và `predictor/sentiment.py`. Sau khi huấn luyện/thay artifact, cần khởi động lại server để nạp phiên bản mới.

## 7. Huấn luyện lại ba mô hình

Kích hoạt môi trường ảo trước khi chạy các lệnh dưới đây.

Chuẩn hóa dataset giá:

```powershell
python predictor/prepare_cars_dataset.py
```

Huấn luyện Extra Trees:

```powershell
python predictor/train_extra_trees.py
```

Kết quả chính: `car_extra_trees.pkl` và `model_metrics.json`.

Huấn luyện CNN 1D + LSTM:

```powershell
python predictor/train_model.py
```

Kết quả chính: `car_cnn_lstm.keras`, `neural_preprocessor.pkl`, `encoders.pkl` và `neural_model_metrics.json`.

Huấn luyện mô hình cảm xúc:

```powershell
python predictor/train_sentiment.py
```

Kết quả chính: `sentiment_model.pkl` và `sentiment_metrics.json`.

Để so sánh hai mô hình giá đúng cách, cần huấn luyện cả hai trên cùng phiên bản CSV, lưu cùng indices train/validation/test và đánh giá cùng các nhóm thời gian, phân khúc giá, hãng và hãng–dòng chưa gặp. Không nên so trực tiếp hai file metrics hiện tại vì chúng đến từ snapshot và chiến lược split khác nhau.

## 8. Cài đặt trên Windows PowerShell

### Yêu cầu

- Python tương thích với TensorFlow 2.20 và các package trong `requirements.txt`.
- Các thư viện chính: Django 4.2+, scikit-learn 1.9.0, pandas, NumPy, joblib, TensorFlow 2.20.x và Pillow.

Chạy tại thư mục chứa `manage.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Lệnh `python manage.py migrate` tự tạo tài khoản quản trị dùng cho thuyết trình:

```text
Tên đăng nhập: admin
Mật khẩu: admin
```

Mở `http://127.0.0.1:8000/`. Tài khoản trên có thể truy cập Django admin và trang
“Phòng mô hình AI”. Đây là mật khẩu demo, không sử dụng khi triển khai công khai.
Các artifact đã có sẵn trong `predictor/`; nếu huấn luyện lại một mô hình, hãy dừng
và chạy lại `python manage.py runserver` sau khi artifact mới được ghi xong.

Migration cũng tạo một tin marketplace mẫu **VinFast VF5 2024** và sử dụng ảnh tại
`media/demo/vf5-marketplace.jpg`. Nhờ đó tài khoản admin và tin mẫu đều xuất hiện
trên máy mới sau `python manage.py migrate`; các tin do người dùng đăng thêm vẫn chỉ
nằm trong database của môi trường đó.
