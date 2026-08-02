# ValuDrive AI — Hệ thống định giá xe ô tô cũ

ValuDrive AI là ứng dụng web Django hỗ trợ **ước tính giá xe đã qua sử dụng**, so sánh xe, theo dõi lịch sử dự đoán và đăng tin mua bán. Hệ thống hiện dùng **Extra Trees Regressor** làm mô hình định giá chính. Mô hình **CNN 1D + LSTM** được giữ riêng để dự phòng khi Extra Trees không tải được và để trực quan hóa activation cho tài khoản quản trị.

> Kết quả của hệ thống là giá tham khảo phục vụ học tập và hỗ trợ ra quyết định, không phải chứng thư thẩm định giá. Toàn bộ nhãn giá trong tập dữ liệu hiện tại là giá ước lượng, chưa phải giá giao dịch thực tế đã được kiểm chứng độc lập.

## Mục lục

- [1. Tổng quan chức năng](#1-tổng-quan-chức-năng)
- [2. Kiến trúc và luồng chạy hiện tại](#2-kiến-trúc-và-luồng-chạy-hiện-tại)
- [3. Dữ liệu](#3-dữ-liệu)
- [4. Mô hình định giá chính: Extra Trees](#4-mô-hình-định-giá-chính-extra-trees)
- [5. Kết quả đánh giá](#5-kết-quả-đánh-giá)
- [6. Mô hình CNN 1D + LSTM](#6-mô-hình-cnn-1d--lstm)
- [7. Mô hình phân tích cảm xúc](#7-mô-hình-phân-tích-cảm-xúc)
- [8. Chức năng web và phân quyền](#8-chức-năng-web-và-phân-quyền)
- [9. Giá thị trường, crawler và TCO](#9-giá-thị-trường-crawler-và-tco)
- [10. Cơ sở dữ liệu](#10-cơ-sở-dữ-liệu)
- [11. Cấu trúc source code và artifact](#11-cấu-trúc-source-code-và-artifact)
- [12. Cài đặt và chạy dự án](#12-cài-đặt-và-chạy-dự-án)
- [13. Huấn luyện lại mô hình](#13-huấn-luyện-lại-mô-hình)
- [14. Kiểm thử](#14-kiểm-thử)
- [15. Giới hạn và hướng phát triển](#15-giới-hạn-và-hướng-phát-triển)

## 1. Tổng quan chức năng

Hệ thống cung cấp các nhóm chức năng chính sau:

- Dự đoán giá xe từ hãng, dòng xe, năm sản xuất, số km đã đi, nhiên liệu, hộp số, tình trạng, số chủ sở hữu, xuất xứ và màu xe.
- Trả về giá dự đoán, khoảng giá ±5%, tỷ lệ khấu hao và độ tin cậy ước tính.
- Ước tính tổng chi phí sở hữu (TCO) trong 3 hoặc 5 năm.
- So sánh hai xe trên cùng một màn hình và đối chiếu với mặt bằng giá thị trường nội bộ.
- Đăng ký, đăng nhập, quản lý tài khoản và lưu lịch sử dự đoán theo người dùng.
- Thống kê lượt dự đoán, hãng/dòng xe, tình trạng xe, nhiên liệu và chỉ số mô hình.
- Sàn xe: tìm kiếm tin, đăng bán, sửa/xóa tin của chính mình và nhận mức giá AI gợi ý.
- Đánh giá xe theo thang 1–5 sao, mỗi người dùng một đánh giá cho mỗi tin, kèm phân tích cảm xúc từ nội dung nhận xét.
- Phòng mô hình AI dành cho nhân viên quản trị để quan sát activation CNN và trạng thái ẩn LSTM.
- Trang quản trị Django để quản lý dữ liệu nghiệp vụ.

## 2. Kiến trúc và luồng chạy hiện tại

### 2.1 Thành phần chính

```text
Trình duyệt
    |
    v
Django views + templates
    |
    +-- Dự đoán giá --------> Extra Trees + TargetEncoder (mô hình chính)
    |                              |
    |                              +--> Giá, khoảng giá, khấu hao, độ tin cậy
    |
    +-- Dự phòng -----------> CNN 1D + LSTM (khi Extra Trees không tải được)
    |
    +-- Phòng mô hình AI ---> Activation CNN/LSTM (chỉ staff)
    |
    +-- Đánh giá xe --------> TF-IDF ký tự + Logistic Regression
    |
    +-- Tài khoản, lịch sử,
        sàn xe, giá thị trường ---> SQLite qua Django ORM
```

### 2.2 Quy tắc chọn mô hình khi dự đoán

Khi Django khởi động, các artifact được nạp một lần vào bộ nhớ. Với mỗi yêu cầu định giá:

1. Hệ thống chuẩn hóa dữ liệu đầu vào và bổ sung `tuoi_xe`, `km_per_year`.
2. Nếu `car_extra_trees.pkl` được nạp thành công, hệ thống luôn dùng Extra Trees.
3. Chỉ khi Extra Trees không khả dụng, hệ thống mới dùng CNN 1D + LSTM làm phương án dự phòng.
4. Kết quả dự đoán được quy đổi từ tỷ lệ giá trị còn lại sang triệu VND bằng giá gốc tham chiếu của xe.
5. Nếu người dùng đã đăng nhập, kết quả được lưu vào lịch sử.

Không có bước huấn luyện nào diễn ra trong lúc người dùng gửi yêu cầu. Server chỉ suy luận từ các artifact đã được tạo trước đó.

## 3. Dữ liệu

### 3.1 Tập dữ liệu hiện tại

File đang dùng để huấn luyện là `predictor/cars_dataset.csv`.

| Thuộc tính | Giá trị hiện tại |
|---|---:|
| Số bản ghi hợp lệ | 16.845 |
| Số hãng | 52 |
| Số cặp hãng–dòng xe | 790 |
| Khoảng năm sản xuất | 1985–2026 |
| Số cột dữ liệu nguồn | 13 |
| Nhãn `gia_uoc_luong` | 16.845 |
| Nhãn `gia_giao_dich_thuc` | 0 |

Lần audit được lưu trong `model_metrics.json` hiện không loại thêm dòng nào: 0 dòng sai dữ liệu bắt buộc, 0 năm tương lai và 0 dòng trùng. Con số này mô tả **tập dữ liệu đang lưu hiện tại**, không phải mọi phiên bản dữ liệu trong quá khứ.

### 3.2 Các cột nguồn

| Cột | Ý nghĩa | Đơn vị/kiểu |
|---|---|---|
| `hang_xe` | Hãng sản xuất | Chuỗi |
| `ten_xe` | Dòng xe | Chuỗi |
| `nam_san_xuat` | Năm sản xuất | Năm |
| `km_da_di` | Quãng đường đã đi | km |
| `nhien_lieu` | Xăng, dầu, điện hoặc hybrid | Chuỗi |
| `hop_so` | Loại hộp số | Chuỗi |
| `tinh_trang` | Tình trạng hiện tại của xe | Chuỗi |
| `so_chu_so_huu` | Số chủ đã sở hữu | Số nguyên |
| `xuat_xu` | Nguồn gốc xe | Chuỗi |
| `mau_xe` | Màu xe | Chuỗi |
| `gia_goc_trieu_vnd` | Giá xe mới tham chiếu | Triệu VND |
| `gia_ban_trieu_vnd` | Nhãn giá bán dùng để học | Triệu VND |
| `nguon_gia` | Nguồn gốc của nhãn giá | `gia_uoc_luong` hoặc `gia_giao_dich_thuc` |

`nguon_gia` dùng để bảo toàn nguồn gốc của nhãn. Dữ liệu ước lượng không được mô tả thành giao dịch thật nếu chưa có nguồn và bằng chứng phù hợp.

### 3.3 Kiểm tra và đặc trưng dẫn xuất

Pipeline huấn luyện loại bản ghi thiếu hoặc không hợp lệ, giá không dương, năm sản xuất lớn hơn năm huấn luyện và bản ghi trùng. Sau đó hệ thống tạo thêm:

- `tuoi_xe = nam_hien_tai - nam_san_xuat`.
- `km_per_year = km_da_di / max(tuoi_xe, 1)`.
- `target_ratio = gia_ban_trieu_vnd / gia_goc_trieu_vnd`.

Mô hình Extra Trees nhận **13 đặc trưng huấn luyện**: 7 biến phân loại và 6 biến số. Con số 13 này khác với 13 cột nguồn: cột đích và nguồn nhãn không đi vào mô hình, trong khi tuổi xe và km/năm được bổ sung.

## 4. Mô hình định giá chính: Extra Trees

### 4.1 Đầu vào

Bảy biến phân loại:

```text
hang_xe, ten_xe, nhien_lieu, hop_so,
tinh_trang, xuat_xu, mau_xe
```

Sáu biến số:

```text
nam_san_xuat, km_da_di, so_chu_so_huu,
gia_goc_trieu_vnd, tuoi_xe, km_per_year
```

Các biến phân loại được xử lý bằng `TargetEncoder` với 5 fold trong pipeline; các biến số được truyền trực tiếp. Việc đóng gói encoder và mô hình trong cùng `Pipeline` giúp bước suy luận dùng đúng phép biến đổi đã học khi huấn luyện.

### 4.2 TargetEncoder thực hiện công việc gì?

Các thuật toán cây cần đầu vào số, trong khi bảy thuộc tính như hãng xe hoặc dòng xe là chuỗi. Một cách đơn giản là gán Toyota=0, VinFast=1, BMW=2, nhưng các con số này chỉ là mã định danh và vô tình tạo cảm giác có thứ tự. TargetEncoder dùng một cách khác: nó thay mỗi nhóm bằng thống kê của biến mục tiêu trong nhóm đó.

Với một giá trị phân loại `c`, ý tưởng cơ bản là:

```text
encoding(c) ≈ trung bình target_ratio của các mẫu có giá trị c
```

Giá trị thực tế còn được **làm trơn** về trung bình toàn cục. Nhóm ít mẫu sẽ bị kéo gần mức chung hơn, còn nhóm có nhiều quan sát được phép giữ thống kê riêng mạnh hơn. Project dùng:

- `smooth="auto"` để scikit-learn tự xác định mức làm trơn.
- 5 fold và `shuffle=True`, `random_state=42` khi phiên bản scikit-learn hỗ trợ API này.
- `ColumnTransformer` để TargetEncoder chỉ nhận 7 cột phân loại; 6 cột số dùng `passthrough`.

Target encoding có nguy cơ rò rỉ nhãn nếu mã của một hàng được tính từ chính target của hàng đó. `TargetEncoder.fit_transform()` trong pipeline thực hiện cross-fitting: chia dữ liệu train thành các fold, mã hóa mỗi fold bằng thống kê học từ các fold còn lại. Khi validation/test hoặc website suy luận, encoder chỉ dùng mapping đã học từ train.

#### TargetEncoder khác LabelEncoder và One-Hot Encoding

| Phương pháp | Ý nghĩa mã hóa | Ưu điểm | Điểm cần lưu ý trong project |
|---|---|---|---|
| LabelEncoder | Gán một số ID cho từng nhóm | Gọn | Tạo thứ tự giả; neural artifact cũ dùng encoder kiểu này nhưng Extra Trees chính không dùng nó |
| One-Hot | Một cột 0/1 cho mỗi nhóm | Không tạo thứ tự | Có thể tăng mạnh số chiều vì dataset có 790 cặp hãng–dòng |
| TargetEncoder | Thống kê target của nhóm | Số chiều nhỏ, mang tín hiệu giá | Phải cross-fit và tách train đúng cách để tránh leakage |

TargetEncoder không tự dự đoán giá. Nó chỉ chuyển dữ liệu phân loại thành biểu diễn số giàu tín hiệu để Extra Trees tiếp tục học các phép chia và tương tác.

### 4.3 Extra Trees Regressor hoạt động ra sao?

Một cây hồi quy chia dữ liệu liên tiếp bằng các điều kiện như “năm sản xuất lớn hơn ngưỡng nào”, “tình trạng đã mã hóa nằm bên nào” hoặc “số km vượt mức nào”. Mỗi lá chứa dự đoán trung bình cho các mẫu rơi vào lá đó. Một cây đơn dễ nhạy với dữ liệu train, vì vậy Extra Trees dùng nhiều cây và trung bình hóa.

Với mỗi node, Extra Trees chọn ngẫu nhiên một số ngưỡng ứng viên cho các đặc trưng rồi giữ phép chia tốt nhất trong số ngưỡng ngẫu nhiên đó. Mức ngẫu nhiên cao khiến các cây khác nhau; khi lấy trung bình, sai lệch riêng của từng cây có xu hướng triệt tiêu.

Artifact hiện tại có:

- `n_estimators=150`: 150 cây hồi quy.
- `min_samples_leaf=3`: mỗi lá cần ít nhất 3 mẫu, giúp hạn chế ghi nhớ một mẫu đơn lẻ.
- `random_state=42`: cố định chuỗi ngẫu nhiên để có thể tái lập.
- `n_jobs=-1`: tận dụng các CPU core khi fit/predict ở mức ensemble.
- `max_features=1.0`: mỗi node có thể xét toàn bộ số đặc trưng trước khi chọn các ngưỡng ngẫu nhiên.

Giả sử mỗi cây trả một tỷ lệ `r_i`, dự đoán ensemble là:

```text
r_hat = (r_1 + r_2 + ... + r_150) / 150
gia_du_doan = clip(r_hat, 0.05, 1.20) × gia_goc
```

Extra Trees phù hợp vì dữ liệu xe là dữ liệu bảng, có tương tác phi tuyến: cùng 50.000 km nhưng tác động đến xe hai năm tuổi có thể khác xe mười năm tuổi; cùng một năm sản xuất nhưng mỗi dòng xe và tình trạng có quy luật khấu hao khác nhau. Mô hình cây học được các tương tác này mà không cần người phát triển viết công thức thủ công cho từng trường hợp.

### 4.4 Cách mô hình tạo giá

Mô hình học `target_ratio`, tức tỷ lệ giá trị còn lại của xe:

```text
target_ratio = giá bán / giá gốc
giá dự đoán = target_ratio dự đoán × giá gốc tham chiếu
```

Extra Trees hiện gồm:

- 150 cây hồi quy.
- `min_samples_leaf = 3`.
- `random_state = 42` để kết quả có thể tái lập.
- Dự đoán cuối là trung bình đầu ra của các cây.

Cách tiếp cận theo tỷ lệ giúp mô hình học quy luật khấu hao giữa các phân khúc giá thay vì chỉ học trực tiếp một mức tiền tuyệt đối.

### 4.5 Độ tin cậy hiển thị

Hệ thống lấy dự đoán riêng của 150 cây để đo độ phân tán, rồi kết hợp với MAE của bộ temporal test:

```text
uncertainty = sqrt(tree_std² + temporal_MAE²)
confidence  = (1 - uncertainty / predicted_price) × 100
```

Giá trị được giới hạn trong khoảng 0–99%. Đây là **chỉ báo kỹ thuật nội bộ**, không phải xác suất thống kê rằng giá thị trường chắc chắn nằm trong khoảng dự đoán. Xe có giá thấp hoặc nằm ngoài vùng dữ liệu quen thuộc có thể nhận độ tin cậy thấp hơn.

### 4.6 Mức đóng góp của đặc trưng

Feature importance của artifact hiện tại:

| Đặc trưng | Tỷ trọng |
|---|---:|
| Năm sản xuất | 25,03% |
| Tuổi xe | 22,00% |
| Tình trạng | 21,54% |
| Dòng xe | 14,51% |
| Hãng xe | 6,83% |
| Số km đã đi | 6,61% |
| Giá gốc tham chiếu | 1,79% |
| Xuất xứ | 0,58% |
| Số chủ sở hữu | 0,47% |
| Km trung bình/năm | 0,42% |
| Hộp số | 0,14% |
| Nhiên liệu | 0,05% |
| Màu xe | 0,04% |

Các tỷ trọng phản ánh cách artifact hiện tại phân chia dữ liệu; chúng không chứng minh quan hệ nhân quả giữa thuộc tính và giá xe.

### 4.7 Extra Trees đóng góp vào các chức năng nào?

Mọi chức năng cần giá đều đi qua `predictor.views.do_predict()`:

| Chức năng | View/endpoint | Cách sử dụng Extra Trees |
|---|---|---|
| Định giá trang chủ | `POST /predict/` | Dự đoán một xe, tính ±5%, khấu hao và lưu lịch sử |
| So sánh xe | `POST /compare-api/` | Gọi model độc lập cho hai xe rồi so kết quả |
| Gợi ý giá tin đăng | `POST /marketplace/goi-y-gia/` | Đề xuất giá AI và khoảng giá cho người bán |
| Chi tiết tin | `/marketplace/<id>/` | Bổ sung giá AI nếu tin chưa có hoặc cần hiển thị |
| TCO | `POST /tco-estimate/` | Dự đoán trạng thái hiện tại và trạng thái giả định sau 3/5 năm |
| Phòng Mô hình AI | `GET /model-visualization/data/` | Giá tóm tắt vẫn gọi `do_predict()`; activation lấy riêng từ neural model |

Ở runtime, `PRICE_MODEL_LOADED` được kiểm tra trước. Khi `car_extra_trees.pkl` nạp thành công, Extra Trees luôn tạo giá. CNN/LSTM chỉ được gọi để tạo giá khi Extra Trees không khả dụng. Quy tắc này ngăn hai model tạo ra hai mức giá cạnh tranh trên cùng request.

### 4.8 Extra Trees không làm những gì?

- Không đọc ảnh xe và không phát hiện vết trầy, tai nạn hoặc nội thất.
- Không phân tích nhận xét; đó là nhiệm vụ của pipeline sentiment.
- Không tự truy cập Internet hoặc tự cập nhật giá thị trường.
- Không tự huấn luyện lại khi có tin đăng mới.
- Feature importance không phải giải thích cục bộ cho một chiếc xe cụ thể.

Muốn giải thích trực tiếp từng dự đoán Extra Trees, hướng phù hợp hơn là bổ sung SHAP hoặc permutation analysis trên đúng pipeline chính, thay vì dùng heatmap CNN/LSTM.

## 5. Kết quả đánh giá

`predictor/train_extra_trees.py` đánh giá đồng thời theo ba cách để tránh chỉ dựa vào một random split thuận lợi.

| Cách đánh giá | Train | Validation | Test | MAE (triệu) | MAPE | RMSE (triệu) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random split | 13.476 | 1.684 | 1.685 | 8,72 | 2,54% | 21,98 | 99,89% |
| Temporal split, test năm 2026 | 11.134 | 1.538 | 4.173 | 46,21 | 6,08% | 97,37 | 98,85% |
| Hãng–dòng chưa xuất hiện ở train | 13.626 | — | 3.219 | 26,33 | 5,92% | 45,33 | 99,60% |

Temporal split là cơ sở đánh giá chính được ứng dụng dùng để hiển thị chỉ số mô hình. Nó giữ xe năm 2026 làm test, gần hơn với tình huống dự đoán cho nhóm xe mới so với chia ngẫu nhiên.

Kết quả temporal theo phân khúc giá:

| Phân khúc giá thật | Số mẫu | MAE (triệu) | MAPE |
|---|---:|---:|---:|
| Dưới 300 triệu | 418 | 2,75 | 1,05% |
| 300–dưới 700 triệu | 2.420 | 26,83 | 6,02% |
| 700–dưới 1.500 triệu | 477 | 141,89 | 16,42% |
| Từ 1.500 triệu | 858 | 68,85 | 2,93% |

### Cách diễn giải đúng các chỉ số

- MAE 46,21 triệu nghĩa là sai lệch tuyệt đối trung bình trên bộ test năm 2026 khoảng 46,21 triệu VND.
- MAPE 6,08% là sai số phần trăm tuyệt đối trung bình trên cùng bộ test.
- R² cao cho thấy mô hình giải thích tốt biến thiên của **nhãn trong dataset**, không tự động chứng minh độ chính xác ngoài thị trường.
- Temporal split đang dựa trên **năm sản xuất**, vì dataset chưa có thời điểm quan sát/giao dịch đầy đủ cho từng mẫu.
- Do toàn bộ nhãn hiện là giá ước lượng, kết quả này cần được xác nhận lại trên tập giao dịch thật độc lập trước khi triển khai nghiệp vụ.

## 6. Mô hình CNN 1D + LSTM

### 6.1 Vai trò hiện tại

CNN 1D + LSTM không phải mô hình định giá ưu tiên. Nó được giữ để:

- Làm phương án dự phòng nếu artifact Extra Trees không tải được.
- Trực quan hóa cách CNN và LSTM phản ứng với chuỗi vòng đời mô phỏng trên trang dành cho staff.
- Phục vụ nội dung nghiên cứu và trình bày kiến trúc học sâu của đồ án.

### 6.2 Tạo chuỗi vòng đời

Dataset chỉ chứa snapshot của từng xe, không có lịch sử đo thật qua nhiều thời điểm. Để phù hợp với mô hình chuỗi, hệ thống biến 13 đặc trưng cơ sở thành 6 trạng thái theo tiến trình 0%, 20%, 40%, 60%, 80% và 100% vòng đời hiện tại.

Ở từng bước, quãng đường, tuổi xe và số chủ được nội suy; `km_per_year` được tính lại. Một biến `progress` được nối thêm, tạo tensor đầu vào có kích thước:

```text
6 bước × 14 đặc trưng
```

Chuỗi này là **vòng đời mô phỏng từ một snapshot**, không phải lịch sử bảo dưỡng hay chuỗi giao dịch thực tế.

### 6.3 Kiến trúc

```text
Input (6 × 14)
    |
    +--> GaussianNoise(0,02)
    |
    +--> Conv1D(64, kernel=2) --> BatchNorm
    |    --> Conv1D(32, kernel=2) --> GlobalAveragePooling --> 32 số
    |
    +--> LSTM(48, dropout=0,1) ---------------------------> 48 số
    |
    +--> Trạng thái cuối của chuỗi -----------------------> 14 số
                                                               |
                            Ghép thành vector 94 chiều <--------+
                                      |
                          Dense(64, L2) --> Dropout(0,15)
                                      |
                                  Dense(32)
                                      |
                                  Dense(1)
                                      |
                           Tỷ lệ giá trị còn lại
```

Hai nhánh CNN và LSTM nhận cùng tensor đã chuẩn hóa sau `GaussianNoise` và chạy **song song**; kiến trúc thực tế không nối output CNN vào input LSTM. Nhánh trạng thái cuối là đường tắt lấy trực tiếp bước thứ sáu từ input sạch trước nhiễu.

#### GaussianNoise — tạo nhiễu nhỏ khi huấn luyện

`GaussianNoise(0.02)` cộng nhiễu Gaussian rất nhỏ vào tensor trong lúc train. Mục tiêu là buộc model không phụ thuộc tuyệt đối vào một giá trị chính xác của dữ liệu mô phỏng và cải thiện khả năng tổng quát. Khi `training=False`, lớp này không làm thay đổi đầu vào.

#### Nhánh CNN1D — tìm mẫu cục bộ

CNN1D trượt kernel dọc theo **trục sáu mốc vòng đời**, không trượt trên chiều cao/rộng của ảnh. Với kernel kích thước 2, mỗi phép tích chập quan sát hai mốc liền nhau. Một activation có thể viết giản lược:

```text
z[t, f] = bias[f] + Σ(kernel[k, feature, f] × x[t+k, feature])
a[t, f] = ReLU(z[t, f])
```

- `Conv1D(64, kernel_size=2)` tạo 64 bộ dò mẫu cấp đầu.
- `BatchNormalization` ổn định phân bố activation trong train.
- `Conv1D(32, kernel_size=2)` tổng hợp thành 32 kênh cấp cao hơn.
- `GlobalAveragePooling1D` lấy trung bình mỗi kênh qua trục thời gian, tạo vector 32 chiều.

Một filter có thể phản ứng với tổ hợp như tuổi và km cùng tăng, số chủ thay đổi, hoặc tốc độ tích lũy km thay đổi giữa hai mốc. Không nên gán thủ công “filter 5 là tuổi xe”: ý nghĩa filter được học từ dữ liệu và thường là tổ hợp nhiều đặc trưng.

#### Nhánh LSTM — giữ quan hệ theo thứ tự

LSTM đọc lần lượt sáu vector 14 chiều. Ở mỗi bước `t`, nó cập nhật cổng quên, cổng ghi, ứng viên bộ nhớ và cổng xuất:

```text
f_t = sigmoid(W_f x_t + U_f h_(t-1) + b_f)
i_t = sigmoid(W_i x_t + U_i h_(t-1) + b_i)
g_t = tanh   (W_g x_t + U_g h_(t-1) + b_g)
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t
o_t = sigmoid(W_o x_t + U_o h_(t-1) + b_o)
h_t = o_t ⊙ tanh(c_t)
```

Ý nghĩa trực quan:

- `f_t` quyết định phần bộ nhớ cũ cần giữ hoặc quên.
- `i_t` quyết định mức thông tin mới được ghi.
- `c_t` là bộ nhớ tích lũy.
- `o_t` quyết định phần bộ nhớ được đưa ra trạng thái ẩn.
- `h_t` là biểu diễn LSTM mà heatmap đang quan sát.

Nhánh có 48 memory unit và `dropout=0.1`, trả vector cuối 48 chiều cho dự đoán. Một probe LSTM riêng có cùng cấu hình và trọng số được dựng ở runtime với `return_sequences=True` để trả đủ sáu trạng thái `h_t` cho heatmap; probe không phải một model được huấn luyện lại.

#### Trạng thái hiện tại và tầng hợp nhất

Ngoài hai nhánh học đặc trưng, model lấy trực tiếp vector ở mốc thứ sáu, gồm 14 số. Ba nguồn được ghép:

```text
32 số CNN + 48 số LSTM + 14 số trạng thái cuối = 94 số
```

Vector 94 chiều đi qua `Dense(64)` có L2 regularization, `Dropout(0.15)`, `Dense(32)` và `Dense(1)`. Output là target ratio đã scale; `target_scaler.inverse_transform()` đưa nó về tỷ lệ gốc trước khi nhân giá tham chiếu.

CNN1D góp phần phát hiện mẫu biến đổi cục bộ; LSTM góp phần tóm tắt thứ tự và tác động tích lũy; trạng thái cuối giữ thông tin hiện tại chưa bị nén. Tuy nhiên cả ba chỉ học từ chuỗi vòng đời được tái tạo, không phải lịch sử đo thực.

#### Khi neural model làm fallback

Nếu Extra Trees không nạp được nhưng neural artifact sẵn sàng, `do_predict()` dùng CNN/LSTM để tạo target ratio. Độ bất định neural được ước tính bằng 20 lần forward pass với `training=True`, khiến dropout hoạt động; độ lệch chuẩn giữa 20 mức giá được kết hợp với MAE đã lưu. Kỹ thuật này là Monte Carlo Dropout và cũng chỉ tạo heuristic confidence, không phải khoảng tin cậy đã hiệu chỉnh.

### 6.4 Kết quả artifact neural riêng

Các chỉ số trong `neural_model_metrics.json` thuộc lần huấn luyện CNN/LSTM riêng, không phải kết quả của Extra Trees:

| Chỉ số | Giá trị |
|---|---:|
| Tổng mẫu của lần huấn luyện | 17.096 |
| Train / Validation / Test | 13.676 / 1.710 / 1.710 |
| Số bước chuỗi | 6 |
| Số đặc trưng mỗi bước | 14 |
| Số epoch | 74 |
| MAE | 24,85 triệu VND |
| MAPE | 7,81% |
| R² | 99,65% |

Các số liệu này được giữ để truy vết artifact neural cũ. Không so sánh trực tiếp với temporal test của Extra Trees nếu không nêu rõ hai mô hình dùng cách chia dữ liệu khác nhau.

### 6.5 Cách đọc trang Mô hình AI

- Heatmap CNN có 6 hàng theo các mốc vòng đời và hiển thị 16 filter nổi bật trong tổng số 32 filter của tầng được quan sát.
- Màu cyan biểu diễn độ mạnh activation sau ReLU; ô sáng hơn nghĩa là filter phản ứng mạnh hơn tại mốc đó.
- Heatmap LSTM có 6 hàng và hiển thị 16 memory unit nổi bật trong tổng số 48 unit.
- Màu cyan/cam thể hiện dấu và độ lớn tương đối của trạng thái ẩn `h(t)`, không phải giá xe hoặc xác suất.

Trang API trực quan hóa gọi hàm định giá chung nên con số giá có thể đến từ Extra Trees, trong khi heatmap vẫn được trích từ CNN/LSTM. Vì vậy, **heatmap neural không phải lời giải thích cho quyết định giá của Extra Trees**.

#### 6.5.1 Dữ liệu được gửi từ giao diện

Trang `/model-visualization/` chỉ cho tài khoản `is_staff`. JavaScript đọc hãng, dòng, năm, km, nhiên liệu, hộp số, tình trạng, số chủ, xuất xứ và màu rồi tạo query string đến:

```text
GET /model-visualization/data/?hang_xe=...&ten_xe=...&...
```

Backend kiểm tra hãng–dòng, giới hạn năm, `0 ≤ km ≤ 1.000.000`, `1 ≤ số chủ ≤ 10` và các lựa chọn phân loại. Sau validation, nó tạo chuỗi 6 × 14, scale bằng `neural_preprocessor.pkl`, chạy neural model và trả JSON gồm thông tin xe, giá, timeline, ma trận CNN, ma trận LSTM và metrics neural.

#### 6.5.2 Vì sao chỉ có 16 cột trên mỗi heatmap?

Tầng CNN quan sát có 32 filter và LSTM có 48 unit. Để giao diện không quá dày, hàm `normalize_activation_matrix()` tính:

```text
score_j = mean_t(abs(activation[t, j]))
```

Sau đó chọn 16 filter/unit có score lớn nhất và sắp xếp giảm dần. Vì vậy:

- `F19` nghĩa là filter mang chỉ số 19 trong tầng CNN, không phải “đặc trưng số 19”.
- `U23` nghĩa là unit 23 của LSTM, không phải “thuộc tính số 23”.
- Thứ tự cột có thể thay đổi theo chiếc xe vì nhóm nổi bật được chọn lại cho mỗi response.

#### 6.5.3 Cách đọc hàng và animation

- Hàng 1: 0% vòng đời, km và tuổi gần điểm bắt đầu mô phỏng.
- Hàng 2–5: 20%, 40%, 60%, 80%.
- Hàng 6: 100%, tương ứng snapshot người dùng nhập.
- Timeline dưới cùng hiển thị km và tuổi ở từng mốc; nhấn vào mốc để dừng.
- Viền đậm bao quanh hàng hiện tại.
- Hàng đã đi qua dùng alpha khoảng 55%; hàng chưa đến chỉ khoảng 12%; điều này là hiệu ứng phát lại, không phải độ tin cậy.
- Nút restart, play/pause và tốc độ 1× chỉ điều khiển animation, không chạy lại huấn luyện.

#### 6.5.4 Cách đọc màu CNN

JavaScript tìm cực đại trị tuyệt đối trong ma trận CNN rồi chuẩn hóa màu theo ma trận hiện tại:

```text
strength = min(abs(value) / max_abs_in_matrix, 1)
```

CNN dùng ReLU nên activation được hiển thị không âm:

- Cyan đậm/sáng: activation tương đối lớn; filter phát hiện mẫu phù hợp mạnh ở mốc đó.
- Cyan nhạt: activation nhỏ hoặc hàng đang bị giảm alpha vì animation.
- Màu trắng/xám nền không có nghĩa dữ liệu bị thiếu.
- Không so độ đậm tuyệt đối giữa hai xe khác nhau vì mỗi response có thang `max_abs` riêng.

Đường cyan ở mép trên lấy trung bình `abs(value)` của các cột theo từng hàng rồi chuẩn hóa về chiều cao nhỏ. Nó cho thấy “mức hoạt động tổng hợp” giữa sáu mốc, không phải giá dự đoán.

#### 6.5.5 Cách đọc màu LSTM

LSTM có giá trị âm và dương:

- Cam: `h_t ≥ 0`.
- Cyan/xanh lam đậm: `h_t < 0`.
- Màu càng đậm: trị tuyệt đối của trạng thái ẩn càng lớn so với cực đại của chính ma trận.
- Gần trắng: trạng thái gần 0 hoặc giảm alpha bởi animation.

Dấu âm không có nghĩa “tác động xấu”, dấu dương không đồng nghĩa “làm tăng giá”. Một unit đi vào tầng Dense cùng 93 giá trị khác; trọng số Dense mới quyết định cách dấu và độ lớn được sử dụng. Heatmap không hiển thị trực tiếp các cổng input/forget/output hoặc cell state `c_t`.

Đường cam phía trên cũng chỉ là trung bình trị tuyệt đối theo mốc. Nó giúp nhìn thời điểm LSTM thay đổi mạnh, không cho biết unit nào làm giá tăng hay giảm.

#### 6.5.6 Cách diễn đạt trang Mô hình AI khi thuyết trình

Có thể trình bày theo bốn bước:

1. “Trước hết đọc theo hàng: đây là sáu mốc vòng đời mô phỏng từ 0% đến 100%.”
2. “Sau đó đọc theo cột: F là filter CNN, U là memory unit LSTM; hệ thống chỉ chọn 16 cột nổi bật.”
3. “CNN dùng cyan để biểu diễn độ mạnh activation. LSTM dùng cam cho trạng thái ẩn dương và cyan cho trạng thái âm; độ đậm chỉ có ý nghĩa tương đối trong ma trận.”
4. “Heatmap cho thấy neural model xử lý chuỗi như thế nào, nhưng không giải thích trực tiếp giá Extra Trees đang được ưu tiên.”

#### 6.5.7 Những kết luận không được rút ra từ heatmap

- Không nói một ô là mức đóng góp theo triệu VND.
- Không gọi màu cam là “giá tăng” và cyan là “giá giảm”.
- Không suy ra quan hệ nhân quả giữa một filter/unit và thuộc tính xe.
- Không so cường độ màu tuyệt đối giữa hai lần chạy khác nhau.
- Không gọi sáu hàng là sáu lần giao dịch thật.
- Không dùng heatmap neural để giải thích quyết định của Extra Trees.

## 7. Mô hình phân tích cảm xúc

Phân tích nội dung đánh giá là pipeline độc lập với các mô hình định giá. Nó chỉ chạy khi người dùng gửi nhận xét cho một tin xe.

### 7.1 Dữ liệu vào và đầu ra

Đầu vào là `noi_dung`, chuỗi tiếng Việt không rỗng, tối đa 1.000 ký tự theo form/model. Đầu ra gồm:

- `cam_xuc`: `tich_cuc` hoặc `tieu_cuc`.
- `diem_cam_xuc`: xác suất của lớp `tich_cuc`, làm tròn 4 chữ số.
- Số sao 1–5 không do AI dự đoán; đó là lựa chọn trực tiếp của người dùng.

Luồng tổng quát:

```text
Nội dung nhận xét
    → TF-IDF character n-grams
    → Logistic Regression
    → xác suất tich_cuc
    → ngưỡng 0,5
    → tich_cuc / tieu_cuc
```

### 7.2 TF-IDF character n-gram hoạt động ra sao?

`TfidfVectorizer` dùng cấu hình thực tế:

```python
TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 5),
    min_df=1,
    sublinear_tf=True,
)
```

`char_wb` đệm khoảng trắng ở biên từ rồi tạo n-gram ký tự **bên trong từ**. Với một cụm ký tự `g` trong văn bản `d`, TF-IDF có thể hiểu giản lược:

```text
tf(g,d)  = mức xuất hiện của g trong d
idf(g)   = log((1 + số văn bản) / (1 + số văn bản chứa g)) + 1
tfidf    = tf × idf
```

`sublinear_tf=True` thay tần suất thô bằng `1 + log(tf)` khi `tf > 0`, giảm việc một cụm lặp nhiều lần thống trị vector. `min_df=1` phù hợp tập nhỏ vì không bỏ các cụm chỉ xuất hiện một lần.

Character n-gram hữu ích với nhận xét tiếng Việt vì:

- Chịu được một phần lỗi chính tả hoặc thiếu dấu.
- Nhận ra tiền tố/hậu tố và biến thể từ.
- Không phụ thuộc hoàn toàn vào bộ tách từ tiếng Việt.
- Giữ được tín hiệu trong từ ngắn hoặc cách viết không đồng nhất.

Đổi lại, vector có thể có rất nhiều chiều và một số cụm ký tự khó diễn giải bằng mắt.

### 7.3 Logistic Regression phân loại như thế nào?

Cấu hình thực tế:

```python
LogisticRegression(
    C=4,
    max_iter=1000,
    random_state=42,
)
```

Model nhận vector sparse `x` từ TF-IDF, tính:

```text
z = w·x + b
P(tich_cuc | x) = 1 / (1 + exp(-z))
```

`C=4` là nghịch đảo cường độ regularization: C lớn hơn cho phép trọng số linh hoạt hơn, nhưng cũng có thể tăng nguy cơ overfit trên tập nhỏ. `max_iter=1000` cho solver đủ số vòng hội tụ.

Tên “Logistic Regression” dễ gây nhầm. Trong project, thuật toán này **không hồi quy giá**. Nó mô hình hóa log-odds/xác suất lớp và hoạt động như bộ phân loại nhị phân.

`analyze_sentiment()` đọc `predict_proba()`, tìm đúng vị trí của lớp `tich_cuc` trong `classes_`, rồi áp ngưỡng:

```text
positive_probability >= 0.5 → tich_cuc
positive_probability <  0.5 → tieu_cuc
```

### 7.4 Huấn luyện và đánh giá

`sentiment_dataset.csv` hiện có 80 câu. Script dùng:

- `train_test_split(test_size=0.25, random_state=42, stratify=labels)`.
- 60 câu train và 20 câu holdout trong bước đánh giá.
- Accuracy holdout hiện tại: 75%.
- Sau khi ghi accuracy, pipeline được fit lại trên đủ 80 câu rồi lưu thành `sentiment_model.pkl`.

Artifact và metrics:

| File | Vai trò |
|---|---|
| `sentiment_model.pkl` | Pipeline TF-IDF + Logistic Regression đã fit |
| `sentiment_metrics.json` | Tên model, số mẫu, holdout và accuracy |

75% chỉ mô tả 20 câu holdout của tập demo. Source không lưu precision, recall, F1 hoặc confusion matrix, nên tài liệu không tự tạo các số đó.

### 7.5 Pipeline đóng góp vào website như thế nào?

Trong `review_create_view()`:

1. Django yêu cầu đăng nhập.
2. Form kiểm tra số sao và nội dung.
3. Ràng buộc database bảo đảm một user chỉ đánh giá một tin một lần.
4. `analyze_sentiment(review.noi_dung)` tạo nhãn và điểm.
5. `DanhGiaXe` lưu kết quả cùng người dùng, tin, hãng, dòng, sao và thời gian.
6. `listing_detail.html` hiển thị “Tích cực” nền xanh hoặc “Tiêu cực” nền đỏ cùng điểm xác suất.

Mô hình giúp người xem quét nhanh xu hướng nội dung, nhưng không thay thế số sao và không xác minh nhận xét đúng hay sai. Khi artifact không nạp được, code trả fallback `tich_cuc, 0.5`; đây là hành vi an toàn để chức năng không lỗi, không phải dự đoán có độ tin cậy.

### 7.6 Cách diễn đạt khi thuyết trình

> TF-IDF là bước biến văn bản thành vector số bằng các cụm ký tự 2–5. Character n-gram giúp chịu lỗi chính tả và biến thể cách viết tốt hơn trên tập nhỏ. Logistic Regression nhận vector này, tính xác suất tích cực và chọn nhãn theo ngưỡng 0,5. Dù có chữ Regression, nó đang làm phân loại cảm xúc, hoàn toàn không tham gia dự đoán giá xe.

Do quy mô dữ liệu nhỏ, kết quả chỉ hỗ trợ phân loại sơ bộ; số sao do người dùng chọn vẫn là thông tin đánh giá chính.

## 8. Chức năng web và phân quyền

| Chức năng | URL | Quyền truy cập |
|---|---|---|
| Trang chủ và form định giá | `/` | Công khai |
| API dự đoán | `/predict/` | Công khai; lưu lịch sử khi đã đăng nhập |
| Ước tính TCO | `/tco-estimate/` | Công khai |
| Đăng ký / đăng nhập | `/register/`, `/login/` | Công khai |
| Tài khoản | `/account/` | Người dùng đăng nhập |
| Sàn xe | `/marketplace/` | Công khai |
| Đăng bán xe | `/marketplace/dang-ban/` | Người dùng đăng nhập |
| Gợi ý giá cho tin đăng | `/marketplace/goi-y-gia/` | Người dùng đăng nhập |
| Chi tiết tin | `/marketplace/<id>/` | Công khai |
| Sửa/xóa tin | `/marketplace/<id>/sua/`, `/xoa/` | Chủ tin |
| Gửi đánh giá | `/marketplace/<id>/danh-gia/` | Người dùng đăng nhập |
| So sánh xe | `/compare/`, `/compare-api/` | Công khai |
| Thống kê | `/statistics/` | Công khai |
| Lịch sử dự đoán | `/history/` | Người dùng đăng nhập |
| Phòng mô hình AI | `/model-visualization/` | Staff |
| API activation | `/model-visualization/data/` | Staff |
| Danh sách dòng xe/năm | `/get-models/`, `/get-nam-sx/` | Công khai |
| Django admin | `/admin/` | Staff/superuser theo quyền Django |

### Kết quả định giá trên trang chủ

Sau khi nhập thông tin xe, người dùng nhận được:

- Giá dự đoán theo triệu VND.
- Khoảng dao động tham khảo ±5%.
- Giá gốc tham chiếu và tỷ lệ khấu hao.
- Độ tin cậy ước tính.
- Phân tích chi tiết và dữ liệu đầu vào đã chọn.

### So sánh hai xe

Mỗi xe được dự đoán độc lập bằng cùng luồng mô hình. Giao diện đối chiếu giá dự đoán, giá thị trường nếu có, giá xe mới tham chiếu, khoảng giá, khấu hao và độ tin cậy; sau đó nêu xe có giá trị thị trường cao hơn và mức chênh lệch.

### Sàn xe và đánh giá

Người dùng có thể đăng một xe kèm ảnh, thông số, giá rao và thông tin liên hệ. Hệ thống dùng cùng hàm dự đoán để đề xuất giá AI. Chỉ chủ tin mới được sửa hoặc xóa tin. Mỗi tài khoản chỉ được tạo một đánh giá cho một tin; nội dung đánh giá được đưa qua mô hình NLP để lưu nhãn cảm xúc.

## 9. Giá thị trường, crawler và TCO

### 9.1 Mặt bằng giá thị trường

Giá thị trường tổng hợp từ:

- Các tin đăng đang hoạt động trong ValuDrive Marketplace.
- Bản ghi `GiaThiTruong` được thu thập trong 30 ngày gần nhất.
- Cùng hãng và dòng xe, ưu tiên năm sản xuất trong phạm vi ±2 năm.

Kết quả bao gồm số mẫu, khoảng giá và mức giá đại diện. Nếu không đủ dữ liệu phù hợp, giao diện hiển thị rõ trạng thái chưa có dữ liệu thay vì tự tạo số liệu thị trường.

### 9.2 Crawler giá công khai

Management command hỗ trợ đọc JSON-LD từ một URL công khai được phép thu thập, có kiểm tra `robots.txt`:

```powershell
python manage.py crawl_market_prices `
  --source chotot `
  --url "https://example.com/tin-xe" `
  --brand "Toyota" `
  --model "Camry" `
  --year 2024
```

`--source` nhận `chotot`, `bonbanh` hoặc `khac`. Người vận hành phải tuân thủ điều khoản của website, bản quyền dữ liệu, giới hạn truy cập và quy định pháp luật. Command không vượt qua đăng nhập, CAPTCHA hay cơ chế chống thu thập.

### 9.3 Ước tính tổng chi phí sở hữu

TCO hỗ trợ thời hạn 3 hoặc 5 năm:

```text
TCO = khấu hao dự kiến + chi phí năng lượng + chi phí bảo dưỡng
```

Giả định hiện tại:

| Nhiên liệu | Mức tiêu thụ | Đơn giá mặc định | Bảo dưỡng/năm |
|---|---:|---:|---:|
| Xăng | 8,0 lít/100 km | 25.000 VND/lít | 1,8% giá xe |
| Dầu | 7,0 lít/100 km | 22.000 VND/lít | 2,0% giá xe |
| Điện | 18,0 kWh/100 km | 3.500 VND/kWh | 1,2% giá xe |
| Hybrid | 5,0 lít/100 km | 25.000 VND/lít | 1,6% giá xe |

Khấu hao được ước tính bằng cách gọi mô hình cho trạng thái hiện tại và trạng thái xe sau thời hạn đã chọn. Người dùng có thể điều chỉnh số km/năm và giá năng lượng trong giới hạn form.

## 10. Cơ sở dữ liệu

Dự án dùng SQLite trong cấu hình phát triển và Django ORM với các model chính:

| Model | Vai trò |
|---|---|
| `User` | Tài khoản, xác thực và phân quyền Django |
| `LichSuDuDoan` | Lưu thông số xe, giá dự đoán, khấu hao, độ tin cậy và người thực hiện |
| `TinDangXe` | Tin bán xe, ảnh, giá rao, giá AI, liên hệ, trạng thái và chủ tin |
| `DanhGiaXe` | Điểm sao, nội dung, cảm xúc, người đánh giá và tin được đánh giá |
| `GiaThiTruong` | Giá tham khảo bên ngoài, nguồn, URL và thời điểm thu thập |

File `db.sqlite3` và thư mục `media/` là dữ liệu runtime cục bộ, được loại khỏi Git theo `.gitignore`.

## 11. Cấu trúc source code và artifact

```text
valudrive/
├── manage.py
├── requirements.txt
├── README.md
├── car_price_project/             # Cấu hình Django đang chạy
├── predictor/
│   ├── models.py                  # Các model nghiệp vụ
│   ├── views.py                   # Luồng web, dự đoán, TCO, marketplace
│   ├── urls.py                    # URL của ứng dụng
│   ├── forms.py                   # Form tài khoản, tin đăng, đánh giá
│   ├── tests.py                   # Kiểm thử dữ liệu, AI và nghiệp vụ
│   ├── prepare_cars_dataset.py    # Chuẩn hóa và gắn nguồn nhãn
│   ├── train_extra_trees.py       # Huấn luyện mô hình định giá chính
│   ├── train_model.py             # Huấn luyện CNN 1D + LSTM
│   ├── neural_features.py         # Tạo chuỗi vòng đời 6 × 14
│   ├── train_sentiment.py         # Huấn luyện mô hình NLP
│   ├── sentiment.py               # Nạp và suy luận cảm xúc
│   ├── management/commands/
│   │   └── crawl_market_prices.py # Thu thập giá công khai
│   ├── cars_dataset.csv
│   ├── car_extra_trees.pkl
│   ├── car_cnn_lstm.keras
│   ├── neural_preprocessor.pkl
│   ├── encoders.pkl
│   ├── sentiment_model.pkl
│   ├── model_metrics.json
│   ├── neural_model_metrics.json
│   └── sentiment_metrics.json
├── templates/predictor/           # Giao diện Django
└── static/predictor/              # CSS/JavaScript cho trực quan hóa
```

Vai trò các artifact:

| Artifact | Nội dung |
|---|---|
| `car_extra_trees.pkl` | Pipeline TargetEncoder + Extra Trees đang định giá chính |
| `model_metrics.json` | Audit dữ liệu và kết quả đánh giá Extra Trees |
| `car_cnn_lstm.keras` | Mô hình neural dự phòng/trực quan hóa |
| `neural_preprocessor.pkl` | Bộ chuẩn hóa chuỗi neural |
| `encoders.pkl` | Encoder và metadata dùng cho neural |
| `neural_model_metrics.json` | Chỉ số riêng của CNN/LSTM |
| `sentiment_model.pkl` | Pipeline TF-IDF + Logistic Regression |
| `sentiment_metrics.json` | Chỉ số của mô hình cảm xúc |

Thư mục `valudrive/` lồng bên trong repository là bản cấu trúc cũ được lưu lại; các lệnh trong tài liệu này áp dụng cho project ở thư mục gốc chứa `manage.py`.

## 12. Cài đặt và chạy dự án

### 12.1 Yêu cầu

- Python phù hợp với TensorFlow 2.20 và các package trong `requirements.txt`.
- Các thư viện chính: Django 4.2+, scikit-learn 1.9.0, pandas, NumPy, joblib, TensorFlow 2.20.x và Pillow.

### 12.2 Cài đặt trên Windows PowerShell

Chạy tại thư mục chứa `manage.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Mở `http://127.0.0.1:8000/`. Tài khoản tạo bằng `createsuperuser` có thể truy cập Django admin và phòng Mô hình AI.

Trên Linux/macOS, thay lệnh kích hoạt bằng:

```bash
source .venv/bin/activate
```

### 12.3 Lưu ý triển khai

Cấu hình hiện tại phục vụ phát triển: SQLite, `DEBUG=True` và `ALLOWED_HOSTS=['*']`. Trước khi triển khai thật cần đưa `SECRET_KEY` vào biến môi trường, tắt debug, giới hạn host, cấu hình static/media, chọn cơ sở dữ liệu phù hợp và dùng WSGI/ASGI server chuyên dụng.

## 13. Huấn luyện lại mô hình

### 13.1 Chuẩn hóa dữ liệu

```powershell
python predictor/prepare_cars_dataset.py
```

Script chuẩn hóa schema, loại năm tương lai và đảm bảo mỗi nhãn có nguồn `gia_uoc_luong` hoặc `gia_giao_dich_thuc`.

### 13.2 Huấn luyện Extra Trees — mô hình chính

```powershell
python predictor/train_extra_trees.py
```

Kết quả ghi vào:

- `predictor/car_extra_trees.pkl`.
- `predictor/model_metrics.json`.

Script thực hiện audit, random split, temporal split, split theo hãng–dòng chưa gặp, báo cáo theo phân khúc/hãng/nguồn nhãn và cuối cùng fit artifact triển khai trên toàn bộ dữ liệu hợp lệ.

### 13.3 Huấn luyện CNN 1D + LSTM — tùy chọn

```powershell
python predictor/train_model.py
```

Kết quả ghi riêng vào `car_cnn_lstm.keras`, `neural_preprocessor.pkl`, `encoders.pkl` và `neural_model_metrics.json`.

### 13.4 Huấn luyện mô hình cảm xúc — tùy chọn

```powershell
python predictor/train_sentiment.py
```

Sau khi thay artifact, cần khởi động lại Django để tiến trình nạp mô hình mới. Nên lưu lại phiên bản dataset, tham số, thời gian huấn luyện và kết quả test tương ứng với từng artifact.

## 14. Kiểm thử

Kiểm tra cấu hình Django:

```powershell
python manage.py check
```

Chạy toàn bộ test:

```powershell
python manage.py test
```

Bộ test hiện bao phủ các nhóm quan trọng:

- Audit dữ liệu, năm tương lai, bản ghi trùng và nguồn nhãn giá.
- Chia temporal và chia hãng–dòng để hạn chế leakage.
- Tạo chuỗi vòng đời neural.
- Tích hợp endpoint dự đoán với Extra Trees.
- Quyền staff cho trang/API trực quan hóa mô hình.
- Đăng nhập, quyền sở hữu và CRUD tin đăng.
- Giá AI gợi ý, mặt bằng giá thị trường và crawler.
- Đánh giá xe, NLP sentiment và ràng buộc một đánh giá/người/tin.
- Ước tính TCO.

## 15. Giới hạn và hướng phát triển

1. Toàn bộ 16.845 nhãn hiện tại là giá ước lượng; chưa có tập giao dịch thật độc lập để xác nhận độ chính xác ngoài thị trường.
2. Dataset chưa lưu đầy đủ ngày quan sát/giao dịch, nên temporal split đang dùng năm sản xuất làm đại diện cho thời gian.
3. Một số hãng, dòng xe và phân khúc có ít mẫu; sai số có thể cao dù chỉ số tổng thể tốt.
4. Extra Trees không ngoại suy tự nhiên tốt khi xuất hiện xe, công nghệ hoặc mức giá nằm ngoài phạm vi dữ liệu huấn luyện.
5. Độ tin cậy là heuristic dựa trên độ phân tán của cây và MAE, không phải khoảng tin cậy đã hiệu chỉnh xác suất.
6. Chuỗi CNN/LSTM là dữ liệu vòng đời mô phỏng, không phải chuỗi quan sát thực tế.
7. Heatmap CNN/LSTM không giải thích quyết định của Extra Trees đang dùng để định giá chính.
8. Mô hình cảm xúc dùng tập dữ liệu nhỏ và chỉ phù hợp minh họa.
9. Giá thị trường từ tin đăng là giá chào bán, có thể khác giá giao dịch cuối cùng.

Hướng phát triển ưu tiên là thu thập giá giao dịch thật có nguồn, bổ sung thời điểm quan sát, kiểm định trên dữ liệu ngoài mẫu, theo dõi drift, hiệu chỉnh khoảng dự đoán và bổ sung cơ chế giải thích phù hợp trực tiếp với Extra Trees.

---

Tài liệu này mô tả source code và artifact đang có tại thời điểm **03/08/2026**. Khi thay dataset hoặc huấn luyện lại mô hình, cần cập nhật đồng thời các số liệu trong README và các file metrics tương ứng.
