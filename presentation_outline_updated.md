# KỊCH BẢN CẬP NHẬT — VALUDRIVE AI FINAL PROFESSIONAL

Tài liệu này đi kèm `Du_Doan_Gia_Xe_Cu_AI_Final_Professional.pptx`. Kịch bản slide 1–12 dưới đây được bổ sung sau khi đối chiếu trực tiếp nội dung, sơ đồ và ghi chú trong PowerPoint. Nội dung slide 13–20 được giữ nguyên.

---

## Slide 1 — Dự đoán giá xe ô tô cũ tích hợp AI

### Mục tiêu của slide

Mở đầu bài trình bày, giới thiệu tên đề tài, tên sản phẩm ValuDrive AI và định hướng nội dung chính của đồ án.

### Ý chính

ValuDrive AI là website Django tích hợp nhiều pipeline AI để hỗ trợ định giá xe cũ, phân tích nhận xét và trực quan hóa hoạt động của mô hình chuỗi.

### Lời thuyết trình

Kính chào thầy cô và các bạn. Nhóm 1 xin trình bày đề tài “Dự đoán giá xe ô tô cũ tích hợp AI”, với tên sản phẩm là ValuDrive AI. Mục tiêu của đồ án không chỉ là huấn luyện một mô hình dự đoán, mà còn đưa các kết quả AI vào một website có thể sử dụng trực tiếp. Hệ thống gồm ba pipeline chính: Extra Trees hỗ trợ định giá xe, mô hình NLP phân tích nội dung đánh giá và CNN1D–LSTM phục vụ trực quan hóa chuỗi vòng đời xe. Trong phần trình bày, nhóm sẽ lần lượt giới thiệu nền tảng công nghệ, kiến trúc hệ thống, các chức năng website và phần trọng tâm về mô hình AI.

### Giải thích thuật ngữ

- **ValuDrive AI:** tên sản phẩm website của đồ án.
- **Pipeline AI:** chuỗi bước từ tiếp nhận, biến đổi dữ liệu đến suy luận và trả kết quả.
- **Tích hợp AI:** đưa mô hình đã huấn luyện vào luồng xử lý thật của ứng dụng, thay vì chỉ chạy riêng trong script hoặc notebook.

### Câu chuyển tiếp

“Trước khi đi vào kiến trúc và chức năng, nhóm xin giới thiệu các thành viên thực hiện đồ án.”

### Câu hỏi có thể gặp

Điểm khác biệt giữa đồ án này và một chương trình dự đoán giá chạy độc lập là gì?

### Trả lời đề xuất

Đồ án triển khai mô hình trong một hệ thống web hoàn chỉnh. Người dùng nhập dữ liệu trên giao diện, Django kiểm tra và chuyển dữ liệu đến đúng pipeline, sau đó kết quả được trả về website và những thông tin nghiệp vụ cần thiết được lưu trong cơ sở dữ liệu.

---

## Slide 2 — Thành viên nhóm

### Mục tiêu của slide

Giới thiệu ba thành viên và cho thấy phạm vi công việc của nhóm bao phủ toàn bộ quy trình phát triển sản phẩm.

### Ý chính

Nhóm gồm Nguyễn Duy Khang, Huỳnh Hoài Mong và Phạm Văn Quỳnh, cùng thuộc ngành Công nghệ thông tin.

### Lời thuyết trình

Nhóm thực hiện đề tài gồm ba thành viên: Nguyễn Duy Khang, mã sinh viên K15THO0013; Huỳnh Hoài Mong, mã sinh viên K15THO0016; và Phạm Văn Quỳnh, mã sinh viên K15THO0024. Cả ba thành viên đều thuộc ngành Công nghệ thông tin. Trong quá trình thực hiện, nhóm phối hợp xuyên suốt các phần: chuẩn bị dữ liệu, huấn luyện và đánh giá mô hình, xây dựng backend Django, phát triển giao diện và kiểm thử hệ thống. Khi thuyết trình, các thành viên có thể lần lượt phụ trách phần tổng quan kiến trúc, chức năng website và các mô hình AI.

### Câu chuyển tiếp

“Để triển khai các phần việc đó thành một hệ thống thống nhất, nhóm sử dụng các công nghệ được trình bày ở slide tiếp theo.”

### Câu hỏi có thể gặp

Nhóm phân chia công việc như thế nào để các phần mô hình và website kết nối được với nhau?

### Trả lời đề xuất

Nhóm phân chia theo các mảng chính nhưng cùng thống nhất định dạng dữ liệu đầu vào, đầu ra của mô hình và endpoint tích hợp. Nhờ đó, phần giao diện, backend và AI có thể phát triển song song nhưng vẫn ghép lại thành một luồng hoàn chỉnh.

---

## Slide 3 — Môi trường thực thi và công nghệ

### Mục tiêu của slide

Giới thiệu nền tảng backend, frontend, cơ sở dữ liệu và thư viện AI được sử dụng trong sản phẩm.

### Ý chính

Hệ thống sử dụng Django làm lớp điều phối trung tâm; JavaScript giao tiếp với backend bằng Fetch API; Scikit-learn và TensorFlow/Keras đảm nhiệm các mô hình; SQLite lưu dữ liệu nghiệp vụ.

### Lời thuyết trình

Hệ thống chạy trên Python và sử dụng Django 4.2 trở lên làm framework backend. Dữ liệu nghiệp vụ được lưu trong SQLite thông qua Django ORM. Ở phía giao diện, nhóm sử dụng HTML, CSS và JavaScript; Fetch API gửi yêu cầu bất đồng bộ đến backend, còn Canvas 2D hỗ trợ phần trực quan hóa. Về AI và xử lý dữ liệu, Scikit-learn 1.9 đảm nhiệm mô hình Extra Trees và pipeline NLP; TensorFlow/Keras 2.20 dùng để nạp CNN1D–LSTM; NumPy, pandas và joblib hỗ trợ biến đổi dữ liệu và lưu, nạp artifact. Các công nghệ phối hợp theo một luồng thống nhất: template hiển thị giao diện, JavaScript gửi request, Django kiểm tra dữ liệu và gọi artifact AI, sau đó trả JSON hoặc HTML; SQLite chỉ lưu những dữ liệu nghiệp vụ cần theo dõi.

### Giải thích thuật ngữ

- **Django ORM:** lớp ánh xạ giữa đối tượng Python và bảng trong cơ sở dữ liệu.
- **Fetch API:** giao diện JavaScript dùng để gửi yêu cầu HTTP mà không phải tải lại toàn bộ trang.
- **Canvas 2D:** vùng vẽ trên trình duyệt dùng cho các thành phần trực quan hóa động.
- **Artifact AI:** tệp mô hình hoặc bộ tiền xử lý đã được huấn luyện và lưu lại.

### Câu chuyển tiếp

“Từ các công nghệ này, nhóm tổ chức hệ thống theo kiến trúc trong đó Django điều phối cả ba pipeline AI và dữ liệu nghiệp vụ.”

### Câu hỏi có thể gặp

Vì sao nhóm chọn Django thay vì để trình duyệt gọi trực tiếp mô hình AI?

### Trả lời đề xuất

Django cung cấp lớp validation, xác thực, phân quyền, truy cập cơ sở dữ liệu và điều phối endpoint. Mô hình được giữ ở phía máy chủ nên dễ quản lý artifact, bảo vệ logic xử lý và bảo đảm mọi yêu cầu đi qua cùng một quy trình kiểm tra.

---

## Slide 4 — Kiến trúc tổng thể hệ thống

### Mục tiêu của slide

Giải thích quan hệ giữa người dùng, Fetch API, Django, ba nhánh AI, SQLite và phần kết quả trên giao diện.

### Ý chính

Trình duyệt không gọi trực tiếp mô hình. Mọi yêu cầu đi qua Django để được kiểm tra và chuyển đến đúng pipeline hoặc nguồn dữ liệu.

### Lời thuyết trình

Sơ đồ mô tả kiến trúc tổng thể của ValuDrive AI. Từ trình duyệt, người dùng thao tác trên giao diện HTML, CSS và JavaScript. Fetch API đóng vai trò lớp giao tiếp, đóng gói dữ liệu dưới dạng FormData hoặc query string và nhận phản hồi JSON. Django là trung tâm điều phối: URL định tuyến request đến view, view thực hiện validation, kiểm tra đăng nhập hoặc quyền truy cập, rồi chọn đúng chức năng. Nhánh định giá chính sử dụng TargetEncoder 5-fold và Extra Trees gồm 150 cây để tạo tỷ lệ giá trị còn lại. Nhánh phân tích đánh giá sử dụng TF-IDF character n-gram từ 2 đến 5 ký tự cùng Logistic Regression để phân loại tích cực hoặc tiêu cực. Phòng mô hình dành cho staff dùng CNN1D–LSTM để lấy activation tại sáu mốc vòng đời và tạo heatmap trung gian. SQLite lưu tài khoản, lịch sử, tin đăng, đánh giá và dữ liệu giá thị trường. Cuối cùng, kết quả như giá, nhãn cảm xúc, heatmap hoặc lịch sử được trả lại giao diện.

### Giải thích thuật ngữ

- **Endpoint:** địa chỉ backend tiếp nhận một loại yêu cầu cụ thể.
- **Validation:** kiểm tra kiểu, phạm vi và tính hợp lệ của dữ liệu trước khi xử lý.
- **Authentication và Permission:** xác định người dùng là ai và họ được phép dùng chức năng nào.
- **Activation:** giá trị phản ứng trung gian của một lớp trong mạng nơ-ron.

### Câu chuyển tiếp

“Kiến trúc vừa rồi cho biết các thành phần nằm ở đâu; slide tiếp theo mô tả một yêu cầu đi qua các thành phần đó theo thứ tự nào.”

### Câu hỏi có thể gặp

Ba pipeline AI trong sơ đồ có phải cùng tham gia vào một lần dự đoán giá không?

### Trả lời đề xuất

Không. Django chọn pipeline theo chức năng được gọi. Dự đoán giá dùng Extra Trees, đánh giá văn bản dùng TF-IDF với Logistic Regression, còn CNN1D–LSTM phục vụ trang trực quan hóa dành cho staff. Các pipeline cùng thuộc một hệ thống nhưng có nhiệm vụ và đầu ra riêng.

---

## Slide 5 — Luồng hoạt động của hệ thống

### Mục tiêu của slide

Trình bày sáu bước xử lý chung từ thao tác của người dùng đến khi kết quả xuất hiện trên giao diện.

### Ý chính

Mỗi chức năng gọi đúng endpoint và pipeline; Django chỉ suy luận bằng artifact đã nạp, không huấn luyện lại mô hình trong request.

### Lời thuyết trình

Luồng hoạt động tổng thể gồm sáu bước. Bước một, người dùng nhập hoặc chọn dữ liệu, chẳng hạn thông số xe hay nội dung đánh giá. Bước hai, JavaScript kiểm tra cơ bản và thu thập dữ liệu thành FormData. Bước ba, Fetch API gửi yêu cầu POST hoặc GET đến đúng Django endpoint. Bước bốn, backend tiếp tục validation, tạo các biến cần thiết và chọn pipeline tương ứng. Bước năm, artifact AI thực hiện suy luận; SQLite chỉ tham gia khi chức năng cần đọc hoặc lưu dữ liệu nghiệp vụ. Bước sáu, backend trả JSON hoặc render HTML để hiển thị kết quả. Điểm cần nhấn mạnh là việc huấn luyện được thực hiện trước bằng các script riêng. Trong request của người dùng, Django chỉ nạp và sử dụng artifact đã huấn luyện nên phản hồi nhanh và ổn định hơn.

### Giải thích thuật ngữ

- **FormData:** cấu trúc trình duyệt dùng để đóng gói dữ liệu biểu mẫu gửi lên server.
- **Suy luận:** dùng mô hình đã học để tạo dự đoán cho dữ liệu mới.
- **JSON response:** phản hồi dữ liệu có cấu trúc để JavaScript cập nhật giao diện.
- **Render HTML:** backend tạo trang HTML hoàn chỉnh từ template và dữ liệu.

### Câu chuyển tiếp

“Sau phần luồng tổng quát, nhóm chuyển sang các chức năng mà người dùng trực tiếp nhìn thấy trên website, bắt đầu từ trang chủ và xác thực.”

### Câu hỏi có thể gặp

Vì sao không huấn luyện lại mô hình mỗi khi người dùng gửi dữ liệu mới?

### Trả lời đề xuất

Huấn luyện cần nhiều thời gian và tài nguyên, trong khi một request web cần phản hồi nhanh. Hệ thống vì thế tách offline training khỏi online inference: mô hình được huấn luyện, đánh giá và lưu trước; website chỉ dùng artifact đó để suy luận.

---

## Slide 6 — Trang chủ và xác thực người dùng

### Mục tiêu của slide

Giới thiệu điểm vào chính của website và vai trò của đăng ký, đăng nhập đối với các chức năng cá nhân.

### Ý chính

Khách có thể tiếp cận chức năng định giá; tài khoản Django mở thêm lịch sử và các thao tác gắn với người dùng như đăng tin, gửi đánh giá.

### Lời thuyết trình

Ba hình ảnh trên slide minh họa luồng bắt đầu của người dùng. Trang chủ là điểm vào của chức năng định giá, TCO, xu hướng và hệ thống điều hướng đến sàn xe, so sánh, thống kê hoặc lịch sử. Người dùng chưa đăng nhập vẫn có thể thực hiện dự đoán cơ bản. Khi đăng ký, hệ thống tạo một tài khoản Django User; khi đăng nhập thành công, Django thiết lập phiên xác thực. Tài khoản giúp gắn dữ liệu với đúng người dùng, từ đó mở lịch sử dự đoán và các chức năng cá nhân như đăng bán xe hoặc gửi đánh giá. Như vậy, xác thực không phải là một phần của mô hình AI, nhưng là lớp nghiệp vụ cần thiết để quản lý dữ liệu và quyền sử dụng an toàn hơn.

### Giải thích thuật ngữ

- **Django User:** mô hình người dùng có sẵn của Django dùng cho tài khoản và xác thực.
- **Session:** trạng thái đăng nhập được duy trì giữa các request.
- **Chức năng cá nhân:** chức năng có dữ liệu hoặc quyền thao tác gắn với một tài khoản cụ thể.

### Câu chuyển tiếp

“Từ trang chủ, chức năng trung tâm của đồ án bắt đầu khi người dùng nhập thông số xe và gửi yêu cầu định giá.”

### Câu hỏi có thể gặp

Tại sao dự đoán giá có thể dùng khi chưa đăng nhập nhưng lịch sử lại yêu cầu tài khoản?

### Trả lời đề xuất

Dự đoán cơ bản được mở để giảm rào cản sử dụng. Lịch sử là dữ liệu riêng cần biết chính xác chủ sở hữu, nên hệ thống yêu cầu đăng nhập để chỉ lưu và hiển thị các bản ghi của đúng tài khoản.

---

## Slide 7 — Nhập thông tin và gửi yêu cầu dự đoán

### Mục tiêu của slide

Làm rõ dữ liệu người dùng nhập, dữ liệu backend bổ sung, bước validation và đường đi đến kết quả Extra Trees.

### Ý chính

Form có 10 trường người dùng nhập; backend kiểm tra tính hợp lệ, bổ sung đặc trưng dẫn xuất và đưa dữ liệu qua TargetEncoder cùng Extra Trees.

### Lời thuyết trình

Form định giá thu thập đúng mười trường đang được sử dụng trong source code. Bảy trường phân loại gồm hãng, dòng xe, nhiên liệu, hộp số, tình trạng, xuất xứ và màu sắc. Ba trường số gồm năm sản xuất, số kilomet đã đi và số chủ sở hữu. JavaScript gửi các trường này bằng POST đến endpoint `/predict/`. Ở backend, hệ thống kiểm tra cặp hãng–dòng có hợp lệ hay không, năm sản xuất và số kilomet có nằm trong giới hạn cho phép hay không, đồng thời chuẩn hóa các giá trị nhiên liệu và hộp số. Sau đó backend tra giá gốc tham chiếu, tính tuổi xe và số kilomet trung bình mỗi năm. Dữ liệu hoàn chỉnh đi qua TargetEncoder rồi Extra Trees. Mô hình dự đoán tỷ lệ giá trị còn lại; backend dùng tỷ lệ này cùng giá tham chiếu để quy đổi ra kết quả theo triệu đồng và trả về JSON.

### Giải thích thuật ngữ

- **Trường phân loại:** thuộc tính nhận một nhãn, ví dụ hãng xe hoặc loại nhiên liệu.
- **Đặc trưng dẫn xuất:** biến mới được tính từ dữ liệu ban đầu, như tuổi xe hoặc km mỗi năm.
- **TargetEncoder:** biến đổi nhãn phân loại thành giá trị số dựa trên thông tin học được từ tập huấn luyện.
- **Extra Trees:** mô hình ensemble tổng hợp kết quả từ nhiều cây quyết định ngẫu nhiên hóa.

### Câu chuyển tiếp

“Sau khi pipeline hoàn tất, website không chỉ hiển thị một con số mà còn bổ sung các thông tin giúp người dùng diễn giải kết quả.”

### Câu hỏi có thể gặp

Tại sao backend phải tính thêm tuổi xe và kilomet trung bình mỗi năm khi form đã có năm và số kilomet?

### Trả lời đề xuất

Hai biến dẫn xuất biểu diễn trực tiếp mức độ cũ và cường độ sử dụng xe. Chúng giúp mô hình nhận biết rõ hơn sự khác nhau giữa hai xe có cùng số kilomet nhưng khác tuổi, hoặc cùng tuổi nhưng tần suất sử dụng khác nhau.

---

## Slide 8 — Kết quả dự đoán và cách sử dụng

### Mục tiêu của slide

Giải thích các thành phần của kết quả định giá và giới hạn cần lưu ý khi sử dụng.

### Ý chính

Giá dự đoán được trình bày theo triệu VND, kèm khoảng tham khảo, khấu hao, độ tin cậy heuristic và TCO; đây không phải giá giao dịch bắt buộc.

### Lời thuyết trình

Sau khi nhận phản hồi từ backend, trang chủ hiển thị giá dự đoán theo đơn vị triệu VND. Hệ thống đồng thời đưa ra khoảng tham khảo cộng trừ năm phần trăm để người dùng không hiểu kết quả như một mức giá tuyệt đối. Các thông tin bổ sung gồm giá gốc tham chiếu, tỷ lệ khấu hao, độ tin cậy và phần ước tính tổng chi phí sở hữu, hay TCO. Độ tin cậy được giới hạn trong khoảng từ 0 đến 99 phần trăm và là một chỉ báo heuristic nội bộ. Chỉ báo này kết hợp mức độ phân tán dự đoán giữa 150 cây với sai số MAE trên tập temporal test; vì vậy nó không phải xác suất bảo đảm giao dịch đúng giá. Nếu request không hợp lệ, giao diện hiển thị thông báo lỗi do backend trả về. Kết quả nên được dùng như một mức tham khảo để hỗ trợ quyết định, không phải giá mua bán bắt buộc.

### Giải thích thuật ngữ

- **Khấu hao:** phần giá trị suy giảm so với giá gốc tham chiếu.
- **TCO:** Total Cost of Ownership, tức tổng chi phí sở hữu và vận hành ước tính.
- **Heuristic:** quy tắc ước lượng thực dụng, không đồng nghĩa với xác suất thống kê đã hiệu chuẩn.
- **Khoảng tham khảo ±5%:** dải trình bày quanh giá dự đoán, không phải khoảng tin cậy thống kê chính thức.

### Câu chuyển tiếp

“Cùng một pipeline định giá còn được tái sử dụng khi người dùng muốn đặt hai chiếc xe cạnh nhau để so sánh.”

### Câu hỏi có thể gặp

Độ tin cậy 90% có nghĩa là giá thật chắc chắn nằm trong khoảng ±5% với xác suất 90% không?

### Trả lời đề xuất

Không. Độ tin cậy trên giao diện là điểm heuristic được xây dựng từ độ đồng thuận giữa các cây và MAE temporal. Khoảng ±5% cũng là dải tham khảo để trình bày kết quả, không phải khoảng tin cậy thống kê đã được hiệu chuẩn.

---

## Slide 9 — So sánh hai xe trên cùng tiêu chí

### Mục tiêu của slide

Giải thích cách trang so sánh tái sử dụng pipeline định giá cho hai bộ thông số và tổng hợp kết quả cạnh nhau.

### Ý chính

Trang so sánh không có mô hình riêng; endpoint `/compare-api/` suy luận độc lập từng xe bằng cùng hàm `do_predict()`.

### Lời thuyết trình

Chức năng so sánh được thực hiện theo ba bước. Trước hết, người dùng chọn hai bộ thông số xe. Tiếp theo, giao diện gửi POST đến `/compare-api/`; backend gọi hàm `do_predict()` hai lần, mỗi lần cho một xe. Cách xử lý độc lập bảo đảm cả hai xe đi qua cùng validation, cùng phép tạo đặc trưng và cùng mô hình định giá. Cuối cùng, hệ thống đặt hai kết quả cạnh nhau để đối chiếu giá AI, mức khấu hao và độ tin cậy. Nếu cơ sở dữ liệu có tin nội bộ hoặc dữ liệu `GiaThiTruong` gần đây phù hợp, backend bổ sung mặt bằng thị trường để người dùng có thêm ngữ cảnh. Giao diện cũng chỉ ra xe có giá trị dự đoán cao hơn và mức chênh lệch giữa hai xe.

### Giải thích thuật ngữ

- **Suy luận độc lập:** mỗi xe được tạo dự đoán riêng, không dùng thông tin của xe còn lại làm đầu vào mô hình.
- **Tái sử dụng pipeline:** nhiều chức năng gọi chung một quy trình định giá để kết quả nhất quán.
- **Mặt bằng thị trường:** dữ liệu giá tham khảo được tổng hợp từ các bản ghi phù hợp nếu hệ thống có sẵn.

### Câu chuyển tiếp

“Bên cạnh dữ liệu dạng bảng của xe, website còn xử lý một loại dữ liệu khác là nội dung đánh giá bằng tiếng Việt.”

### Câu hỏi có thể gặp

So sánh hai xe có làm thay đổi dự đoán so với khi nhập từng xe ở trang chủ không?

### Trả lời đề xuất

Không, nếu hai bộ thông số giống nhau và dữ liệu tham chiếu không thay đổi. Cả trang chủ và trang so sánh đều tái sử dụng `do_predict()`, nên mỗi xe được xử lý theo cùng pipeline; trang so sánh chỉ bổ sung bước trình bày và đối chiếu.

---

## Slide 10 — Phân tích nội dung đánh giá xe

### Mục tiêu của slide

Trình bày luồng tiếp nhận, phân loại, lưu và hiển thị một đánh giá xe bằng mô hình NLP.

### Ý chính

Nhận xét được chuyển thành vector TF-IDF character n-gram 2–5, sau đó Logistic Regression phân loại thành `tich_cuc` hoặc `tieu_cuc` và lưu kết quả trong SQLite.

### Lời thuyết trình

Biểu mẫu đánh giá cho phép người dùng chọn từ một đến năm sao và nhập nhận xét tối đa một nghìn ký tự. Trước khi lưu, backend kiểm tra người dùng đã đăng nhập và áp dụng ràng buộc mỗi tài khoản chỉ đánh giá một lần trên mỗi tin. Nội dung văn bản được chuyển thành đặc trưng bằng TF-IDF character n-gram, tức các cụm ký tự dài từ hai đến năm. Cách biểu diễn theo ký tự giúp mô hình xử lý tốt hơn một số lỗi chính tả hoặc biến thể cách viết. Vector này được đưa vào Logistic Regression để tính xác suất cảm xúc tích cực. Ngưỡng 0,5 quyết định nhãn `tich_cuc` hoặc `tieu_cuc`. Cuối cùng, số sao, nội dung, nhãn cảm xúc và điểm xác suất được lưu trong SQLite rồi hiển thị tại trang chi tiết tin xe.

### Giải thích thuật ngữ

- **NLP:** xử lý ngôn ngữ tự nhiên, ở đây là phân tích nhận xét tiếng Việt.
- **Character n-gram:** cụm gồm một số ký tự liên tiếp; mô hình đang dùng độ dài từ 2 đến 5.
- **TF-IDF:** phép đánh trọng số giúp làm nổi bật tín hiệu có khả năng phân biệt trong văn bản.
- **Logistic Regression:** bộ phân loại tuyến tính trả xác suất cho các lớp.

### Câu chuyển tiếp

“Mô hình văn bản vừa rồi tạo ra nhãn cuối; trang tiếp theo đi sâu vào các activation trung gian của mạng CNN1D–LSTM.”

### Câu hỏi có thể gặp

Điểm số từ một đến năm có được dùng làm đầu vào cho mô hình phân tích cảm xúc không?

### Trả lời đề xuất

Trong pipeline được trình bày, mô hình NLP nhận nội dung văn bản để tạo nhãn và điểm cảm xúc. Số sao được lưu cùng đánh giá để hiển thị và thống kê, nhưng không thay thế kết quả phân loại từ nhận xét.

---

## Slide 11 — Trang Mô hình AI: đọc heatmap CNN và LSTM

### Mục tiêu của slide

Hướng dẫn cách đọc heatmap activation thật của hai nhánh CNN và LSTM trên trang chỉ dành cho staff.

### Ý chính

Heatmap hiển thị phản ứng trung gian của CNN1D–LSTM tại sáu mốc vòng đời; nó không giải thích trực tiếp kết quả định giá của Extra Trees.

### Lời thuyết trình

Trang Mô hình AI chỉ dành cho tài khoản staff. Dữ liệu được tổ chức thành sáu mốc mô phỏng từ 0 đến 100 phần trăm vòng đời xe, và heatmap hiển thị activation trung gian thật của mô hình CNN1D–LSTM. Mỗi hàng tương ứng một mốc vòng đời; mỗi cột là một filter CNN ký hiệu F hoặc một memory unit LSTM ký hiệu U. Ở heatmap CNN, màu cyan càng sáng cho biết trị tuyệt đối của activation càng lớn; do lớp dùng ReLU nên giá trị hiển thị không âm. Ở heatmap LSTM, màu cam biểu diễn trạng thái ẩn dương, cyan đậm biểu diễn trạng thái âm, còn độ đậm cho biết độ lớn tương đối. Đường viền đánh dấu mốc đang được phát trong phần mô phỏng. Cần phân biệt rõ: đây là tín hiệu nội bộ của mô hình chuỗi, hữu ích để quan sát phản ứng theo vòng đời, nhưng không phải lời giải thích trực tiếp cho giá do Extra Trees dự đoán.

### Giải thích thuật ngữ

- **Heatmap:** ma trận màu biểu diễn độ lớn và, trong trường hợp LSTM, dấu của giá trị.
- **CNN filter:** bộ lọc học các mẫu cục bộ giữa những mốc gần nhau.
- **LSTM memory unit:** đơn vị trạng thái giúp lưu quan hệ theo thứ tự của chuỗi.
- **ReLU:** hàm kích hoạt đưa giá trị âm về 0.

### Câu chuyển tiếp

“Ngoài các chức năng vừa trình bày chi tiết, website còn có ba nhóm chức năng nghiệp vụ hỗ trợ sử dụng và theo dõi hệ thống.”

### Câu hỏi có thể gặp

Có thể nhìn vùng sáng nhất trên heatmap rồi kết luận đó là đặc trưng quyết định giá xe không?

### Trả lời đề xuất

Không nên kết luận như vậy. Heatmap chỉ cho thấy activation trung gian của CNN1D–LSTM trên chuỗi mô phỏng. Mô hình định giá chính là Extra Trees, nên heatmap này không phải feature importance hoặc giải thích nhân quả cho giá dự đoán của Extra Trees.

---

## Slide 12 — Các chức năng website còn lại

### Mục tiêu của slide

Tổng hợp ba nhóm chức năng bổ trợ gồm sàn xe, thống kê và lịch sử trước khi chuyển sang phần mô hình AI.

### Ý chính

Website không chỉ dự đoán mà còn quản lý tin xe, tổng hợp chỉ số và lưu tối đa 50 dự đoán gần nhất của từng tài khoản.

### Lời thuyết trình

Ba chức năng còn lại giúp hoàn thiện quy trình sử dụng website. Thứ nhất, sàn xe cho phép tìm và lọc tin, đăng bán xe và tham khảo giá AI gợi ý. SQLite lưu thông tin tin đăng, ảnh, giá rao, thông tin liên hệ và giá gợi ý; chỉ chủ sở hữu tin mới được sửa hoặc xóa. Thứ hai, trang thống kê trình bày KPI mô hình, hành vi tra cứu và các phân bố được tổng hợp từ lịch sử, đồng thời đọc chỉ số đánh giá mô hình từ các tệp metrics. Thứ ba, trang lịch sử yêu cầu đăng nhập và chỉ truy vấn dữ liệu gắn với tài khoản hiện tại. Để giao diện gọn và truy vấn có giới hạn, hệ thống hiển thị tối đa 50 dự đoán gần nhất. Ba nhóm chức năng này kết nối kết quả AI với dữ liệu nghiệp vụ và hoạt động thực tế của người dùng.

### Giải thích thuật ngữ

- **Giá AI gợi ý:** mức tham khảo do pipeline định giá tạo ra cho tin đăng.
- **KPI mô hình:** chỉ số dùng để tóm tắt chất lượng hoặc phạm vi đánh giá của mô hình.
- **Dữ liệu nghiệp vụ:** dữ liệu phục vụ hoạt động ứng dụng như tài khoản, tin đăng, đánh giá và lịch sử.

### Câu chuyển tiếp

“Sau khi đã trình bày cách người dùng tương tác với website, nhóm chuyển sang phần trọng tâm: cấu trúc và vai trò của từng mô hình AI trong hệ thống.”

### Câu hỏi có thể gặp

Vì sao lịch sử chỉ hiển thị 50 bản ghi, dữ liệu cũ hơn có bị dùng chung cho tài khoản khác không?

### Trả lời đề xuất

Giới hạn 50 áp dụng cho danh sách bản ghi gần nhất được hiển thị của tài khoản hiện tại. Truy vấn luôn lọc theo người dùng đang đăng nhập, nên lịch sử của tài khoản này không được hiển thị cho tài khoản khác.

---

## Slide 13 — Hệ thống mô hình AI

### Mục tiêu của slide

Giới thiệu AI stack ở mức tổng quan, phân biệt rõ ba bài toán, ba loại dữ liệu và chức năng website tương ứng.

### Ý chính

ValuDrive AI không sử dụng một mô hình duy nhất cho mọi chức năng. Hệ thống tổ chức theo kiến trúc multi-model, trong đó mỗi mô hình chịu trách nhiệm cho một dạng dữ liệu và một đầu ra riêng.

### Lời thuyết trình

Phần trọng tâm của hệ thống gồm ba nhóm mô hình tương ứng với ba loại bài toán. Price Regression sử dụng Extra Trees Regressor và Target Encoding để dự đoán giá từ thuộc tính xe dạng bảng; kết quả phục vụ trang chủ, so sánh và gợi ý giá trên sàn xe. Text Classification sử dụng TF-IDF character n-gram cùng Logistic Regression để phân loại nhận xét trên trang chi tiết tin. Sequence Modeling sử dụng CNN1D và LSTM trên chuỗi vòng đời mô phỏng. Cách tổ chức multi-model giúp mỗi dạng dữ liệu được xử lý bằng kiến trúc phù hợp, thay vì bắt một mô hình duy nhất xử lý đồng thời dữ liệu bảng, văn bản và chuỗi. Ba nhóm mô hình bổ sung cho nhau nhưng không thay thế vai trò của nhau.

### Giải thích thuật ngữ

- **Price Regression:** dự đoán một giá trị liên tục, trong đồ án là giá xe tham khảo.
- **Text Classification:** gán văn bản vào một trong các nhãn đã định nghĩa.
- **Sequence Modeling:** học quan hệ giữa các trạng thái được sắp xếp theo thứ tự.
- **Multi-model Architecture:** nhiều mô hình chuyên biệt cùng hoạt động trong một hệ thống.

### Câu chuyển tiếp

“Để ba nhóm mô hình nhận đúng dữ liệu, hệ thống cần một pipeline tiền xử lý riêng cho từng dạng đầu vào.”

### Câu hỏi có thể gặp

Vì sao không dùng CNN1D–LSTM làm mô hình duy nhất cho cả giá xe và nhận xét?

### Trả lời đề xuất

Dữ liệu giá là dữ liệu bảng, nhận xét là văn bản, còn CNN1D–LSTM nhận tensor tuần tự. Ba dạng dữ liệu có cấu trúc và mục tiêu khác nhau; sử dụng mô hình chuyên biệt giúp pipeline rõ ràng, dễ đánh giá và phù hợp hơn với từng bài toán.

---

## Slide 14 — Pipeline tiền xử lý dữ liệu

### Mục tiêu của slide

Trình bày ba giai đoạn chung của quá trình chuẩn bị dữ liệu mà không liệt kê chi tiết kỹ thuật thành nhiều bước nhỏ.

### Ý chính

Ba loại dữ liệu đi qua những phép biến đổi khác nhau, nhưng cách biến đổi ở lúc huấn luyện và lúc website suy luận phải hoàn toàn nhất quán.

### Lời thuyết trình

Pipeline tiền xử lý được chia thành ba giai đoạn lớn. Data Intake tiếp nhận thuộc tính xe, nhận xét người dùng và chuỗi vòng đời. Feature Pipeline kiểm tra tính hợp lệ, làm sạch, tạo đặc trưng rồi mã hóa hoặc chuẩn hóa theo từng loại dữ liệu. Model-ready Data là đầu ra đã sẵn sàng: bảng đặc trưng cho mô hình giá, vector thưa cho mô hình văn bản và tensor tuần tự cho mô hình CNN1D–LSTM. Điểm cần nhấn mạnh là mỗi nhánh có phép biến đổi riêng, nhưng toàn bộ phép biến đổi phải được tái sử dụng nhất quán giữa huấn luyện và suy luận trên website. Nếu cách mã hóa lúc vận hành khác lúc huấn luyện, ý nghĩa của đầu vào sẽ thay đổi và dự đoán không còn đáng tin cậy.

### Giải thích thuật ngữ

- **Data Intake:** tiếp nhận dữ liệu thô từ tệp hoặc người dùng.
- **Data Validation:** kiểm tra kiểu, miền giá trị và tính hợp lệ.
- **Feature Engineering:** tạo đặc trưng mới có ích cho mô hình.
- **Encoding & Scaling:** chuyển dữ liệu chữ thành số và đưa đặc trưng số về thang phù hợp.
- **Sparse Text Vector:** vector có phần lớn phần tử bằng không, thường dùng cho TF-IDF.
- **Sequential Tensor:** mảng nhiều chiều lưu các trạng thái theo thứ tự.

### Câu chuyển tiếp

“Sau khi dữ liệu dạng bảng đã sẵn sàng, pipeline đầu tiên được sử dụng để dự đoán giá xe.”

### Câu hỏi có thể gặp

Tại sao không áp dụng cùng một phép tiền xử lý cho cả ba mô hình?

### Trả lời đề xuất

Target Encoding phù hợp với biến phân loại dạng bảng, TF-IDF được thiết kế cho văn bản, còn CNN1D–LSTM yêu cầu tensor đã chuẩn hóa. Dùng chung một phép biến đổi sẽ làm mất cấu trúc đặc trưng của từng loại dữ liệu.

---

## Slide 15 — Price Regression Pipeline

### Mục tiêu của slide

Mô tả trực quan đường đi từ đặc trưng xe đến giá dự đoán và làm rõ vai trò của Target Encoding cùng Extra Trees Ensemble.

### Ý chính

Mô hình giá kết hợp mã hóa đặc trưng phân loại với ensemble learning để học quan hệ phi tuyến và phục vụ suy luận có độ trễ thấp.

### Lời thuyết trình

Price Regression Pipeline bắt đầu từ các đặc trưng xe như hãng, dòng, năm sản xuất và quãng đường. Target Encoding chuyển đặc trưng phân loại thành giá trị số có liên hệ với mục tiêu dự đoán mà không tạo thứ tự giả giữa các nhãn. Extra Trees là một mô hình ensemble gồm nhiều cây quyết định ngẫu nhiên hóa; kết quả cuối được tổng hợp từ các cây để học quan hệ phi tuyến và giảm dao động. Pipeline dự đoán tỷ lệ giá trị còn lại rồi quy đổi thành giá theo triệu đồng. Đây là mô hình định giá chính của website vì phù hợp với dữ liệu bảng chứa cả biến chữ và biến số, đồng thời có tốc độ suy luận đủ nhanh cho trang chủ, so sánh hai xe và gợi ý giá tin đăng.

### Giải thích thuật ngữ

- **Target Encoding:** mã hóa mỗi nhóm phân loại bằng thống kê liên quan đến biến mục tiêu.
- **Ensemble Learning:** tổng hợp nhiều mô hình thành một kết quả chung.
- **Randomized Decision Trees:** cây quyết định có ngưỡng chia được ngẫu nhiên hóa để tăng tính đa dạng.
- **Non-linear Regression:** học quan hệ không bị giới hạn ở một đường tuyến tính.
- **Low-latency Inference:** trả dự đoán trong thời gian ngắn khi website nhận yêu cầu.

### Câu chuyển tiếp

“Mô hình tiếp theo không xử lý thuộc tính xe mà chuyển một nhận xét tiếng Việt thành nhãn cảm xúc.”

### Câu hỏi có thể gặp

Target Encoding có tạo ra nguy cơ rò rỉ thông tin từ biến mục tiêu không?

### Trả lời đề xuất

Có nguy cơ nếu mã hóa toàn bộ dữ liệu trước khi chia tập. Trong đồ án, encoder được đặt trong pipeline học máy và được fit trên phần dữ liệu huấn luyện, nhờ đó hạn chế việc mẫu kiểm tra ảnh hưởng đến phép mã hóa.

### Nguồn số liệu và kiến trúc

`predictor/train_extra_trees.py`, `predictor/model_metrics.json` và artifact `predictor/car_extra_trees.pkl`.

---

## Slide 16 — Text Classification Pipeline

### Mục tiêu của slide

Minh họa trực quan một nhận xét đi qua character n-gram, TF-IDF, bộ phân loại tuyến tính và trở thành nhãn cảm xúc.

### Ý chính

Mô hình sử dụng đặc trưng ký tự và vector thưa để phân loại nhận xét tiếng Việt trong phạm vi tập dữ liệu demo.

### Lời thuyết trình

Text Classification Pipeline minh họa một nhận xét đi qua bốn lớp xử lý. Character n-gram tạo đặc trưng từ các cụm ký tự ngắn, nhờ đó mô hình bền hơn trước lỗi chính tả và biến thể cách viết. TF-IDF Weighting chuyển các cụm ký tự thành vector thưa, tăng trọng số tín hiệu có khả năng phân biệt và giảm trọng số tín hiệu quá phổ biến. Logistic Regression là bộ phân loại tuyến tính trả xác suất cho hai nhãn cảm xúc. Trên tập holdout gồm hai mươi nhận xét tiếng Việt, độ chính xác đạt bảy mươi lăm phần trăm. Đây là kết quả thử nghiệm trong phạm vi tập dữ liệu nhỏ, vì vậy mô hình phù hợp để minh họa chức năng phân loại đánh giá nhưng chưa đại diện cho mọi cách diễn đạt của người dùng thực tế.

### Giải thích thuật ngữ

- **Character n-gram:** chuỗi con gồm một số ký tự liên tiếp.
- **TF-IDF Weighting:** đánh trọng số cao cho tín hiệu phân biệt và thấp cho tín hiệu quá phổ biến.
- **Sparse Vector:** biểu diễn số có phần lớn giá trị bằng không.
- **Linear Classifier:** phân lớp dựa trên tổ hợp tuyến tính của đặc trưng.
- **Sentiment Label:** nhãn thể hiện sắc thái tích cực hoặc tiêu cực.

### Câu chuyển tiếp

“Từ dữ liệu văn bản, phần tiếp theo chuyển sang kiến trúc học sâu dành cho chuỗi vòng đời xe.”

### Câu hỏi có thể gặp

Vì sao thuật toán tên Logistic Regression nhưng lại dùng cho phân loại?

### Trả lời đề xuất

Thuật toán mô hình hóa xác suất của lớp bằng hàm logistic. Trong đồ án, đầu ra được dùng để chọn giữa hai nhãn cảm xúc, nên đây là bài toán phân loại nhị phân chứ không dự đoán một giá trị liên tục.

### Nguồn số liệu

Accuracy 75% và 20 mẫu holdout được đọc từ `predictor/sentiment_metrics.json`; cấu hình pipeline nằm trong `predictor/train_sentiment.py`.

---

## Slide 17 — CNN1D–LSTM Sequence Model

### Mục tiêu của slide

Trình bày đúng model graph đã xác minh từ source code, gồm ba nhánh song song trước bước Concatenate.

### Ý chính

CNN1D trích xuất mẫu cục bộ, LSTM mô hình hóa phụ thuộc theo thứ tự, còn skip connection giữ trạng thái xe gần nhất; ba vector được hợp nhất trước đầu ra.

### Lời thuyết trình

Source code xác nhận đây là kiến trúc song song. Tensor vòng đời gồm sáu trạng thái, mỗi trạng thái có mười bốn đặc trưng. Nhánh CNN1D nhận tensor đã bổ sung nhiễu trong lúc huấn luyện, trích xuất mẫu cục bộ rồi tổng hợp feature maps. Nhánh LSTM đọc cùng tensor để mô hình hóa phụ thuộc theo thứ tự. Một skip connection lấy trạng thái xe gần nhất từ đầu vào sạch. Ba vector được Concatenate trước các lớp suy luận và đầu ra tỷ lệ giá. Activation Map ở cuối slide là ảnh runtime thật từ trang quản trị; nó minh họa phản ứng trung gian của mô hình chuỗi, không phải bằng chứng giải thích trực tiếp kết quả Extra Trees. Vì vậy slide chỉ mô tả đúng chức năng được source code xác nhận.

### Giải thích thuật ngữ

- **Local Pattern Extraction:** phát hiện mẫu ngắn giữa những bước gần nhau bằng CNN1D.
- **Temporal Dependency Modeling:** ghi nhớ quan hệ theo thứ tự của toàn chuỗi bằng LSTM.
- **Skip Connection:** đưa trực tiếp một phần đầu vào đến bước hợp nhất.
- **Concatenate:** ghép các vector đặc trưng theo chiều cuối.
- **Sequence-level Prediction:** tạo một đầu ra chung cho toàn chuỗi.
- **Activation Map:** bản đồ cường độ phản ứng của các đơn vị trung gian.

### Câu chuyển tiếp

“Sau khi mô hình được huấn luyện và đánh giá, các artifact cần được đưa vào quy trình phục vụ website.”

### Câu hỏi có thể gặp

CNN1D và LSTM trong source code chạy tuần tự hay song song?

### Trả lời đề xuất

Chúng chạy song song trên cùng tensor đã bổ sung nhiễu. Nhánh CNN1D, nhánh LSTM và vector trạng thái gần nhất được ghép bằng Concatenate, sau đó mới đi qua các lớp suy luận để tạo đầu ra.

### Nguồn kiến trúc

`predictor/train_model.py` phần xây dựng model, `predictor/neural_features.py`, `predictor/views.py` phần model visualization và ảnh runtime `presentation_assets_updated/mohinhAI.png`.

---

## Slide 18 — Model Lifecycle

### Mục tiêu của slide

Phân biệt rõ Offline Training và Online Inference, đồng thời giải thích vai trò của model artifacts trong triển khai.

### Ý chính

Mô hình được huấn luyện một lần trước khi triển khai; website chỉ nạp artifact và thực hiện suy luận cho nhiều yêu cầu.

### Lời thuyết trình

Model Lifecycle tách rõ hai giai đoạn. Offline Training diễn ra trước khi triển khai, gồm chuẩn bị dữ liệu, huấn luyện, đánh giá và lưu model artifacts. Artifacts bao gồm mô hình cùng các bộ tiền xử lý cần thiết. Online Inference bắt đầu khi người dùng nhập thông tin trên website; hệ thống áp dụng lại phép biến đổi, gọi model serving và trả prediction response. Website không huấn luyện lại mô hình cho từng request, vì việc đó vừa chậm vừa tạo kết quả không ổn định. Thông điệp “Train once — Serve many requests” tóm tắt cách hệ thống đạt độ trễ thấp trong kiến trúc client–server. Việc lưu cả mô hình lẫn preprocessor còn bảo đảm dữ liệu runtime có cùng ý nghĩa với dữ liệu huấn luyện.

### Giải thích thuật ngữ

- **Offline Training:** huấn luyện tách khỏi luồng yêu cầu người dùng.
- **Model Artifact:** tệp lưu mô hình hoặc bộ tiền xử lý đã học.
- **Online Inference:** tạo dự đoán khi hệ thống đang phục vụ.
- **Model Serving:** lớp ứng dụng nạp mô hình và cung cấp kết quả.
- **Prediction Response:** dữ liệu dự đoán trả về phía giao diện.

### Câu chuyển tiếp

“Hiệu quả của các pipeline được tổng hợp trên dashboard đánh giá ở slide tiếp theo.”

### Câu hỏi có thể gặp

Vì sao website không huấn luyện lại mô hình sau mỗi yêu cầu?

### Trả lời đề xuất

Huấn luyện cần nhiều thời gian và tài nguyên, trong khi suy luận chỉ cần artifact đã học. Tách hai giai đoạn giúp phản hồi nhanh, tái lập kết quả và kiểm soát phiên bản mô hình.

---

## Slide 19 — Model Performance

### Mục tiêu của slide

Trình bày các chỉ số đã được xác minh, làm rõ tập đánh giá của từng mô hình và nêu giới hạn bằng các nhãn ngắn.

### Ý chính

Các chỉ số chỉ có ý nghĩa khi gắn với đúng cách chia dữ liệu; không so sánh trực tiếp temporal test với random test.

### Lời thuyết trình

Dashboard sử dụng đúng số liệu đã lưu trong các tệp đánh giá. Mô hình giá được báo cáo theo temporal test gồm 4.173 xe của năm 2026, với MAE 46,21 triệu đồng và R² 98,85%. Mô hình văn bản đạt Accuracy 75% trên 20 nhận xét holdout. Sequence Model có tập random test riêng gồm 1.710 mẫu, MAE 24,85 triệu và R² 99,65%, nên không so sánh trực tiếp với temporal test của Extra Trees. Ba nhãn cuối nhắc lại rủi ro sai lệch dữ liệu, thiếu thông tin tình trạng thực và khả năng tổng quát hóa. Đặc biệt, toàn bộ nhãn giá trong dataset hiện tại là giá ước lượng, vì vậy kết quả cần được xem là bằng chứng kỹ thuật trong phạm vi dữ liệu đồ án.

### Giải thích thuật ngữ

- **MAE:** sai lệch tuyệt đối trung bình giữa dự đoán và nhãn giá.
- **R² Score:** mức độ mô hình giải thích biến thiên của dữ liệu trong tập đánh giá.
- **Accuracy:** tỷ lệ mẫu văn bản được phân loại đúng.
- **Temporal Test:** huấn luyện trên giai đoạn trước và kiểm tra trên thời điểm mới hơn.
- **Generalization Risk:** nguy cơ chất lượng giảm trên dữ liệu khác phân bố huấn luyện.

### Câu chuyển tiếp

“Từ kiến trúc và kết quả đánh giá, nhóm tổng kết ba đóng góp chính của đồ án.”

### Câu hỏi có thể gặp

Vì sao R² cao nhưng MAE vẫn hơn 46 triệu đồng?

### Trả lời đề xuất

R² đo khả năng giải thích biến thiên tương đối của toàn bộ dải giá, còn MAE đo sai lệch tuyệt đối bằng tiền. Dataset có nhiều phân khúc giá rất rộng nên R² có thể cao trong khi sai lệch tiền tệ vẫn đáng kể.

### Nguồn số liệu

- Price Regression: `predictor/model_metrics.json`, mục temporal evaluation.
- Text Classification: `predictor/sentiment_metrics.json`.
- Sequence Model: `predictor/neural_model_metrics.json`.

---

## Slide 20 — Kết quả đạt được

### Mục tiêu của slide

Khép lại bài thuyết trình bằng ba đóng góp cấp hệ thống và mời hội đồng trao đổi.

### Ý chính

Đồ án tích hợp nhiều mô hình vào website, phân công đúng bài toán và phục vụ dự đoán trực tiếp theo kiến trúc client–server.

### Lời thuyết trình

Đồ án đạt ba kết quả chính. Thứ nhất, Integrated AI Pipeline kết nối giao diện, hệ thống xử lý, cơ sở dữ liệu và mô hình thành một sản phẩm thống nhất. Thứ hai, Multi-model Architecture phân công đúng mô hình cho hồi quy giá, phân loại văn bản và xử lý chuỗi. Thứ ba, Real-time Inference cho phép người dùng nhận kết quả trực tiếp trên website mà không phải chờ huấn luyện lại. Những kết quả này chứng minh mô hình đã được tích hợp vào quy trình sử dụng thực tế thay vì chỉ dừng ở notebook hoặc script thử nghiệm. Hướng phát triển tiếp theo là bổ sung giao dịch thật, dữ liệu tình trạng kỹ thuật và cơ chế giám sát chất lượng theo thời gian. Nhóm xin cảm ơn thầy cô và các bạn đã lắng nghe.

### Giải thích thuật ngữ

- **Integrated AI Pipeline:** chuỗi xử lý thống nhất từ đầu vào đến kết quả AI.
- **Multi-model Architecture:** nhiều mô hình chuyên biệt cùng phục vụ một sản phẩm.
- **Real-time Inference:** trả kết quả trong thời gian tương tác của người dùng.
- **Client–Server Architecture:** giao diện gửi yêu cầu, máy chủ xử lý và trả phản hồi.

### Câu chuyển tiếp

“Phần trình bày của nhóm đến đây là kết thúc. Nhóm xin mời thầy cô đặt câu hỏi.”

### Câu hỏi có thể gặp

Nếu tiếp tục phát triển, nhóm ưu tiên cải tiến thành phần nào trước?

### Trả lời đề xuất

Ưu tiên cao nhất là dữ liệu giao dịch thực có mốc thời gian và tình trạng kỹ thuật. Dữ liệu tốt hơn giúp đánh giá temporal đáng tin cậy, giảm dataset bias và tạo nền tảng cho việc giải thích mô hình.
