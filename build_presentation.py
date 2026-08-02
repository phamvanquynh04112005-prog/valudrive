from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "presentation_assets"
OUTPUT = ROOT / "Du_Doan_Gia_Xe_O_To_Cu_Tich_Hop_AI.pptx"
DATASET = ROOT / "predictor" / "cars_dataset.csv"
METRICS_PATH = ROOT / "predictor" / "model_metrics.json"
NEURAL_METRICS_PATH = ROOT / "predictor" / "neural_model_metrics.json"
MODEL_PATH = ROOT / "predictor" / "car_extra_trees.pkl"

ASSETS.mkdir(exist_ok=True)

NAVY = "0B1739"
NAVY_2 = "12224A"
BLUE = "2457E6"
BLUE_2 = "4C7BFF"
CYAN = "22C7D6"
GREEN = "10B981"
ORANGE = "F59E0B"
RED = "EF4444"
WHITE = "FFFFFF"
OFF_WHITE = "F6F8FC"
LIGHT_BLUE = "EAF0FF"
LIGHT_CYAN = "E6FAFC"
LIGHT_GREEN = "E9FBF4"
LIGHT_ORANGE = "FFF6E4"
TEXT = "172033"
MUTED = "667085"
BORDER = "DDE3ED"

FONT_REG = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/arialbd.ttf")


def rgb(value: str) -> RGBColor:
    value = value.lstrip("#")
    return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def pil_font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REG
    return ImageFont.truetype(str(path), size=size)


def round_rect(draw, xy, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def center_text(draw, xy, text, font, fill, spacing=8):
    box = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = xy[0] + (xy[2] - xy[0] - w) / 2
    y = xy[1] + (xy[3] - xy[1] - h) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=spacing, align="center")


def arrow(draw, start, end, color="#2457E6", width=9):
    draw.line([start, end], fill=color, width=width)
    x, y = end
    draw.polygon([(x, y), (x - 24, y - 16), (x - 24, y + 16)], fill=color)


def make_cover_image():
    source = Image.open(ASSETS / "thongtin_xedangban.png").convert("RGB")
    w, h = source.size
    car = source.crop((int(w * 0.20), int(h * 0.07), int(w * 0.61), int(h * 0.45)))
    car = ImageOps.fit(car, (1250, 1080), method=Image.Resampling.LANCZOS, centering=(0.50, 0.52))
    canvas = Image.new("RGB", (1920, 1080), "#08142F")
    canvas.paste(car, (670, 0))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    px = overlay.load()
    for x in range(1920):
        alpha = int(245 * max(0.0, min(1.0, (1300 - x) / 820)))
        for y in range(1080):
            px[x, y] = (8, 20, 47, alpha)
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay)
    blue = Image.new("RGBA", canvas.size, (36, 87, 230, 38))
    canvas = Image.alpha_composite(canvas, blue)
    canvas.convert("RGB").save(ASSETS / "cover_car.png", quality=94)


def make_flow_image(path: Path, title: str, nodes: list[tuple[str, str]], subtitle: str = ""):
    canvas = Image.new("RGB", (2400, 900), "#F8FAFD")
    draw = ImageDraw.Draw(canvas)
    draw.text((110, 70), title, font=pil_font(52, True), fill="#172033")
    if subtitle:
        draw.text((112, 138), subtitle, font=pil_font(27), fill="#667085")
    count = len(nodes)
    left, right, gap = 100, 2300, 36
    box_w = int((right - left - gap * (count - 1)) / count)
    y1, y2 = 300, 660
    colors = ["#EAF0FF", "#E6FAFC", "#FFF6E4", "#E9FBF4", "#EAF0FF", "#F3EEFF", "#E9FBF4"]
    accents = ["#2457E6", "#0891B2", "#F59E0B", "#10B981", "#4C7BFF", "#7C3AED", "#10B981"]
    for idx, (header, body) in enumerate(nodes):
        x1 = left + idx * (box_w + gap)
        x2 = x1 + box_w
        round_rect(draw, (x1, y1, x2, y2), 34, colors[idx % len(colors)], "#DDE3ED", 3)
        round_rect(draw, (x1 + 28, y1 + 30, x1 + 100, y1 + 102), 20, accents[idx % len(accents)])
        center_text(draw, (x1 + 28, y1 + 30, x1 + 100, y1 + 102), str(idx + 1), pil_font(30, True), "white")
        draw.multiline_text((x1 + 28, y1 + 138), header, font=pil_font(30, True), fill="#172033", spacing=5)
        draw.multiline_text((x1 + 28, y1 + 230), body, font=pil_font(22), fill="#667085", spacing=8)
        if idx < count - 1:
            arrow(draw, (x2 + 5, (y1 + y2) // 2), (x2 + gap - 8, (y1 + y2) // 2), "#9FB4F4", 7)
    canvas.save(path)


def make_architecture():
    canvas = Image.new("RGB", (2400, 1150), "#F7F9FD")
    draw = ImageDraw.Draw(canvas)
    draw.text((100, 65), "Kiến trúc tổng thể ValuDrive AI", font=pil_font(54, True), fill="#172033")
    draw.text((102, 135), "Luồng phục vụ dự đoán, dữ liệu nghiệp vụ và phòng trực quan hóa", font=pil_font(27), fill="#667085")

    boxes = [
        (100, 285, 470, 510, "TRÌNH DUYỆT", "Django template\nHTML • CSS • JavaScript", "#EAF0FF", "#2457E6"),
        (600, 285, 1030, 510, "DJANGO SERVER", "URLs • Views • Validation\nAuthentication • JSON API", "#E6FAFC", "#0891B2"),
        (1160, 285, 1585, 510, "PIPELINE ĐỊNH GIÁ", "TargetEncoder\nExtra Trees • 150 cây", "#E9FBF4", "#10B981"),
        (1715, 285, 2290, 510, "KẾT QUẢ", "Giá dự đoán • ±5%\nKhấu hao • Độ tin cậy", "#FFF6E4", "#F59E0B"),
    ]
    for x1, y1, x2, y2, head, body, fill, accent in boxes:
        round_rect(draw, (x1, y1, x2, y2), 32, fill, "#DDE3ED", 3)
        draw.rectangle((x1, y1, x2, y1 + 18), fill=accent)
        draw.text((x1 + 28, y1 + 54), head, font=pil_font(31, True), fill="#172033")
        draw.multiline_text((x1 + 28, y1 + 112), body, font=pil_font(24), fill="#667085", spacing=10)
    arrow(draw, (475, 397), (585, 397), "#9FB4F4", 8)
    arrow(draw, (1035, 397), (1145, 397), "#9FB4F4", 8)
    arrow(draw, (1590, 397), (1700, 397), "#9FB4F4", 8)

    lower = [
        (220, 720, 820, 980, "SQLite", "Lịch sử dự đoán\nTin đăng • Đánh giá • Giá thị trường", "#F2F4F7", "#667085"),
        (900, 720, 1500, 980, "Artifact triển khai", "car_extra_trees.pkl\nmodel_metrics.json", "#EAF0FF", "#2457E6"),
        (1580, 720, 2180, 980, "Phòng mô hình (ADMIN)", "CNN 1D + LSTM\nActivation thật qua endpoint riêng", "#F3EEFF", "#7C3AED"),
    ]
    for x1, y1, x2, y2, head, body, fill, accent in lower:
        round_rect(draw, (x1, y1, x2, y2), 32, fill, "#DDE3ED", 3)
        draw.text((x1 + 30, y1 + 50), head, font=pil_font(31, True), fill=accent)
        draw.multiline_text((x1 + 30, y1 + 118), body, font=pil_font(24), fill="#667085", spacing=10)
    draw.line((810, 720, 810, 600, 810, 600, 810, 510), fill="#B5C2D8", width=7)
    draw.line((1200, 720, 1200, 510), fill="#B5C2D8", width=7)
    draw.line((1880, 720, 1880, 600, 1370, 600, 1370, 510), fill="#B5C2D8", width=7)
    canvas.save(ASSETS / "system_architecture.png")


def make_cnn_lstm_architecture():
    make_flow_image(
        ASSETS / "cnn_lstm_architecture.png",
        "CNN 1D + LSTM trong project",
        [
            ("CHUỖI 6 × 14", "6 mốc vòng đời\n13 thuộc tính + tiến độ"),
            ("CNN 1D", "Conv1D 64 → 32\nGlobal Average Pooling"),
            ("LSTM", "48 memory units\nTrạng thái cuối"),
            ("HỢP NHẤT", "32 + 48 + 14\nVector 94 chiều"),
            ("DENSE", "64 → Dropout\n→ 32 → 1"),
            ("ĐẦU RA", "Tỷ lệ giá trị còn lại\n× giá gốc"),
        ],
        "Mô hình có thật; dùng cho trực quan hóa activation và làm phương án dự phòng",
    )


def make_dataset_chart(df: pd.DataFrame):
    canvas = Image.new("RGB", (2100, 1050), "#F8FAFD")
    draw = ImageDraw.Draw(canvas)
    draw.text((90, 55), "Cấu trúc và phân bố dataset", font=pil_font(50, True), fill="#172033")
    draw.text((92, 120), "Số liệu đọc trực tiếp từ predictor/cars_dataset.csv", font=pil_font(25), fill="#667085")

    top = df["hang_xe"].value_counts().head(8)
    max_count = int(top.max())
    draw.text((100, 215), "8 hãng có nhiều bản ghi nhất", font=pil_font(29, True), fill="#172033")
    for idx, (name, value) in enumerate(top.items()):
        y = 285 + idx * 78
        draw.text((100, y + 6), str(name), font=pil_font(23, True), fill="#172033")
        x1, x2 = 355, 1040
        round_rect(draw, (x1, y, x2, y + 42), 18, "#E8EDF5")
        fill_x = x1 + int((x2 - x1) * value / max_count)
        round_rect(draw, (x1, y, fill_x, y + 42), 18, "#2457E6")
        draw.text((x2 + 20, y + 5), f"{value:,}", font=pil_font(23, True), fill="#2457E6")

    fuel = df["nhien_lieu"].value_counts()
    draw.text((1190, 215), "Phân bố nhiên liệu", font=pil_font(29, True), fill="#172033")
    colors = ["#2457E6", "#F59E0B", "#10B981", "#7C3AED"]
    total = len(df)
    for idx, (name, value) in enumerate(fuel.items()):
        y = 310 + idx * 142
        round_rect(draw, (1190, y, 1960, y + 102), 25, "#FFFFFF", "#DDE3ED", 3)
        round_rect(draw, (1215, y + 25, 1270, y + 80), 16, colors[idx % len(colors)])
        draw.text((1300, y + 18), str(name), font=pil_font(27, True), fill="#172033")
        pct = value / total * 100
        draw.text((1300, y + 57), f"{value:,} bản ghi  •  {pct:.1f}%", font=pil_font(22), fill="#667085")
    canvas.save(ASSETS / "dataset_profile.png")


def make_feature_importance():
    pipeline = joblib.load(MODEL_PATH)
    names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    values = list(pipeline.named_steps["regressor"].feature_importances_)
    items = sorted(zip(names, values), key=lambda item: item[1], reverse=True)[:9]
    labels = {
        "nam_san_xuat": "Năm sản xuất",
        "tuoi_xe": "Tuổi xe",
        "tinh_trang": "Tình trạng",
        "ten_xe": "Dòng xe",
        "hang_xe": "Hãng xe",
        "km_da_di": "Số km đã đi",
        "gia_goc_trieu_vnd": "Giá gốc tham chiếu",
        "xuat_xu": "Xuất xứ",
        "so_chu_so_huu": "Số chủ sở hữu",
    }
    canvas = Image.new("RGB", (2000, 1000), "#F8FAFD")
    draw = ImageDraw.Draw(canvas)
    draw.text((90, 55), "Độ quan trọng đặc trưng của Extra Trees", font=pil_font(49, True), fill="#172033")
    draw.text((92, 120), "Feature importance lấy trực tiếp từ car_extra_trees.pkl", font=pil_font(25), fill="#667085")
    max_value = items[0][1]
    for idx, (name, value) in enumerate(items):
        y = 220 + idx * 78
        label = labels.get(name, name)
        draw.text((100, y + 5), label, font=pil_font(24, True), fill="#172033")
        x1, x2 = 500, 1780
        round_rect(draw, (x1, y, x2, y + 42), 17, "#E8EDF5")
        fill_x = x1 + int((x2 - x1) * value / max_value)
        color = "#2457E6" if idx < 3 else "#22C7D6"
        round_rect(draw, (x1, y, fill_x, y + 42), 17, color)
        draw.text((x2 + 24, y + 5), f"{value * 100:.1f}%", font=pil_font(23, True), fill=color)
    canvas.save(ASSETS / "feature_importance.png")


def make_evaluation_chart(metrics: dict):
    reports = metrics["evaluations"]
    order = [("random", "Ngẫu nhiên"), ("temporal", "Theo thời gian"), ("unseen_make_model", "Hãng–dòng chưa gặp")]
    canvas = Image.new("RGB", (2100, 1000), "#F8FAFD")
    draw = ImageDraw.Draw(canvas)
    draw.text((90, 55), "Kết quả đánh giá trên ba kịch bản", font=pil_font(49, True), fill="#172033")
    draw.text((92, 120), "MAE và RMSE: triệu VNĐ • R² và MAPE: %", font=pil_font(25), fill="#667085")
    max_rmse = max(reports[key]["overall"]["rmse"] for key, _ in order)
    for idx, (key, label) in enumerate(order):
        x1 = 110 + idx * 660
        y1 = 245
        round_rect(draw, (x1, y1, x1 + 590, 850), 30, "#FFFFFF", "#DDE3ED", 3)
        draw.text((x1 + 35, y1 + 35), label, font=pil_font(30, True), fill="#172033")
        o = reports[key]["overall"]
        draw.text((x1 + 35, y1 + 90), f"{o['samples']:,} mẫu test", font=pil_font(22), fill="#667085")
        for j, (metric, color) in enumerate([("mae", "#2457E6"), ("rmse", "#F59E0B")]):
            value = float(o[metric])
            y = y1 + 180 + j * 125
            draw.text((x1 + 35, y), metric.upper(), font=pil_font(22, True), fill="#172033")
            round_rect(draw, (x1 + 135, y, x1 + 525, y + 42), 18, "#E8EDF5")
            width = int(390 * value / max_rmse)
            round_rect(draw, (x1 + 135, y, x1 + 135 + max(width, 12), y + 42), 18, color)
            draw.text((x1 + 135, y + 55), f"{value:.2f}", font=pil_font(24, True), fill=color)
        round_rect(draw, (x1 + 35, y1 + 470, x1 + 270, y1 + 555), 20, "#E9FBF4")
        draw.text((x1 + 55, y1 + 487), f"R²  {float(o['r2']):.2f}%", font=pil_font(25, True), fill="#07865D")
        round_rect(draw, (x1 + 300, y1 + 470, x1 + 555, y1 + 555), 20, "#FFF6E4")
        draw.text((x1 + 320, y1 + 487), f"MAPE  {float(o['mape']):.2f}%", font=pil_font(24, True), fill="#B76E00")
    canvas.save(ASSETS / "evaluation_comparison.png")


def create_assets(df, metrics):
    make_cover_image()
    make_architecture()
    make_flow_image(
        ASSETS / "ai_role_flow.png",
        "Vai trò của mô hình AI trong hệ thống",
        [
            ("ĐẦU VÀO", "10 trường người dùng\n+ giá gốc tham chiếu"),
            ("ĐẶC TRƯNG", "Tuổi xe\nKm trung bình/năm"),
            ("MÃ HÓA", "TargetEncoder cho\n7 trường phân loại"),
            ("EXTRA TREES", "150 cây học quan hệ\nphi tuyến"),
            ("TỶ LỆ", "Giá bán / giá gốc\ngiới hạn 5–120%"),
            ("KẾT QUẢ", "Giá • ±5% • khấu hao\nđộ tin cậy"),
        ],
        "Mô hình dự đoán tỷ lệ giá trị còn lại rồi nhân với giá gốc tham chiếu",
    )
    make_flow_image(
        ASSETS / "preprocessing_pipeline.png",
        "Quy trình tiền xử lý dữ liệu",
        [
            ("ĐỌC CSV", "UTF-8-SIG\n13 cột nguồn"),
            ("KIỂM TRA", "Thiếu • giá ≤ 0\nkm < 0 • chủ < 1"),
            ("LÀM SẠCH", "Loại trùng\nloại năm tương lai"),
            ("TẠO BIẾN", "Tuổi xe\nKm/năm • nhóm xe"),
            ("MÃ HÓA", "TargetEncoder 5-fold\nNumeric passthrough"),
            ("CHIA TẬP", "Ngẫu nhiên • thời gian\nhãng–dòng chưa gặp"),
        ],
        "Pipeline dùng chung các quy tắc kiểm tra trước khi huấn luyện",
    )
    make_cnn_lstm_architecture()
    make_flow_image(
        ASSETS / "training_pipeline.png",
        "Quy trình huấn luyện và triển khai",
        [
            ("DATASET", "16.845 bản ghi\nđã kiểm tra"),
            ("TIỀN XỬ LÝ", "13 đặc trưng\nTargetEncoder"),
            ("ĐÁNH GIÁ", "3 cách chia tập\nMAE • MAPE • RMSE • R²"),
            ("HUẤN LUYỆN", "Extra Trees\n150 cây"),
            ("LƯU", "car_extra_trees.pkl\nmodel_metrics.json"),
            ("TÍCH HỢP", "Django do_predict()\nAPI và giao diện"),
        ],
        "Model triển khai cuối cùng được fit lại trên toàn bộ dữ liệu hợp lệ",
    )
    make_flow_image(
        ASSETS / "user_prediction_flow.png",
        "Quy trình người dùng nhận giá dự đoán",
        [
            ("NHẬP XE", "Hãng • dòng • năm\nkm • tình trạng..."),
            ("XÁC THỰC", "Kiểm tra năm\n0 ≤ km ≤ 1.000.000"),
            ("BIẾN ĐỔI", "Thêm tuổi xe\nkm trung bình/năm"),
            ("SUY LUẬN", "TargetEncoder\nExtra Trees"),
            ("HIỂN THỊ", "Giá • khoảng ±5%\nkhấu hao • tin cậy"),
        ],
        "Kết quả được lưu vào lịch sử khi có tài khoản",
    )
    make_dataset_chart(df)
    make_feature_importance()
    make_evaluation_chart(metrics)


prs = Presentation()
prs.slide_width = Inches(13.333333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def set_background(slide, color: str):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def add_rect(slide, x, y, w, h, fill, line=None, radius=True, transparency=0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.fill.transparency = transparency
    shape.line.color.rgb = rgb(line or fill)
    if radius and hasattr(shape, "adjustments"):
        try:
            shape.adjustments[0] = 0.12
        except Exception:
            pass
    return shape


def add_text(slide, x, y, w, h, text, size=20, color=TEXT, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font="Arial",
             margin=0.04, line_spacing=1.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.line_spacing = line_spacing
    for run in p.runs:
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return box


def add_rich_lines(slide, x, y, w, h, lines, size=18, color=TEXT, bullet=True,
                   spacing=6, leading=1.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(lines):
        if isinstance(item, tuple):
            head, body = item
            text = f"{'• ' if bullet else ''}{head}: {body}"
        else:
            text = f"{'• ' if bullet else ''}{item}"
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = text
        p.space_after = Pt(spacing)
        p.line_spacing = leading
        for run in p.runs:
            run.font.name = "Arial"
            run.font.size = Pt(size)
            run.font.color.rgb = rgb(color)
    return box


def add_picture_cover(slide, path: Path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    img_ratio = iw / ih
    box_ratio = w / h
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if img_ratio > box_ratio:
        visible = box_ratio / img_ratio
        crop = (1 - visible) / 2
        pic.crop_left = crop
        pic.crop_right = crop
    else:
        visible = img_ratio / box_ratio
        crop = (1 - visible) / 2
        pic.crop_top = crop
        pic.crop_bottom = crop
    return pic


def add_picture_contain(slide, path: Path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    ratio = min(w / iw, h / ih)
    pw, ph = iw * ratio, ih * ratio
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def add_footer(slide, number: int, source: str = "", dark=False):
    color = "AFC0E8" if dark else "7B879D"
    add_text(slide, 0.48, 7.14, 10.8, 0.22, source, 8.5, color, False, margin=0)
    add_text(slide, 12.15, 7.02, 0.65, 0.28, f"{number:02d}", 11, WHITE if dark else BLUE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, margin=0)
    add_rect(slide, 12.15, 7.32, 0.65, 0.03, BLUE, BLUE, False)


def add_slide_title(slide, section, title, dark=False, subtitle=None):
    label_color = CYAN if dark else BLUE
    add_text(slide, 0.62, 0.30, 4.0, 0.24, section.upper(), 10.5, label_color, True, margin=0)
    add_text(slide, 0.60, 0.56, 12.0, 0.55, title, 30, WHITE if dark else TEXT, True, margin=0)
    if subtitle:
        add_text(slide, 0.62, 1.14, 11.8, 0.35, subtitle, 14, "B7C6E7" if dark else MUTED, False, margin=0)


def add_note(slide, note):
    try:
        slide.notes_slide.notes_text_frame.text = note
    except Exception:
        pass


def new_slide(number, section, title, source="", dark=False, subtitle=None):
    slide = prs.slides.add_slide(BLANK)
    set_background(slide, NAVY if dark else OFF_WHITE)
    add_slide_title(slide, section, title, dark, subtitle)
    add_footer(slide, number, source, dark)
    return slide


def card(slide, x, y, w, h, title, body, accent=BLUE, fill=WHITE, title_size=19, body_size=15):
    add_rect(slide, x, y, w, h, fill, BORDER, True)
    add_rect(slide, x, y, 0.07, h, accent, accent, False)
    add_text(slide, x + 0.22, y + 0.18, w - 0.38, 0.35, title, title_size, TEXT, True, margin=0)
    add_text(slide, x + 0.22, y + 0.62, w - 0.38, h - 0.78, body, body_size, MUTED, False, margin=0, line_spacing=1.05)


def image_card(slide, path, x, y, w, h, title, caption="", contain=False):
    add_rect(slide, x, y, w, h, WHITE, BORDER, True)
    px, py, pw, ph = x + 0.08, y + 0.08, w - 0.16, h - 0.92
    if contain:
        add_picture_contain(slide, path, px, py, pw, ph)
    else:
        add_picture_cover(slide, path, px, py, pw, ph)
    add_text(slide, x + 0.16, y + h - 0.72, w - 0.32, 0.28, title, 16.5, TEXT, True, margin=0)
    if caption:
        add_text(slide, x + 0.16, y + h - 0.38, w - 0.32, 0.22, caption, 10.5, MUTED, False, margin=0)


def stat_card(slide, x, y, w, h, value, label, accent=BLUE, note=""):
    add_rect(slide, x, y, w, h, WHITE, BORDER, True)
    add_text(slide, x + 0.22, y + 0.20, w - 0.44, 0.50, value, 28, accent, True, margin=0)
    add_text(slide, x + 0.22, y + 0.78, w - 0.44, 0.32, label, 14.5, TEXT, True, margin=0)
    if note:
        add_text(slide, x + 0.22, y + 1.15, w - 0.44, h - 1.30, note, 11.5, MUTED, False, margin=0)


with METRICS_PATH.open(encoding="utf-8") as f:
    metrics = json.load(f)
with NEURAL_METRICS_PATH.open(encoding="utf-8") as f:
    neural_metrics = json.load(f)
df = pd.read_csv(DATASET, encoding="utf-8-sig")
create_assets(df, metrics)


# 1 — Cover
slide = prs.slides.add_slide(BLANK)
slide.shapes.add_picture(str(ASSETS / "cover_car.png"), 0, 0, prs.slide_width, prs.slide_height)
add_rect(slide, 0.62, 0.55, 2.05, 0.35, BLUE, BLUE, True)
add_text(slide, 0.77, 0.63, 1.75, 0.18, "VALUDRIVE AI", 10, WHITE, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 0.72, 1.25, 6.85, 1.65, "DỰ ĐOÁN GIÁ XE\nÔ TÔ CŨ TÍCH HỢP AI", 34, WHITE, True, margin=0)
add_text(slide, 0.76, 3.10, 5.8, 0.72, "Đồ án ngành Công nghệ Thông tin\nMôn Lập trình Python", 18, "D5E0F8", False, margin=0, line_spacing=1.15)
add_rect(slide, 0.74, 4.20, 4.95, 0.04, CYAN, CYAN, False)
add_text(slide, 0.76, 4.46, 5.9, 0.88, "TRƯỜNG ĐẠI HỌC PHAN THIẾT\nKHOA CÔNG NGHỆ THÔNG TIN", 15, WHITE, True, margin=0, line_spacing=1.12)
add_text(slide, 0.76, 6.34, 4.0, 0.30, "LÂM ĐỒNG • 2026", 13, "B7C6E7", True, margin=0)
add_footer(slide, 1, "Nguồn ảnh: giao diện ValuDrive AI do nhóm cung cấp", True)
add_note(slide, "Kính chào thầy/cô và các bạn. Nhóm xin trình bày đề tài Dự đoán giá xe ô tô cũ tích hợp AI. Sản phẩm ValuDrive AI kết hợp pipeline học máy với website Django để hỗ trợ định giá và tham khảo thị trường.")

# 2 — Team
slide = new_slide(2, "Mở đầu", "Thành viên nhóm", "Nguồn: báo cáo BaoCao_PyThon_DaThemAnh.doc")
members = [
    ("01", "NGUYỄN DUY KHANG", "K15THO0013"),
    ("02", "HUỲNH HOÀI MONG", "K15THO0016"),
    ("03", "PHẠM VĂN QUỲNH", "K15THO0024"),
]
for idx, (num, name, sid) in enumerate(members):
    x = 0.72 + idx * 4.18
    add_rect(slide, x, 1.55, 3.72, 3.75, WHITE, BORDER, True)
    add_rect(slide, x + 0.30, 1.88, 0.82, 0.82, BLUE if idx != 1 else CYAN, None, True)
    add_text(slide, x + 0.30, 2.04, 0.82, 0.33, num, 18, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, margin=0)
    add_text(slide, x + 0.30, 3.08, 3.10, 0.80, name, 21, TEXT, True, margin=0)
    add_text(slide, x + 0.30, 4.03, 3.10, 0.35, sid, 16, BLUE, True, margin=0)
    add_text(slide, x + 0.30, 4.55, 3.00, 0.35, "Khoa Công nghệ Thông tin", 13.5, MUTED, False, margin=0)
add_rect(slide, 0.72, 5.68, 11.90, 0.88, LIGHT_BLUE, LIGHT_BLUE, True)
add_text(slide, 1.00, 5.91, 11.30, 0.38, "Giảng viên hướng dẫn: ThS. NGUYỄN HẢI ĐĂNG", 18, NAVY, True, PP_ALIGN.CENTER, margin=0)
add_note(slide, "Nhóm gồm ba thành viên Nguyễn Duy Khang, Huỳnh Hoài Mong và Phạm Văn Quỳnh. Trong quá trình thực hiện, nhóm cùng tham gia chuẩn bị dữ liệu, xây dựng mô hình, phát triển website và hoàn thiện báo cáo dưới sự hướng dẫn của ThS. Nguyễn Hải Đăng.")

# 3 — Technology
slide = new_slide(3, "Nền tảng", "Môi trường thực thi và công nghệ sử dụng", "Nguồn: requirements.txt; settings.py; source code predictor/")
card(slide, 0.68, 1.45, 3.86, 2.12, "Ứng dụng web", "Python 3\nDjango 4.2+\nHTML • CSS • JavaScript", BLUE, WHITE, 19, 16)
card(slide, 4.74, 1.45, 3.86, 2.12, "Dữ liệu & lưu trữ", "pandas • NumPy • joblib\nSQLite\nMedia/ImageField với Pillow", CYAN, WHITE, 19, 16)
card(slide, 8.80, 1.45, 3.86, 2.12, "AI & đánh giá", "scikit-learn 1.9\nTensorFlow/Keras 2.20\nMAE • MAPE • RMSE • R²", GREEN, WHITE, 19, 16)
add_rect(slide, 0.68, 3.88, 7.95, 2.32, WHITE, BORDER, True)
add_text(slide, 0.95, 4.15, 6.8, 0.36, "Các mô hình trong project", 19, TEXT, True, margin=0)
add_rich_lines(slide, 0.95, 4.64, 7.25, 1.32, [
    "Extra Trees + TargetEncoder — mô hình dự đoán chính",
    "CNN 1D + LSTM — trực quan hóa activation / dự phòng",
    "TF-IDF ký tự + Logistic Regression — phân tích cảm xúc đánh giá",
], 16, TEXT, True, 5)
add_rect(slide, 8.82, 3.88, 3.84, 2.32, LIGHT_ORANGE, LIGHT_ORANGE, True)
add_text(slide, 9.10, 4.15, 3.28, 0.42, "Thông tin chưa khai báo", 18, "A65F00", True, margin=0)
add_rich_lines(slide, 9.10, 4.72, 3.10, 1.05, ["Hệ điều hành triển khai", "IDE/công cụ lập trình"], 15.5, TEXT, True, 7)
add_note(slide, "Project là ứng dụng Django viết bằng Python, dùng SQLite và bộ thư viện xử lý dữ liệu chuẩn. Extra Trees là nhánh dự đoán được ưu tiên trong hàm do_predict. CNN 1D kết hợp LSTM vẫn được nạp để cung cấp activation thật trên trang quản trị. Source không chỉ định hệ điều hành triển khai hoặc IDE nên bài trình bày không suy đoán hai thông tin này.")

# 4 — Architecture
slide = new_slide(4, "Kiến trúc", "Sơ đồ tổng thể hệ thống", "Nguồn: predictor/views.py; urls.py; models.py; artifacts mô hình")
add_picture_contain(slide, ASSETS / "system_architecture.png", 0.55, 1.25, 12.25, 5.65)
add_note(slide, "Người dùng thao tác trên giao diện web, request được Django kiểm tra và chuyển vào pipeline định giá. Extra Trees tạo giá dự đoán và độ tin cậy, sau đó kết quả được trả về giao diện và có thể lưu lịch sử. SQLite quản lý tài khoản, tin đăng, đánh giá và giá thị trường. Nhánh CNN–LSTM tách riêng cho phòng trực quan hóa của quản trị viên.")

# 5 — AI role
slide = new_slide(5, "Mô hình", "Vai trò của AI: từ thông tin xe đến mức giá tham khảo", "Nguồn: predictor/views.py; train_extra_trees.py")
add_picture_contain(slide, ASSETS / "ai_role_flow.png", 0.55, 1.25, 12.20, 4.55)
add_rect(slide, 0.72, 5.95, 12.0, 0.74, LIGHT_BLUE, LIGHT_BLUE, True)
add_text(slide, 0.95, 6.15, 11.55, 0.30, "Lợi ích: xử lý đồng thời nhiều yếu tố, cho kết quả nhanh và nhất quán; không thay thế kiểm định thực tế của xe.", 16.5, NAVY, True, PP_ALIGN.CENTER, margin=0)
add_note(slide, "Người dùng nhập mười trường mô tả xe. Backend lấy thêm giá gốc tham chiếu và tính tuổi xe, số km trung bình mỗi năm. TargetEncoder biến đổi bảy trường phân loại; 150 cây Extra Trees học quan hệ phi tuyến và dự đoán tỷ lệ giá bán trên giá gốc. Hệ thống nhân tỷ lệ này với giá gốc, đồng thời hiển thị khoảng ±5%, khấu hao và độ tin cậy.")

# 6 — Problem
slide = new_slide(6, "Bài toán", "Lý do chọn đề tài", "Nguồn: Chương 1 báo cáo đồ án")
reasons = [
    ("01", "Nhu cầu thực tế", "Thị trường xe cũ phát triển, nhu cầu tham khảo giá ngày càng lớn."),
    ("02", "Nhiều yếu tố", "Giá phụ thuộc hãng, dòng, năm, km, tình trạng và lịch sử sử dụng."),
    ("03", "Khó nhất quán", "Định giá thủ công phụ thuộc kinh nghiệm và dễ mang tính chủ quan."),
    ("04", "Cơ hội từ AI", "Mô hình dữ liệu có thể đưa ra mức giá nhanh, đồng nhất và có thể kiểm chứng."),
]
for idx, (num, head, body) in enumerate(reasons):
    x = 0.72 + (idx % 2) * 6.04
    y = 1.50 + (idx // 2) * 2.43
    add_rect(slide, x, y, 5.56, 2.02, WHITE, BORDER, True)
    add_text(slide, x + 0.28, y + 0.25, 0.75, 0.55, num, 25, BLUE if idx < 2 else CYAN, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, margin=0)
    add_text(slide, x + 1.20, y + 0.28, 3.95, 0.34, head, 19, TEXT, True, margin=0)
    add_text(slide, x + 1.20, y + 0.79, 3.95, 0.84, body, 15.5, MUTED, False, margin=0, line_spacing=1.08)
add_note(slide, "Bài toán xuất phát từ khoảng cách giữa nhu cầu định giá nhanh và tính phức tạp của giá xe cũ. Mỗi chiếc xe có nhiều đặc điểm tác động đồng thời, khiến đánh giá thủ công thiếu nhất quán. AI phù hợp ở vai trò công cụ tham khảo dựa trên dữ liệu, nhưng kết quả vẫn cần được kết hợp với kiểm tra xe thực tế.")

# 7 — Goals and scope
slide = new_slide(7, "Định hướng", "Mục tiêu và phạm vi thực hiện", "Nguồn: báo cáo; README.md; source code hiện tại")
add_rect(slide, 0.70, 1.45, 5.85, 4.95, WHITE, BORDER, True)
add_text(slide, 1.02, 1.78, 5.10, 0.38, "MỤC TIÊU", 18, BLUE, True, margin=0)
add_rich_lines(slide, 1.02, 2.32, 5.10, 3.65, [
    "Xây dựng pipeline dự đoán giá xe cũ từ dữ liệu dạng bảng",
    "Đánh giá model bằng nhiều cách chia tập và bốn chỉ số",
    "Tích hợp model vào website Django dễ sử dụng",
    "Hỗ trợ dự đoán, so sánh, thống kê, lịch sử và marketplace",
], 17, TEXT, True, 10, 1.08)
add_rect(slide, 6.78, 1.45, 5.85, 4.95, NAVY_2, NAVY_2, True)
add_text(slide, 7.10, 1.78, 5.10, 0.38, "PHẠM VI", 18, CYAN, True, margin=0)
add_rich_lines(slide, 7.10, 2.32, 5.05, 3.70, [
    "52 hãng • 790 cặp hãng–dòng • năm 1985–2026",
    "Dữ liệu cấu trúc; chưa phân tích hư hỏng từ ảnh xe",
    "Kết quả là giá tham khảo, không phải cam kết giao dịch",
    "Nhãn giá hiện tại đều được đánh dấu là giá ước lượng",
], 17, WHITE, True, 10, 1.08)
add_note(slide, "Mục tiêu của đề tài không chỉ là huấn luyện mô hình mà còn xây dựng một sản phẩm hoàn chỉnh. Phạm vi hiện bao phủ 52 hãng và 790 cặp hãng–dòng trong dataset. Tuy nhiên hệ thống chưa nhận diện tình trạng vật lý từ hình ảnh và toàn bộ nhãn giá hiện được ghi nguồn là giá ước lượng, do đó kết quả phải được hiểu là tham khảo.")

# 8 — Dataset
slide = new_slide(8, "Dữ liệu", "Dataset: quy mô, cấu trúc và nguồn nhãn", "Nguồn: predictor/cars_dataset.csv; model_metrics.json")
stat_card(slide, 0.66, 1.32, 2.25, 1.42, "16.845", "Bản ghi hợp lệ", BLUE)
stat_card(slide, 3.07, 1.32, 2.10, 1.42, "13", "Cột dữ liệu nguồn", CYAN)
stat_card(slide, 5.33, 1.32, 2.10, 1.42, "52", "Hãng xe", GREEN)
stat_card(slide, 7.59, 1.32, 2.10, 1.42, "790", "Cặp hãng–dòng", ORANGE)
stat_card(slide, 9.85, 1.32, 2.80, 1.42, "1985–2026", "Khoảng năm sản xuất", RED)
add_picture_contain(slide, ASSETS / "dataset_profile.png", 0.60, 2.90, 8.15, 3.85)
add_rect(slide, 8.98, 3.04, 3.68, 3.44, LIGHT_ORANGE, LIGHT_ORANGE, True)
add_text(slide, 9.25, 3.32, 3.15, 0.65, "Nguồn nhãn giá", 19, "A65F00", True, margin=0)
add_text(slide, 9.25, 4.05, 3.15, 0.70, "16.845 / 16.845", 27, RED, True, margin=0)
add_text(slide, 9.25, 4.80, 3.10, 1.15, "được đánh dấu\n“gia_uoc_luong”\nchưa có nhãn giao dịch thật", 16, TEXT, True, margin=0, line_spacing=1.10)
add_note(slide, "Dataset hiện có 16.845 bản ghi và 13 cột nguồn, bao phủ 52 hãng và 790 cặp hãng–dòng. Dải năm từ 1985 đến 2026, giá bán từ khoảng 41,72 đến 3.424,39 triệu đồng. Điều quan trọng nhất là toàn bộ trường nguồn giá đều mang nhãn gia_uoc_luong; project chưa có nhãn giá giao dịch thực tế để kiểm chứng ngoài thị trường.")

# 9 — Features
slide = new_slide(9, "Dữ liệu", "Các đặc trưng ảnh hưởng đến dự đoán", "Nguồn: feature_importances_ trong car_extra_trees.pkl")
add_picture_contain(slide, ASSETS / "feature_importance.png", 0.52, 1.26, 8.75, 5.70)
add_rect(slide, 9.45, 1.55, 3.20, 4.95, WHITE, BORDER, True)
add_text(slide, 9.72, 1.86, 2.65, 0.40, "13 đặc trưng đầu vào", 18, BLUE, True, margin=0)
add_rich_lines(slide, 9.72, 2.42, 2.65, 3.55, [
    "7 phân loại: hãng, dòng, nhiên liệu, hộp số, tình trạng, xuất xứ, màu",
    "6 số: năm, km, số chủ, giá gốc, tuổi xe, km/năm",
    "Năm và tuổi xe có tương quan; importance không đồng nghĩa quan hệ nhân quả",
], 14.5, TEXT, True, 9, 1.08)
add_note(slide, "Biểu đồ được đọc trực tiếp từ feature_importances_ của model đã lưu. Ba đặc trưng nổi bật nhất là năm sản xuất, tuổi xe và tình trạng. Dòng xe, hãng xe và số km cũng có đóng góp đáng kể. Cần lưu ý năm sản xuất và tuổi xe tương quan chặt, còn feature importance phản ánh mức model sử dụng đặc trưng chứ không chứng minh quan hệ nhân quả.")

# 10 — Preprocessing
slide = new_slide(10, "Pipeline", "Tiền xử lý dữ liệu", "Nguồn: predictor/train_extra_trees.py; prepare_cars_dataset.py")
add_picture_contain(slide, ASSETS / "preprocessing_pipeline.png", 0.52, 1.24, 12.25, 4.80)
add_rect(slide, 0.72, 6.12, 12.0, 0.62, LIGHT_GREEN, LIGHT_GREEN, True)
add_text(slide, 0.95, 6.29, 11.55, 0.28, "Lần huấn luyện hiện tại: 0 dòng thiếu/không hợp lệ, 0 dòng tương lai và 0 dòng trùng bị loại.", 15.5, "087A55", True, PP_ALIGN.CENTER, margin=0)
add_note(slide, "Pipeline chuẩn hóa kiểu dữ liệu, kiểm tra giá trị thiếu và các điều kiện không hợp lệ, loại bản ghi trùng hoặc năm sản xuất tương lai. Sau đó hệ thống tạo tuổi xe, số km trung bình mỗi năm và nhóm hãng–dòng. Bảy biến phân loại được mã hóa bằng TargetEncoder năm fold, còn biến số được giữ nguyên trước khi đưa vào Extra Trees.")

# 11 — Extra Trees
slide = new_slide(11, "Mô hình chính", "Extra Trees Regressor + TargetEncoder", "Nguồn: predictor/train_extra_trees.py; predictor/views.py")
add_rect(slide, 0.70, 1.40, 7.05, 5.25, NAVY_2, NAVY_2, True)
add_text(slide, 1.05, 1.76, 6.25, 0.46, "PIPELINE ĐANG ĐƯỢC ƯU TIÊN", 18, CYAN, True, margin=0)
add_rich_lines(slide, 1.05, 2.42, 6.18, 3.72, [
    "Target: tỷ lệ giá bán / giá gốc, giới hạn 5–120%",
    "TargetEncoder: smooth=auto, 5-fold, random_state=42",
    "ExtraTreesRegressor: 150 cây, min_samples_leaf=3",
    "max_features=1.0, n_jobs=-1",
    "Độ tin cậy: độ phân tán giữa các cây kết hợp MAE test",
], 17, WHITE, True, 10, 1.08)
add_rect(slide, 8.02, 1.40, 4.62, 2.45, LIGHT_GREEN, LIGHT_GREEN, True)
add_text(slide, 8.35, 1.75, 3.90, 0.38, "Vì sao phù hợp?", 19, "087A55", True, margin=0)
add_rich_lines(slide, 8.35, 2.32, 3.86, 1.12, ["Học quan hệ phi tuyến", "Ít yêu cầu chuẩn hóa thang đo", "Suy luận nhanh trên dữ liệu bảng"], 14.5, TEXT, True, 5)
add_rect(slide, 8.02, 4.10, 4.62, 2.55, LIGHT_ORANGE, LIGHT_ORANGE, True)
add_text(slide, 8.35, 4.44, 3.90, 0.38, "Giới hạn", 19, "A65F00", True, margin=0)
add_rich_lines(slide, 8.35, 5.00, 3.88, 1.15, ["Phụ thuộc chất lượng nhãn", "Khó ngoại suy ngoài vùng dữ liệu", "Importance không giải thích quan hệ nhân quả"], 14.5, TEXT, True, 5)
add_note(slide, "Hàm do_predict kiểm tra model Extra Trees trước; khi artifact này tồn tại, đây là mô hình tạo giá cho người dùng. Model gồm TargetEncoder và 150 cây ngẫu nhiên hóa cao. Ưu điểm là phù hợp dữ liệu bảng và quan hệ phi tuyến. Hạn chế lớn nhất trong project hiện tại không nằm ở thuật toán mà ở nhãn giá đều là giá ước lượng.")

# 12 — CNN LSTM
slide = new_slide(12, "Mô hình nghiên cứu", "CNN 1D + LSTM: có thật nhưng không phải nhánh ưu tiên", "Nguồn: train_model.py; neural_features.py; neural_model_metrics.json", dark=True)
add_picture_contain(slide, ASSETS / "cnn_lstm_architecture.png", 0.55, 1.30, 8.15, 4.85)
add_rect(slide, 8.90, 1.48, 3.74, 4.62, NAVY_2, "31456F", True)
add_text(slide, 9.20, 1.82, 3.18, 0.42, "Vai trò hiện tại", 19, CYAN, True, margin=0)
add_rich_lines(slide, 9.20, 2.40, 3.10, 2.10, [
    "Trang ADMIN hiển thị activation CNN/LSTM thật",
    "Được dùng làm phương án dự phòng khi Extra Trees không nạp được",
    "Chuỗi 6 bước được tái tạo từ một snapshot, chưa phải lịch sử giao dịch thật",
], 14.8, WHITE, True, 8, 1.08)
add_text(slide, 9.20, 4.78, 3.08, 0.90, "17.096 mẫu • 74 epoch\n26.529 tham số", 19, "B7C6E7", True, margin=0, line_spacing=1.10)
add_note(slide, "CNN 1D và LSTM thực sự tồn tại trong project. CNN tích chập theo sáu giai đoạn vòng đời, không xử lý ảnh. LSTM đọc chuỗi cùng dữ liệu để mô hình hóa tác động tích lũy. Tuy nhiên chuỗi sáu bước được tái tạo từ một snapshot hiện tại, chưa phải lịch sử đo thực. Khi Extra Trees có sẵn, nhánh CNN–LSTM không tạo giá chính mà phục vụ trực quan hóa activation và dự phòng.")

# 13 — Training
slide = new_slide(13, "Huấn luyện", "Quy trình huấn luyện, đánh giá và lưu mô hình", "Nguồn: predictor/train_extra_trees.py")
add_picture_contain(slide, ASSETS / "training_pipeline.png", 0.52, 1.20, 12.28, 4.70)
add_rect(slide, 0.72, 6.02, 3.78, 0.72, LIGHT_BLUE, LIGHT_BLUE, True)
add_text(slide, 0.90, 6.22, 3.44, 0.29, "Ngẫu nhiên: train/val/test 80/10/10", 13.5, NAVY, True, PP_ALIGN.CENTER, margin=0)
add_rect(slide, 4.78, 6.02, 3.78, 0.72, LIGHT_CYAN, LIGHT_CYAN, True)
add_text(slide, 4.96, 6.22, 3.44, 0.29, "Thời gian: train < 2025, test 2026", 13.5, NAVY, True, PP_ALIGN.CENTER, margin=0)
add_rect(slide, 8.84, 6.02, 3.78, 0.72, LIGHT_GREEN, LIGHT_GREEN, True)
add_text(slide, 9.02, 6.22, 3.44, 0.29, "Nhóm: test hãng–dòng chưa gặp", 13.5, NAVY, True, PP_ALIGN.CENTER, margin=0)
add_note(slide, "Extra Trees được đánh giá trên ba kịch bản: chia ngẫu nhiên, chia theo thời gian và giữ riêng các hãng–dòng chưa xuất hiện ở train. Sau khi ghi nhận kết quả, model triển khai được huấn luyện lại trên toàn bộ dữ liệu hợp lệ và lưu cùng báo cáo metrics. Đây là cách tách rõ bước đánh giá và bước tạo artifact phục vụ website.")

# 14 — Results
slide = new_slide(14, "Kết quả", "Kết quả thực nghiệm: ưu tiên kịch bản theo thời gian", "Nguồn: predictor/model_metrics.json • trained_at 2026-08-02")
add_picture_contain(slide, ASSETS / "evaluation_comparison.png", 0.48, 1.20, 9.05, 5.62)
add_rect(slide, 9.72, 1.46, 2.90, 3.26, NAVY_2, NAVY_2, True)
add_text(slide, 9.99, 1.78, 2.34, 0.35, "KẾT QUẢ CHÍNH", 15, CYAN, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 9.99, 2.34, 2.34, 0.50, "46,21", 32, WHITE, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 9.99, 2.82, 2.34, 0.28, "MAE • triệu VNĐ", 12, "B7C6E7", True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 9.99, 3.35, 2.34, 0.42, "98,85%", 26, GREEN, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 9.99, 3.76, 2.34, 0.25, "R² • test năm 2026", 11.5, "B7C6E7", True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 9.99, 4.20, 2.34, 0.26, "4.173 mẫu test", 13, WHITE, True, PP_ALIGN.CENTER, margin=0)
add_rect(slide, 9.72, 4.96, 2.90, 1.52, LIGHT_ORANGE, LIGHT_ORANGE, True)
add_text(slide, 9.96, 5.20, 2.42, 0.95, "Không dựng biểu đồ giá thật–dự đoán vì artifact không lưu từng cặp y_true/y_pred.", 13, TEXT, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, margin=0)
add_note(slide, "Báo cáo chọn kịch bản theo thời gian làm kết quả chính vì gần với tình huống dự đoán xe mới hơn. Trên 4.173 mẫu năm 2026, MAE là 46,21 triệu, MAPE 6,08%, RMSE 97,37 triệu và R² 98,85%. Kết quả ngẫu nhiên tốt hơn đáng kể, cho thấy cách chia tập ảnh hưởng mạnh. Vì artifact không lưu từng cặp giá thật và dự đoán, nhóm không tạo biểu đồ phân tán giả.")

# 15 — UI Home/Auth
slide = new_slide(15, "Sản phẩm", "Giao diện 1/3 — Trang chủ và tài khoản", "Nguồn ảnh: 9 ảnh giao diện do nhóm cung cấp")
image_card(slide, ASSETS / "trang_chu.png", 0.64, 1.38, 7.35, 5.45, "Trang chủ & kết quả định giá", "Nhập thông số • giá dự đoán • TCO • xu hướng", False)
image_card(slide, ASSETS / "dang_nhap.png", 8.25, 1.38, 4.42, 2.56, "Đăng nhập", "Truy cập lịch sử và chức năng cá nhân", True)
image_card(slide, ASSETS / "dang_ky.png", 8.25, 4.13, 4.42, 2.70, "Đăng ký", "Tạo tài khoản và lưu riêng dữ liệu", True)
add_note(slide, "Trang chủ gom toàn bộ thao tác định giá trong một màn hình và trả về giá, khấu hao, khoảng giá, độ tin cậy cùng ước tính tổng chi phí sở hữu. Hai giao diện xác thực giúp người dùng tạo tài khoản và đăng nhập để sử dụng lịch sử, marketplace và đánh giá.")

# 16 — UI Marketplace
slide = new_slide(16, "Sản phẩm", "Giao diện 2/3 — Marketplace và so sánh xe", "Nguồn ảnh: 9 ảnh giao diện do nhóm cung cấp")
image_card(slide, ASSETS / "san_xe.png", 0.62, 1.40, 4.02, 5.40, "Sàn xe", "Tìm kiếm • lọc • giá rao / AI", False)
image_card(slide, ASSETS / "thongtin_xedangban.png", 4.66, 1.40, 4.02, 5.40, "Chi tiết tin đăng", "Thông số • liên hệ • đánh giá", False)
image_card(slide, ASSETS / "sosanhxe.png", 8.70, 1.40, 4.02, 5.40, "So sánh hai xe", "Đặt cạnh giá, khấu hao và thị trường", False)
add_note(slide, "Marketplace hiển thị tin xe kèm giá rao và giá AI gợi ý. Trang chi tiết bổ sung thông số, liên hệ người bán, mặt bằng thị trường và đánh giá. Chức năng so sánh chạy cùng pipeline cho hai xe, giúp người dùng đối chiếu giá dự đoán, khấu hao, độ tin cậy và dữ liệu thị trường nếu có.")

# 17 — UI Analytics/Admin
slide = new_slide(17, "Sản phẩm", "Giao diện 3/3 — Phân tích và quản trị", "Nguồn ảnh: 9 ảnh giao diện do nhóm cung cấp")
image_card(slide, ASSETS / "thongke.png", 0.62, 1.40, 4.02, 5.40, "Thống kê", "Lượt dự đoán • KPI • phân bố", False)
image_card(slide, ASSETS / "lichsu.png", 4.66, 1.40, 4.02, 5.40, "Lịch sử cá nhân", "Tối đa 50 dự đoán gần nhất", False)
image_card(slide, ASSETS / "mohinhAI.png", 8.70, 1.40, 4.02, 5.40, "Mô hình AI (ADMIN)", "Activation CNN • trạng thái LSTM", False)
add_note(slide, "Trang thống kê tổng hợp hành vi tra cứu cùng chỉ số model. Lịch sử chỉ trả về dữ liệu của tài khoản đang đăng nhập và giới hạn 50 bản ghi. Trang mô hình AI yêu cầu quyền staff, sử dụng activation thật từ CNN và trạng thái ẩn LSTM để minh họa quá trình xử lý qua sáu giai đoạn.")

# 18 — User flow + strengths/limitations
slide = new_slide(18, "Đánh giá", "Quy trình sử dụng, ưu điểm và hạn chế", "Nguồn: predictor/views.py; source code và dataset hiện tại")
add_picture_contain(slide, ASSETS / "user_prediction_flow.png", 0.62, 1.20, 12.08, 2.65)
add_rect(slide, 0.70, 4.08, 5.85, 2.55, LIGHT_GREEN, LIGHT_GREEN, True)
add_text(slide, 1.00, 4.38, 5.20, 0.36, "ƯU ĐIỂM", 18, "087A55", True, margin=0)
add_rich_lines(slide, 1.00, 4.90, 5.10, 1.35, ["Dự đoán nhanh, giao diện nhất quán", "Đánh giá model theo ba kịch bản", "Tích hợp marketplace, lịch sử và độ tin cậy"], 15.5, TEXT, True, 7)
add_rect(slide, 6.80, 4.08, 5.85, 2.55, LIGHT_ORANGE, LIGHT_ORANGE, True)
add_text(slide, 7.10, 4.38, 5.20, 0.36, "HẠN CHẾ", 18, "A65F00", True, margin=0)
add_rich_lines(slide, 7.10, 4.90, 5.10, 1.40, ["Nhãn giá đều là giá ước lượng", "Chưa phản ánh nội thất, tai nạn, bảo dưỡng", "Chuỗi CNN–LSTM chưa phải lịch sử thật"], 15.5, TEXT, True, 7)
add_note(slide, "Quy trình người dùng gồm nhập dữ liệu, xác thực, tạo đặc trưng, suy luận và hiển thị. Ưu điểm của sản phẩm là tự động hóa tốt, có nhiều chức năng và đánh giá model đa kịch bản. Tuy nhiên giới hạn cốt lõi là nhãn giá chưa phải giao dịch thật, dữ liệu chưa mô tả đầy đủ tình trạng vật lý và chuỗi vòng đời của CNN–LSTM chỉ là dữ liệu tái tạo.")

# 19 — Roadmap
slide = new_slide(19, "Định hướng", "Hướng phát triển", "Nguồn: tổng hợp từ giới hạn đã kiểm chứng trong project", dark=True)
roadmap = [
    ("01", "DỮ LIỆU THẬT", "Thu thập giá giao dịch có nguồn, thời điểm và khu vực rõ ràng."),
    ("02", "ĐÁNH GIÁ BỀN VỮNG", "Tập kiểm thử độc lập, backtest theo thời gian và theo dõi data drift."),
    ("03", "ẢNH & TÌNH TRẠNG", "Computer vision cho ngoại thất; bổ sung tai nạn, bảo dưỡng, nội thất."),
    ("04", "TRIỂN KHAI", "API dự đoán, cơ sở dữ liệu production, bảo mật và giám sát model."),
    ("05", "THỊ TRƯỜNG", "Mở rộng crawler hợp pháp, cập nhật mặt bằng giá theo thời gian."),
]
for idx, (num, head, body) in enumerate(roadmap):
    x = 0.72 + idx * 2.48
    add_rect(slide, x, 1.58, 2.20, 4.80, NAVY_2, "31456F", True)
    add_text(slide, x + 0.24, 1.92, 0.60, 0.45, num, 22, CYAN if idx % 2 == 0 else ORANGE, True, margin=0)
    add_text(slide, x + 0.24, 2.62, 1.72, 0.70, head, 16, WHITE, True, margin=0)
    add_text(slide, x + 0.24, 3.55, 1.72, 2.10, body, 14.5, "C6D2EC", False, margin=0, line_spacing=1.10)
add_note(slide, "Ưu tiên cao nhất là thu thập giá giao dịch thật có nguồn và thời điểm rõ ràng. Tiếp theo cần backtest theo thời gian, theo dõi drift và mở rộng thuộc tính tình trạng. Hướng nghiên cứu hình ảnh chỉ nên thực hiện khi có ảnh được gắn nhãn phù hợp. Về triển khai, cần chuyển từ cấu hình phát triển sang API, cơ sở dữ liệu production và giám sát model.")

# 20 — Conclusion
slide = prs.slides.add_slide(BLANK)
set_background(slide, NAVY)
add_rect(slide, 0.68, 0.62, 1.92, 0.35, BLUE, BLUE, True)
add_text(slide, 0.83, 0.70, 1.62, 0.18, "VALUDRIVE AI", 10, WHITE, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 0.76, 1.42, 11.80, 0.62, "KẾT LUẬN", 32, WHITE, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 1.70, 2.25, 9.90, 1.15, "Đã xây dựng pipeline Extra Trees, đánh giá đa kịch bản và tích hợp thành website Django với đầy đủ luồng dự đoán, so sánh, lịch sử và marketplace.", 20, "D5E0F8", False, PP_ALIGN.CENTER, margin=0, line_spacing=1.12)
add_rect(slide, 2.24, 3.75, 8.86, 1.20, BLUE, BLUE, True)
add_text(slide, 2.48, 4.02, 8.38, 0.68, "CẢM ƠN THẦY/CÔ VÀ CÁC BẠN\nĐÃ LẮNG NGHE", 24, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, margin=0, line_spacing=1.05)
add_text(slide, 3.82, 5.55, 5.70, 0.45, "Q&A — CÂU HỎI VÀ THẢO LUẬN", 18, CYAN, True, PP_ALIGN.CENTER, margin=0)
add_text(slide, 4.50, 6.30, 4.35, 0.32, "ValuDrive AI • 2026", 13, "9FB0D5", False, PP_ALIGN.CENTER, margin=0)
add_footer(slide, 20, "Kết luận dựa trên source code, dataset và artifact hiện có", True)
add_note(slide, "Tóm lại, nhóm đã hoàn thiện một hệ thống có đầy đủ pipeline dữ liệu, mô hình, giao diện và các chức năng hỗ trợ người dùng. Kết quả chứng minh khả năng xây dựng sản phẩm tích hợp AI, đồng thời nhóm nhìn nhận rõ giới hạn của dữ liệu ước lượng. Nhóm xin cảm ơn thầy/cô và các bạn đã lắng nghe, và sẵn sàng trao đổi câu hỏi.")


assert len(prs.slides) == 20
prs.save(OUTPUT)
print(f"Created: {OUTPUT}")
print(f"Slides: {len(prs.slides)}")
print(f"Assets: {len(list(ASSETS.glob('*')))}")
