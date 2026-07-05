import streamlit as st
import numpy as np
from PIL import Image
import time
import random
import os
import ssl
import urllib.request
from fpdf import FPDF
from datetime import datetime
import cv2
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


# ==========================================
# 1. БЛОК РЕАЛЬНОЙ ML-МОДЕЛИ (SEGFORMER-B2 4 КЛАССА)
# ==========================================

# 4 КЛАССА: 0 = Фон (прозрачный), 1 = Обычные (зеленый), 2 = Тонкие (красный), 3 = Тальк (синий)
NUM_CLASSES = 4
ID2LABEL = {0: "фон", 1: "обычные_срастания", 2: "тонкие_срастания", 3: "тальк"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
CLASS_COLORS_RGB = {1: (0, 255, 0), 2: (255, 0, 0), 3: (0, 100, 255)}
TILE_SIZE = 384
OVERLAP = 32

@st.cache_resource(show_spinner="⚡ Загрузка нейросети SegFormer-B2 (4 класса)...")
def get_model_and_processor():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "nvidia/segformer-b2-finetuned-ade-512-512"
    processor = SegformerImageProcessor.from_pretrained(model_name, do_reduce_labels=False, size={"height": 384, "width": 384})
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name, num_labels=NUM_CLASSES, id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True
    )
    
    # Ищем обученные веса в возможных местах проекта
    possible_paths = [
        "best_segformer_ore_4classes.pth",
        "../hack/best_segformer_ore_4classes.pth",
        "../hack/cloud_workspace/best_segformer_ore_4classes.pth",
        "best_segformer_ore.pth",
        "../hack/best_segformer_ore.pth"
    ]
    weights_loaded = False
    for p in possible_paths:
        if os.path.exists(p):
            try:
                state = torch.load(p, map_location=device, weights_only=False)
                if hasattr(model, "_orig_mod"): model._orig_mod.load_state_dict(state, strict=False)
                else: model.load_state_dict(state, strict=False)
                weights_loaded = p
                break
            except Exception as e:
                print(f"Ошибка загрузки весов из {p}: {e}")
                
    model.to(device); model.eval()
    return model, processor, device, weights_loaded

def tile_image(img: np.ndarray, tile_size: int = 384, overlap: int = 32):
    h, w = img.shape[:2]
    step = max(tile_size - overlap, 1)
    ys = list(range(0, max(h - tile_size + 1, 1), step)); xs = list(range(0, max(w - tile_size + 1, 1), step))
    if not ys or ys[-1] != max(h - tile_size, 0): ys.append(max(h - tile_size, 0))
    if not xs or xs[-1] != max(w - tile_size, 0): xs.append(max(w - tile_size, 0))
    tiles = []
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            y1, x1 = min(y0 + tile_size, h), min(x0 + tile_size, w)
            tile = img[y0:y1, x0:x1]
            if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                padded[:tile.shape[0], :tile.shape[1]] = tile
                tile = padded
            tiles.append((tile, (y0, x0)))
    return tiles

def stitch_masks(tiles_preds, orig_h: int, orig_w: int, tile_size: int = 384, overlap: int = 32):
    sum_buf = np.zeros((orig_h, orig_w, NUM_CLASSES), dtype=np.float32)
    wt_buf = np.zeros((orig_h, orig_w), dtype=np.float32)
    fade = max(overlap // 2, 1)
    for prob, (y0, x0), th, tw in tiles_preds:
        th, tw = min(th, orig_h - y0), min(tw, orig_w - x0)
        p = prob[:th, :tw]; w_map = np.ones((th, tw), dtype=np.float32)
        ramp_y = np.linspace(0.5, 1.0, min(fade, th), dtype=np.float32); ramp_x = np.linspace(0.5, 1.0, min(fade, tw), dtype=np.float32)
        if y0 > 0: w_map[:len(ramp_y)] *= ramp_y[:, None]
        if x0 > 0: w_map[:, :len(ramp_x)] *= ramp_x[None, :]
        if y0 + th < orig_h: w_map[-len(ramp_y):] *= ramp_y[::-1][:, None]
        if x0 + tw < orig_w: w_map[:, -len(ramp_x):] *= ramp_x[::-1][None, :]
        sum_buf[y0:y0 + th, x0:x0 + tw] += p * w_map[..., None]; wt_buf[y0:y0 + th, x0:x0 + tw] += w_map
    sum_buf /= np.maximum(wt_buf[..., None], 1e-8)
    return np.argmax(sum_buf, axis=2).astype(np.uint8)

def real_ml_predict(image_array):
    model, processor, device, weights_loaded = get_model_and_processor()
    h, w = image_array.shape[:2]
    
    # Тайлинг инференс
    tiles_preds = []
    for tile, (y0, x0) in tile_image(image_array, TILE_SIZE, OVERLAP):
        inputs = processor(images=Image.fromarray(tile), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            logits = model(pixel_values=pixel_values).logits
            logits = F.interpolate(logits, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)
            probs = torch.softmax(logits, dim=1).squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        tiles_preds.append((probs, (y0, x0), min(TILE_SIZE, h - y0), min(TILE_SIZE, w - x0)))
        
    mask_pred = stitch_masks(tiles_preds, h, w)
    total_pixels = mask_pred.size
    
    p0 = round((np.sum(mask_pred == 0) / total_pixels) * 100, 1)  # Фон
    p1 = round((np.sum(mask_pred == 1) / total_pixels) * 100, 1)  # Обычные
    p2 = round((np.sum(mask_pred == 2) / total_pixels) * 100, 1)  # Тонкие
    p3 = round((np.sum(mask_pred == 3) / total_pixels) * 100, 1)  # Тальк
    
    # Визуализация с прозрачным фоном и черной обводкой
    blended = image_array.copy()
    for cls_idx, rgb in CLASS_COLORS_RGB.items():
        cls_mask = (mask_pred == cls_idx)
        if not np.any(cls_mask): continue
        blended[cls_mask] = (image_array[cls_mask].astype(np.float32) * 0.4 + np.array(rgb, dtype=np.float32) * 0.6).astype(np.uint8)
        
        # Черный контур вокруг каждого минерала
        binary_mask = cls_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if contours: cv2.drawContours(blended, contours, -1, (0, 0, 0), 1)
        
    metrics = {"talc": p3, "ordinary": p1, "fine": p2, "bg": p0}
    return blended, metrics, weights_loaded


# ==========================================
# 2. ФУНКЦИЯ ЭКСПОРТА В PDF
# ==========================================

def generate_pdf_report(talc_pct, fine_pct, ordinary_pct, bg_pct=0.0, filename=""):
    ssl._create_default_https_context = ssl._create_unverified_context

    font_regular = "DejaVuSans.ttf"
    font_bold = "DejaVuSans-Bold.ttf"

    urls = {
        font_regular: "https://raw.githubusercontent.com/matplotlib/matplotlib/main/lib/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
        font_bold: "https://raw.githubusercontent.com/matplotlib/matplotlib/main/lib/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"
    }

    for path, url in urls.items():
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)

    class PDF(FPDF):
        def footer(self):
            self.set_y(-15)
            self.set_font("DejaVu", "", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 10, f"Платформа автоматического анализа шлифов Норникель AI | Страница {self.page_no()}", 0, 0,
                      'C')

    pdf = PDF()
    pdf.add_page()
    pdf.add_font("DejaVu", "", font_regular)
    pdf.add_font("DejaVu", "B", font_bold)

    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(0, 8, "НОРНИКЕЛЬ AI HACKATHON", ln=True, align="L")
    pdf.set_font("DejaVu", "B", 10)
    pdf.set_text_color(0, 204, 235)  # #00CCEB
    pdf.cell(0, 6, "АВТОМАТИЗИРОВАННЫЙ ЭКСПРЕСС-АНАЛИЗ МИНЕРАЛЬНОГО СЫРЬЯ", ln=True, align="L")
    pdf.set_text_color(0, 0, 0)

    now = datetime.now()
    pdf.set_y(10)
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(0, 5, f"Дата анализа: {now.strftime('%d.%m.%Y')}", ln=True, align="R")
    pdf.cell(0, 5, f"Время: {now.strftime('%H:%M')} MSK", ln=True, align="R")
    pdf.ln(8)

    pdf.set_font("DejaVu", "B", 9)
    metadata = [
        ("Идентификатор файла:", filename),
        ("Исходный формат:", "RGB Изображение (Панорамный шлиф)"),
        ("Метод сегментации:", "Deep Learning Сегментация (U-Net / F1-score)"),
    ]
    for label, val in metadata:
        pdf.set_font("DejaVu", "B", 9)
        pdf.cell(50, 6, label, border=0)
        pdf.set_font("DejaVu", "", 9)
        pdf.cell(0, 6, val, border=0, ln=True)
    pdf.ln(8)

    if talc_pct > 10:
        verdict = "ОТАЛЬКОВАННАЯ ТРУДНООБОГАТИМАЯ"
        criteria = f"Доля талька превышает критический порог в 10% (фактическое значение: {talc_pct}%), при одновременном преобладании тонких срастаний сульфидов над обычными фазами."
    elif fine_pct > ordinary_pct:
        verdict = "ТРУДНООБОГАТИМАЯ РУДА"
        criteria = f"Преобладание тонких срастаний ({fine_pct}%) над обычными ({ordinary_pct}%) при содержании талька в пределах нормы ({talc_pct}%)."
    else:
        verdict = "РЯДОВАЯ РУДА"
        criteria = f"Преобладание обычных срастаний ({ordinary_pct}%) при содержании талька в пределах нормы ({talc_pct}%)."

    pdf.set_fill_color(191, 247, 255)  # #BFF7FF
    pdf.set_font("DejaVu", "B", 10)
    pdf.cell(0, 8, " ЗАКЛЮЧЕНИЕ СИСТЕМЫ И ЭКСПЕРТНАЯ ЛОГИКА", border=0, ln=True, fill=True)
    pdf.set_font("DejaVu", "", 9)
    pdf.multi_cell(0, 6, f"Руда классифицирована как {verdict}.\nКритерий: {criteria}")
    pdf.ln(6)

    pdf.set_fill_color(226, 232, 240)
    pdf.set_font("DejaVu", "B", 9)
    pdf.cell(0, 8, " КОЛИЧЕСТВЕННЫЕ МЕТРИКИ И ФАЗОВЫЙ СОСТАВ", ln=True, fill=True)

    pdf.set_font("DejaVu", "B", 8)
    pdf.cell(80, 8, "Компонент / Минеральная фаза", border=1)
    pdf.cell(30, 8, "Цветовой маркер", border=1, align="C")
    pdf.cell(30, 8, "Доля (%)", border=1, align="C")
    pdf.cell(50, 8, "Статус / Оценка риска", border=1, ln=True, align="C")

    pdf.set_font("DejaVu", "", 8)
    pdf.cell(80, 8, "Фон / Пустая порода", border=1)
    pdf.cell(30, 8, "Прозрачный", border=1, align="C")
    pdf.cell(30, 8, f"{bg_pct}%", border=1, align="C")
    pdf.cell(50, 8, "НОРМА", border=1, ln=True, align="C")

    pdf.cell(80, 8, "Обычные срастания", border=1)
    pdf.cell(30, 8, "Зеленый", border=1, align="C")
    pdf.cell(30, 8, f"{ordinary_pct}%", border=1, align="C")
    pdf.cell(50, 8, "НОРМА", border=1, ln=True, align="C")

    pdf.cell(80, 8, "Тонкие срастания", border=1)
    pdf.cell(30, 8, "Красный", border=1, align="C")
    pdf.cell(30, 8, f"{fine_pct}%", border=1, align="C")
    pdf.cell(50, 8, "ВНИМАНИЕ" if fine_pct > ordinary_pct else "НОРМА", border=1, ln=True, align="C")

    pdf.cell(80, 8, "Доля талька", border=1)
    pdf.cell(30, 8, "Синий", border=1, align="C")
    pdf.cell(30, 8, f"{talc_pct}%", border=1, align="C")
    pdf.cell(50, 8, "ПОРОГ >10% ПРЕВЫШЕН" if talc_pct > 10 else "НОРМА", border=1, ln=True, align="C")
    pdf.ln(6)

    return bytes(pdf.output())


# ==========================================
# 3. ИНТЕРФЕЙС STREAMLIT И ДИЗАЙН
# ==========================================

st.set_page_config(page_title="Анализ шлифов руды", layout="wide")

# Инъекция CSS: Чистый дизайн без сайдбаров
# Инъекция CSS: Чистый дизайн без сайдбаров
st.markdown("""
<style>
    /* Прячем шапку */
    [data-testid="stHeader"] { display: none !important; }

    /* Чистый белый фон для основного экрана */
    .stApp { background: #ffffff !important; }

    /* Отступы для контента */
    .block-container { padding-top: 2rem !important; }

    /* Плашки с метриками */
    [data-testid="stMetric"] {
        background: rgba(237, 250, 253, 0.6) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(0, 143, 164, 0.1) !important;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0, 143, 164, 0.03);
    }

    /* Градиент для главной кнопки И кнопки скачивания */
    div.stButton > button:first-child,
    [data-testid="stDownloadButton"] button {
        background: linear-gradient(90deg, #008FA4, #00CCEB) !important;
        color: white !important;
        border: none !important;
        font-weight: bold;
        border-radius: 8px;
        transition: all 0.3s ease; 
        box-shadow: 0 4px 15px rgba(0, 204, 235, 0.3) !important;
    }

    div.stButton > button:first-child:hover,
    [data-testid="stDownloadButton"] button:hover {
        background: linear-gradient(90deg, #009BB2, #80EEFF) !important; 
        box-shadow: 0px 6px 20px rgba(0, 204, 235, 0.5) !important;
        transform: translateY(-2px); 
    }

    div.stButton > button:first-child:active,
    [data-testid="stDownloadButton"] button:active {
        transform: translateY(1px); 
    }

    /* Скрываем стандартный лоадер Streamlit */
    [data-testid="stStatusWidget"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

st.title("Система автоматической классификации руд")

# Инициализируем сессию для списка результатов
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
    st.session_state.results = []

# Включаем множественную загрузку файлов
uploaded_files = st.file_uploader(
    "Загрузите снимки панорамных шлифов (TIFF, PNG, JPG)",
    type=['tiff', 'png', 'jpg', 'jpeg'],
    accept_multiple_files=True
)

if uploaded_files:
    st.write("")
    if st.button("Запустить анализ", type="primary"):
        st.session_state.results = []  # Очищаем старые результаты перед новым запуском

        with st.spinner("Выполняется нейросетевой анализ шлифов..."):
            for uploaded_file in uploaded_files:
                image = Image.open(uploaded_file).convert('RGB')
                image_array = np.array(image)

                # Обрабатываем каждое изображение реальной нейросетью SegFormer-B2
                result_image, stats, weights_loaded = real_ml_predict(image_array)

                # Сохраняем в память сессии
                st.session_state.results.append({
                    "filename": uploaded_file.name,
                    "original_image": image,
                    "result_image": result_image,
                    "stats": stats,
                    "weights_loaded": weights_loaded
                })

        st.session_state.analysis_done = True

# Отрисовка результатов в цикле
if st.session_state.analysis_done and len(st.session_state.results) > 0:

    st.markdown("---")
    st.markdown(f"### Обработано файлов: {len(st.session_state.results)}")

    # Проходим циклом по всем обработанным изображениям
    for idx, item in enumerate(st.session_state.results):
        stats = item["stats"]
        filename = item["filename"]

        # Для удобства прячем каждое изображение в свой expander (раскрывашку)
        with st.expander(f"Результаты анализа: {filename}", expanded=True):

            # Логика текста заключения
            if stats['talc'] > 10:
                verdict_title = "ОТАЛЬКОВАННАЯ РУДА"
                verdict_desc = f"Содержание талька превышает норму: {stats['talc']}%"
                border_color = "#008FA4"
            elif stats['fine'] > stats['ordinary']:
                verdict_title = "ТРУДНООБОГАТИМАЯ РУДА"
                verdict_desc = f"Преобладают тонкие срастания: {stats['fine']}%"
                border_color = "#008FA4"
            else:
                verdict_title = "РЯДОВАЯ РУДА"
                verdict_desc = f"Преобладают обычные срастания: {stats['ordinary']}%"
                border_color = "#008FA4"

            # Кастомный блок для заключения
            st.markdown(f"""
            <div style="background: rgba(255, 255, 255, 0.35); 
                        backdrop-filter: blur(16px); 
                        -webkit-backdrop-filter: blur(16px);
                        padding: 18px 24px; 
                        border-radius: 12px; 
                        border: 1px solid rgba(255, 255, 255, 0.7);
                        border-left: 6px solid {border_color}; 
                        margin-top: 15px;
                        margin-bottom: 25px;
                        box-shadow: 0 8px 32px rgba(0, 143, 164, 0.08);">
                <div style="color: #008FA4; font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">
                    Заключение системы
                </div>
                <div style="color: #1E293B; font-size: 17px; line-height: 1.4;">
                    <span style="font-weight: 600;">{verdict_title}</span> — {verdict_desc}
                </div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Фон (Прозрачный)", f"{stats.get('bg', 0)}%")
            col2.metric("Обычные (Зеленый)", f"{stats['ordinary']}%")
            col3.metric("Тонкие (Красный)", f"{stats['fine']}%")
            col4.metric("Доля талька (Синий)", f"{stats['talc']}%")

            st.markdown("#### Визуализация")
            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.image(item["original_image"], caption="Исходное изображение", use_container_width=True)
            with img_col2:
                st.image(item["result_image"], caption="Размеченное изображение (4 класса)", use_container_width=True)

            # Генерация уникального PDF для каждого файла
            pdf_bytes = generate_pdf_report(stats['talc'], stats['fine'], stats['ordinary'], bg_pct=stats.get('bg', 0), filename=filename)

            # Обязательно передаем уникальный key, чтобы Streamlit не ругался на дубликаты кнопок
            st.download_button(
                label=f"Скачать PDF-отчет ({filename})",
                data=pdf_bytes,
                file_name=f"Report_{filename}.pdf",
                mime="application/pdf",
                type="primary",
                key=f"download_btn_{idx}"
            )