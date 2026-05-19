from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "proje_raporu_yazim_kilavuzu.docx"
OUTPUT = ROOT / "FaceRig_Proje_Raporu.docx"


def clear_document(doc: Document) -> None:
    body = doc._body._element
    for child in list(body):
        if child.tag.endswith("}sectPr"):
            continue
        body.remove(child)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, color: str = "9E9E9E") -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "8")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_table_borders(table, color: str = "B7B7B7") -> None:
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell, color)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def font_run(run, size: int | None = None, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def style_document(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)

    for name, size, color in [
        ("Heading 1", 14, "1F4E79"),
        ("Heading 2", 12, "1F4E79"),
        ("Heading 3", 12, "1F4E79"),
    ]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)

    for style_name in ("Caption", "Şekil yazısı", "Çizelge"):
        if style_name in doc.styles:
            style = doc.styles[style_name]
            style.font.name = "Times New Roman"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            style.font.size = Pt(10)
            style.font.italic = True


def paragraph(doc: Document, text: str = "", align=None, space_after: int = 6, first_line: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(space_after)
    if first_line:
        p.paragraph_format.first_line_indent = Cm(1.25)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    font_run(run, 12)
    return p


def heading(doc: Document, number: str, title: str, level: int = 1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    p.add_run(f"{number}. {title}" if number else title)
    return p


def caption(doc: Document, text: str, kind: str = "figure"):
    style = "Şekil yazısı" if kind == "figure" and "Şekil yazısı" in doc.styles else "Caption"
    if kind == "table" and "Çizelge" in doc.styles:
        style = "Çizelge"
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind == "figure" else WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    font_run(run, 10, None)
    run.italic = True
    return p


def placeholder(doc: Document, title: str, caption_text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(15)
    cell = table.cell(0, 0)
    cell.width = Cm(15)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_shading(cell, "EEF3F8")
    set_cell_border(cell, "5B9BD5")
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(f"[GÖRSEL YER TUTUCU]\n{title}")
    font_run(r, 11, True, "1F4E79")
    p2 = cell.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(0)
    r2 = p2.add_run("Buraya ekran görüntüsü / mimari şema / grafik eklenecek.")
    font_run(r2, 10)
    caption(doc, caption_text, "figure")


def table_with_caption(doc: Document, caption_text: str, headers: list[str], rows: list[list[str]], widths: list[float]):
    caption(doc, caption_text, "table")
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Cm(widths[i])
        set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(header)
        font_run(run, 10, True, "1F4E79")
    for row_data in rows:
        row = table.add_row()
        for i, value in enumerate(row_data):
            cell = row.cells[i]
            cell.width = Cm(widths[i])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if len(value) > 20 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(value)
            font_run(run, 10)
    set_table_borders(table)
    paragraph(doc, "", space_after=4)
    return table


def code_block(doc: Document, text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F7F7F7")
    set_cell_border(cell, "D0D0D0")
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(text)
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    run.font.size = Pt(9)


def add_cover(doc: Document) -> None:
    for text, size, bold in [
        ("TRAKYA ÜNİVERSİTESİ", 14, True),
        ("MÜHENDİSLİK FAKÜLTESİ", 14, True),
        ("BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", 14, True),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(text)
        font_run(r, size, bold)
    paragraph(doc, "", space_after=36)
    for text, size in [("BLM411 PROJE I", 14), ("PROJE RAPORU", 16)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(text)
        font_run(r, size, True)
    paragraph(doc, "", space_after=24)
    meta = [
        ("PROJE ADI:", "Parametre Bazlı NPC Face Rig Modeli"),
        ("PROJE EKİBİ:", "Kişi 1 - Kişi1_Numara\nKişi 2 - Kişi2_Numara"),
        ("PROJE DANIŞMANI:", "Dr. Öğr. Üyesi Cem Taşkın"),
    ]
    for label, value in meta:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(4)
        r1 = p.add_run(label + "\n")
        font_run(r1, 12, True)
        r2 = p.add_run(value)
        font_run(r2, 12)
    paragraph(doc, "", space_after=60)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Edirne - 2026")
    font_run(r, 12)
    doc.add_page_break()


def add_contents(doc: Document) -> None:
    p = doc.add_paragraph(style="TOC Heading" if "TOC Heading" in doc.styles else "Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("İÇİNDEKİLER")
    items = [
        "1. GİRİŞ & PROJENİN TANITIMI",
        "1.1. Projenin Amacı",
        "1.2. Proje Ekibi ve Görev Dağılımı",
        "2. GEREKSİNİM ANALİZİ",
        "3. TASARIM",
        "3.1. Sistem Mimarisi",
        "3.2. Model Girdi ve Çıktıları",
        "3.3. UI/UX Tasarımı",
        "4. GELİŞTİRME",
        "5. TEST ve DOĞRULAMA",
        "6. SONUÇ",
        "KAYNAKLAR",
    ]
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5 if item.count(".") > 1 else 0)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(item)
        font_run(run, 11)
    doc.add_page_break()


def add_report(doc: Document) -> None:
    heading(doc, "1", "GİRİŞ & PROJENİN TANITIMI")
    paragraph(doc, "Bu proje, NPC karakterlerde kullanılmak üzere parametre bazlı bir yüz ifade sistemi geliştirmeyi amaçlar. Sistem dışarıdan gelen duygu değerlerini işler, önceki yüz durumunu ve zaman bilgisini kullanır, ardından yüz rig'ini sürecek blendshape değerleri üretir.", first_line=True)
    paragraph(doc, "Projenin odak noktası lip-sync değildir. Dudak animasyonu ayrı bir ses tabanlı sistem tarafından yürütülebilir. Bu çalışmada konuşma dışı yüz ifadesi, mikro hareket, duygu geçişi ve gerçek zamanlı demo akışı ele alınır.", first_line=True)
    placeholder(doc, "Proje genel akış şeması", "Şekil 1.1. FaceRig sisteminin genel akış şeması")
    heading(doc, "1.1", "Projenin Amacı", 2)
    paragraph(doc, "Amaç; angry, happy, sad, fear, surprise, disgust ve neutral duygu parametrelerinden 24 adet blendshape çıktısı üreten, küçük ve gerçek zamanlı çalışabilecek bir model hazırlamaktır. Model duygu güncellemesi gelmediği aralarda yüzü donuk bırakmamalı, önceki yüz pozundan doğal biçimde devam etmelidir.", first_line=True)
    heading(doc, "1.2", "Proje Ekibi ve Görev Dağılımı", 2)
    table_with_caption(
        doc,
        "Çizelge 1.1. Proje ekibi ve sorumluluk dağılımı",
        ["Kişi", "Numara", "Sorumluluk"],
        [
            ["Kişi 1", "Kişi1_Numara", "Mesh, rig ve problemin tanımı"],
            ["Kişi 2", "Kişi2_Numara", "UI/UX tasarımı"],
            ["Kişi 1 + Kişi 2", "Ortak", "Model eğitimi, sentetik veri, test ve doğrulama"],
        ],
        [3.0, 3.5, 8.5],
    )

    doc.add_page_break()
    heading(doc, "2", "GEREKSİNİM ANALİZİ")
    paragraph(doc, "Sistem masaüstü geliştirme ortamında çalışacak şekilde hazırlanmıştır. Backend tarafında Python ve FastAPI, model tarafında PyTorch, veri tarafında NumPy tabanlı dosya yapısı, arayüz tarafında ise HTML/CSS/JavaScript kullanılmaktadır. Demo arayüzü yerel sunucuda http://127.0.0.1:8000 adresinden açılır.", first_line=True)
    table_with_caption(
        doc,
        "Çizelge 2.1. Proje gereksinimleri",
        ["Gereksinim", "Açıklama"],
        [
            ["Platform", "Windows masaüstü geliştirme ortamı ve yerel web arayüzü"],
            ["Girdi", "7 duygu değeri, 24 önceki blendshape, 2 zaman değeri, 2 stil değeri"],
            ["Çıktı", "0-1 aralığında 24 blendshape değeri"],
            ["Model", "GRU tabanlı küçük zaman modeli; önceki prototip MLP yaklaşımından geliştirilmiştir"],
            ["Performans", "Gerçek zamanlı inference için düşük gecikmeli çalışma"],
            ["Kısıt", "Gerçek yüz verisi sınırlı olduğu için ilk eğitim sentetik veriyle yapılır"],
        ],
        [4.0, 11.0],
    )
    paragraph(doc, "Proje, seyrek gelen duygu güncellemeleri sırasında yüz ifadesinin ani sıçrama yapması veya tamamen sabit kalması problemini çözmeye çalışır. Mevcut basit eşleme yaklaşımlarına göre zaman bağlamını ve önceki yüz durumunu hesaba kattığı için daha doğal geçiş hedefler.", first_line=True)

    doc.add_page_break()
    heading(doc, "3", "TASARIM")
    heading(doc, "3.1", "Sistem Mimarisi", 2)
    paragraph(doc, "FaceRig sistemi dört ana parçadan oluşur: sentetik/işlenmiş veri üretimi, model eğitimi, model dışa aktarma ve kullanıcı arayüzü. Eğitim çıktısı checkpoint ve ONNX dosyası olarak saklanır; arayüz bu modeli kullanarak duygu girdilerinden blendshape sonuçlarını gösterir.", first_line=True)
    placeholder(doc, "Eğitim, inference ve UI bileşenleri mimarisi", "Şekil 3.1. FaceRig yazılım mimarisi")
    heading(doc, "3.2", "Model Girdi ve Çıktıları", 2)
    table_with_caption(
        doc,
        "Çizelge 3.1. Model girdi vektörü",
        ["Aralık", "İçerik", "Boyut"],
        [
            ["0-6", "angry, happy, sad, fear, surprise, disgust, neutral", "7"],
            ["7-30", "Önceki blendshape değerleri", "24"],
            ["31-32", "delta_time ve time_since_last_emotion_update", "2"],
            ["33-34", "Karakter/stil değerleri", "2"],
        ],
        [2.5, 9.5, 2.5],
    )
    placeholder(doc, "35 elemanlı input ve 24 elemanlı output gösterimi", "Şekil 3.2. Model girdi-çıktı yapısı")
    paragraph(doc, "Yeni hedef model GRU tabanlıdır. GRU, modelin yalnızca o anki girişe değil, önceki gizli duruma da bakmasını sağlar. Bu yaklaşım, duygu girdilerinin düzenli gelmediği durumlarda yüz davranışının daha tutarlı sürdürülmesi için uygundur.", first_line=True)
    code_block(doc, "Input_t + HiddenState_t-1\n        -> GRUCell\n        -> HiddenState_t\n        -> Output Head\n        -> 24 Blendshape Face State")
    heading(doc, "3.3", "UI/UX Tasarımı", 2)
    paragraph(doc, "UI/UX tarafı, modelin teknik durumunu hızlıca izlemeye ve duygu parametrelerini elle test etmeye odaklanır. Arayüzde inference kontrolleri, duygu slider'ları, step/play/reset komutları, blendshape değerleri, eğitim durumu ve loss grafikleri bulunur.", first_line=True)
    placeholder(doc, "Inference ekranı ekran görüntüsü", "Şekil 3.3. Duygu parametresi ve blendshape önizleme ekranı")
    placeholder(doc, "Training/Pipeline ekranı ekran görüntüsü", "Şekil 3.4. Canlı eğitim ve metrik izleme ekranı")

    doc.add_page_break()
    heading(doc, "4", "GELİŞTİRME")
    paragraph(doc, "Geliştirme süreci önce sentetik veri üretimiyle başlar. Gerçek veri bulunmadığında, duygu şablonları kullanılarak kontrollü blendshape hedefleri üretilir. Her sekans neutral başlangıçtan hareket eder, rastgele duygu güncellemeleri alır, yumuşak geçiş ve mikro hareket eklenir.", first_line=True)
    table_with_caption(
        doc,
        "Çizelge 4.1. Geliştirme bileşenleri",
        ["Bileşen", "Dosya/Klasör", "Görev"],
        [
            ["Sentetik veri", "src/facerig/synthetic", "Duygu şablonu, mikro hareket, constraint ve veri üretimi"],
            ["Model", "src/facerig/models/gru.py", "GRUCell tabanlı yüz durumu tahmini"],
            ["Eğitim", "src/facerig/training/train.py", "Dataset yükleme, train/validation ayrımı, checkpoint ve metrik kaydı"],
            ["UI", "src/facerig/ui/app.py", "FastAPI endpointleri, canlı eğitim durumu, inference servisleri"],
            ["Komutlar", "scripts/", "Veri üretme, eğitim, ONNX export ve UI başlatma"],
        ],
        [3.0, 4.5, 7.5],
    )
    paragraph(doc, "Model ileri geçişinde önce giriş vektörü projeksiyondan geçirilir, ardından GRU hücresi gizli durumu günceller. Output head, yüz durumundaki değişimi ve gate değerini üretir. Sonuç 0-1 aralığına sıkıştırılır.", first_line=True)
    code_block(doc, "projected = input_projection(values)\nnext_hidden = gru_cell(projected, hidden)\ndelta_raw, gate_raw = output_head(next_hidden).chunk(2, dim=-1)\nnext_face = clamp(previous_face + gate * delta, 0.0, 1.0)")
    paragraph(doc, "Projeyi çalıştırmak için tipik sıra aşağıdaki gibidir:", first_line=True)
    code_block(doc, ".\\.venv\\Scripts\\python.exe scripts\\generate_synthetic_data.py\n.\\.venv\\Scripts\\python.exe scripts\\train_model.py\n.\\.venv\\Scripts\\python.exe scripts\\export_onnx.py\n.\\.venv\\Scripts\\python.exe scripts\\run_ui.py")
    placeholder(doc, "Kod ekran görüntüsü veya çalışma çıktısı", "Şekil 4.1. Eğitim ve çalıştırma komutları ekran çıktısı")

    doc.add_page_break()
    heading(doc, "5", "TEST ve DOĞRULAMA")
    paragraph(doc, "Test ve doğrulama aşamasında hem modelin şekil/dimension doğruluğu hem de veri üretim kuralları kontrol edilir. Testler; input şekli, output aralığı, constraint bozulmaması, aynı seed ile tekrar üretilebilirlik, mini eğitim ve ONNX export kontrollerini kapsar.", first_line=True)
    table_with_caption(
        doc,
        "Çizelge 5.1. Test kapsamı",
        ["Test", "Amaç", "Beklenen Sonuç"],
        [
            ["Dataset shape", "X ve y boyutlarını kontrol etmek", "X=(N,35), y=(N,24)"],
            ["Output range", "Model çıktısını sınır içinde tutmak", "Tüm değerler 0-1 aralığında"],
            ["Constraint", "Çakışan blendshape çiftlerini kontrol etmek", "Smile/frown, wide/squint gibi çiftler sınırı aşmaz"],
            ["Mini training", "Eğitim döngüsünün çalıştığını görmek", "Loss hesaplanır ve checkpoint yazılır"],
            ["ONNX checker", "Export edilen modelin geçerli olduğunu görmek", "ONNX dosyası doğrulanır"],
            ["UI API", "Inference ve training endpointlerini kontrol etmek", "Beklenen JSON cevapları alınır"],
        ],
        [3.0, 6.0, 5.5],
    )
    paragraph(doc, "Testler aşağıdaki komutla çalıştırılır:", first_line=True)
    code_block(doc, ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests")
    placeholder(doc, "Test sonucu ekran görüntüsü", "Şekil 5.1. Unit/integration test çalıştırma sonucu")
    placeholder(doc, "Training loss grafiği", "Şekil 5.2. Eğitim ve validation loss grafiği")

    doc.add_page_break()
    heading(doc, "6", "SONUÇ")
    paragraph(doc, "Bu projede duygu parametrelerinden yüz blendshape değerleri üreten bir FaceRig çalışma alanı hazırlanmıştır. Sistem sentetik veri üretimi, GRU tabanlı model eğitimi, ONNX dışa aktarma ve FastAPI tabanlı arayüz parçalarını birlikte kullanır.", first_line=True)
    paragraph(doc, "Kişi 1 mesh, rig ve problemin tanımı tarafını; Kişi 2 UI/UX tasarımı tarafını üstlenmiştir. Model eğitimi, veri üretimi, deney akışı ve test doğrulama çalışmaları iki ekip üyesinin ortak sorumluluğundadır.", first_line=True)
    paragraph(doc, "Gelecek geliştirmelerde gerçek yüz videosundan MediaPipe Face Mesh/Face Landmarker ile veri çıkarılması, modelin gerçek veriyle fine-tune edilmesi, UI üzerinde daha kapsamlı performans grafikleri eklenmesi ve gerçek oyun motoru rig entegrasyonunun tamamlanması hedeflenmektedir.", first_line=True)

    doc.add_page_break()
    heading(doc, "", "KAYNAKLAR")
    refs = [
        '[1] Google AI Edge, "MediaPipe Face Landmarker." Available: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker. [Erişim tarihi: 18-Mayıs-2026].',
        '[2] PyTorch Foundation, "PyTorch Documentation." Available: https://pytorch.org/docs/stable/index.html. [Erişim tarihi: 18-Mayıs-2026].',
        '[3] FastAPI, "FastAPI Documentation." Available: https://fastapi.tiangolo.com/. [Erişim tarihi: 18-Mayıs-2026].',
        '[4] Open Neural Network Exchange, "ONNX Documentation." Available: https://onnx.ai/onnx/. [Erişim tarihi: 18-Mayıs-2026].',
        '[5] University of Bath, "IEEE Referencing Style Sheet." Available: https://www.bath.ac.uk/publications/library-guides-to-citing-referencing/attachments/ieee-style-guide.pdf. [Erişim tarihi: 18-Mayıs-2026].',
    ]
    for ref in refs:
        paragraph(doc, ref, space_after=4)


def main() -> None:
    doc = Document(str(TEMPLATE))
    clear_document(doc)
    style_document(doc)
    add_cover(doc)
    add_contents(doc)
    add_report(doc)
    doc.save(str(OUTPUT))
    print(OUTPUT)


if __name__ == "__main__":
    main()
