"""Builds the GlucoSight IRIS team deck. Assets live in ./img. Usage: python3 build_deck.py OUT.pptx"""
import os
import sys
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/deck/GlucoSight_IRIS.pptx"
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img") + "/"

# ---------- palette (brand: docs/brand/README.md) ----------
NAVY = "0B1F3A"; NAVY_CARD = "132B4D"; NAVY_DIM = "1E3A62"
PULSE = "FF4D5E"; CORAL = "FF6B4A"; TEAL = "00C2A8"; TEAL_INK = "0E7C73"
WHITE = "FFFFFF"; MUTED_D = "A9B8CC"; MUTED_L = "5B6B80"; LIGHT = "F4F7F6"; LINE_L = "DFE7E5"
GREEN = "1DB36B"; AMBER = "F5A524"; RED = "E5484D"

XB = "Plus Jakarta Sans ExtraBold"; SB = "Plus Jakarta Sans SemiBold"; MD = "Plus Jakarta Sans Medium"
RG = "Plus Jakarta Sans"; LT = "Plus Jakarta Sans Light"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def new_slide(bg):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    fade(s)
    return s


def fade(slide):
    tr = etree.SubElement(slide._element, qn("p:transition"), spd="med")
    etree.SubElement(tr, qn("p:fade"))


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def pic(slide, name, l, t, w=None, h=None, alpha=None, rot=0):
    p = slide.shapes.add_picture(IMG + name, Inches(l), Inches(t),
                                 Inches(w) if w else None, Inches(h) if h else None)
    if alpha is not None:
        blip = p._element.find(".//" + qn("a:blip"))
        etree.SubElement(blip, qn("a:alphaModFix"), amt=str(int(alpha * 100000)))
    if rot:
        p.rotation = rot
    return p


def shape(slide, kind, l, t, w, h, fill=None, line=None, alpha=None, radius=None, line_w=1.25, soft=False):
    sp = slide.shapes.add_shape(kind, Inches(l), Inches(t), Inches(w), Inches(h))
    style = sp._element.find(qn("p:style"))
    if style is not None:  # theme style adds a renderer-dependent shadow
        sp._element.remove(style)
    sp.shadow.inherit = False
    if fill:
        sp.fill.solid(); sp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            clr = sp._element.spPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
            etree.SubElement(clr, qn("a:alpha"), val=str(int(alpha * 100000)))
    else:
        sp.fill.background()
    if line:
        sp.line.color.rgb = rgb(line); sp.line.width = Pt(line_w)
    else:
        sp.line.fill.background()
    if radius is not None:
        sp.adjustments[0] = radius
    sp.text_frame.text = ""
    if soft:
        eff = sp._element.spPr.find(qn("a:effectLst"))
        sh = etree.SubElement(eff, qn("a:outerShdw"), blurRad="254000", dist="50800", dir="5400000",
                              algn="t", rotWithShape="0")
        etree.SubElement(etree.SubElement(sh, qn("a:srgbClr"), val=NAVY), qn("a:alpha"), val="9000")
    return sp


def text(slide, l, t, w, h, paras, size=18, font=RG, color=NAVY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.0, after=0, box=None):
    """paras: str | list of paragraphs; a paragraph is str or list of (text, {style}) runs."""
    tb = box or slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for run in runs:
            txt, st = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = st.get("font", font)
            f.size = Pt(st.get("size", size))
            f.color.rgb = rgb(st.get("color", color))
            f.italic = st.get("italic", False)
            f.bold = st.get("bold", False)
            if "spc" in st:
                r._r.get_or_add_rPr().set("spc", str(st["spc"]))
            if st.get("strike"):
                r._r.get_or_add_rPr().set("strike", "sngStrike")
    return tb


def label(slide, l, t, w, txt, color=TEAL, size=12, align=PP_ALIGN.LEFT):
    return text(slide, l, t, w, 0.3, [[(txt, {"spc": 300})]], size=size, font=SB, color=color, align=align)


def foot(slide, txt, dark=True, t=7.0):
    text(slide, 0.75, t, 11.8, 0.3, txt, size=10, font=RG, color=MUTED_D if dark else MUTED_L)


def pill(slide, l, t, w, txt, fg, bg=None, line=None, size=13, h=0.42):
    sp = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h, fill=bg, line=line, radius=0.5, line_w=1.25)
    text(slide, 0, 0, 0, 0, txt, size=size, font=SB, color=fg, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, box=sp)
    return sp


def person(slide, cx, top, color, scale=1.0):
    head = 0.5 * scale; bw = 0.92 * scale; bh = 0.62 * scale
    shape(slide, MSO_SHAPE.OVAL, cx - head / 2, top, head, head, fill=color)
    shape(slide, MSO_SHAPE.ROUND_2_SAME_RECTANGLE, cx - bw / 2, top + head + 0.07 * scale, bw, bh,
          fill=color, radius=0.5)


# =====================================================================
# 1 · Title
s = new_slide(NAVY)
pic(s, "motif.png", -0.9, 5.15, w=15.2)
pic(s, "mark-dark.png", 8.35, 0.95, w=4.4)
label(s, 0.75, 1.45, 7.5, "IRIS  ·  INNOVATIVE RESEARCH ON INTELLIGENT SYSTEMS")
text(s, 0.75, 1.85, 7.8, 1.4, "GlucoSight", size=92, font=XB, color=WHITE)
text(s, 0.75, 3.35, 7.2, 1.2, [[("Perkirakan gula darah setelah makan, ", {}),
                                ("cukup dengan ponsel.", {"color": TEAL})]],
     size=28, font=SB, color=WHITE, spacing=1.05)
text(s, 0.75, 4.6, 7, 0.4, "Laporan proyek  ·  November 2026", size=16, font=MD, color=MUTED_D)
notes(s, """[0:15] Pembuka singkat.
"Halo semua. Hari ini kami mau cerita tentang GlucoSight: apa produknya, sejauh mana sekarang, dan ke mana selanjutnya."
Langsung lanjut ke pertanyaan; jangan jelaskan logo dulu.""")

# 2 · Question
s = new_slide(NAVY)
pic(s, "motif.png", -0.9, 5.6, w=15.2, alpha=0.35)
text(s, 0.75, 1.75, 11.83, 2.6, [[("Siapa di sini yang punya", {})],
                                 [("keluarga", {"color": PULSE}), (" dengan diabetes?", {})]],
     size=60, font=XB, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.05)
pill(s, 5.17, 4.75, 3.0, "Angkat tangan sebentar", MUTED_D, line="3A5579", size=15, h=0.5)
notes(s, """[0:30] Tanyakan, lalu DIAM 3 detik. Biarkan orang mengangkat tangan.
"Siapa di sini yang punya keluarga — orang tua, kakek-nenek, om, tante — yang punya diabetes?"
Lihat ruangan, sebutkan: "Cukup banyak, ya." Lalu klik.""")

# 3 · Reveal: 1 in 9
s = new_slide(NAVY)
text(s, 0.75, 1.2, 7.2, 2.3, [[("1", {"color": PULSE}), (" dari ", {"color": WHITE, "size": 96}), ("9", {"color": PULSE})]],
     size=150, font=XB, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.75, 3.65, 6.6, 1.2, "orang dewasa Indonesia hidup dengan diabetes.", size=30, font=SB, color=WHITE, spacing=1.05)
text(s, 0.75, 5.0, 6.6, 0.5, [[("20,4 juta orang", {"font": SB, "color": WHITE}), ("  ·  terbanyak ke-5 di dunia", {})]],
     size=20, font=MD, color=MUTED_D)
for i in range(9):
    r, c = divmod(i, 3)
    person(s, 8.75 + c * 1.5, 1.05 + r * 1.75, PULSE if i == 4 else NAVY_DIM)
foot(s, "Sumber: IDF Diabetes Atlas, edisi ke-11 (2025); data 2024, usia 20–79 tahun.")
notes(s, """[0:30] "Satu dari sembilan orang dewasa di Indonesia hidup dengan diabetes. Itu 20,4 juta orang — terbanyak kelima di dunia."
"Jadi kalau tadi banyak yang angkat tangan, itu bukan kebetulan."
Sumber: IDF Diabetes Atlas 2025 (data 2024), dikutip juga di makalah kita.""")

# 4 · Ria
s = new_slide(NAVY)
pic(s, "bg-ria.jpg", 0, 0, w=13.333)
pill(s, 0.75, 1.0, 1.75, "KISAH NYATA", WHITE, bg=PULSE, size=12, h=0.38)
text(s, 2.7, 1.04, 4.5, 0.3, "Kompas, 13 April 2023", size=13, font=MD, color=MUTED_D)
text(s, 0.75, 1.65, 7.0, 2.2, [["“Kebahagiaanku"], ["ada di makanan.”"]], size=54, font=XB, color=WHITE, spacing=1.0)
text(s, 0.75, 3.85, 6.5, 0.4, "— Ria, 57 tahun, mantan pustakawan", size=18, font=MD, color=MUTED_D)
text(s, 0.75, 4.45, 6.0, 0.9, "“Dulu, aku kalau beli nasi padang selalu nambah 1,5 porsi.”",
     size=19, font=RG, color=WHITE, spacing=1.15)
shape(s, MSO_SHAPE.RECTANGLE, 0.75, 5.62, 0.7, 0.06, fill=PULSE)
text(s, 0.75, 5.85, 7.2, 1.0, [["Bagi Ria dan jutaan lainnya, setiap piring kini jadi pertanyaan:"],
                               [("Seberapa tinggi gula darahku nanti?", {"color": PULSE, "font": SB, "size": 22})]],
     size=17, font=MD, color=WHITE, spacing=1.15, after=4)
text(s, 9.6, 7.05, 3.0, 0.3, "Foto: Teguh S / Pexels", size=9, color=MUTED_D, align=PP_ALIGN.RIGHT)
notes(s, """[1:00] Ceritakan, jangan dibaca.
"Ini Ria, 57 tahun, mantan pustakawan. Kompas mewawancarainya tahun 2023. Motonya selama lebih dari 20 tahun: 'Kebahagiaanku ada di makanan.' Kalau beli nasi padang, selalu nambah setengah porsi."
"Sekarang Ria hidup dengan diabetes tipe 2. Dan bagi orang seperti Ria, makan tidak lagi sederhana. Setiap piring jadi pertanyaan: kalau aku makan ini, gula darahku naik seberapa?"
Sumber: kompas.id/artikel/manis-di-awal-derita-di-akhir""")

# 5 · Silent problem
s = new_slide(NAVY)
text(s, 0.75, 0.7, 11.8, 0.8, "Diabetes sering datang diam-diam.", size=40, font=XB, color=WHITE)
text(s, 0.75, 1.5, 11.8, 0.4, "Dari sekitar 30,5 juta orang Indonesia (usia 15+) yang mengidap diabetes:", size=18, font=MD, color=MUTED_D)
rows = [(11.83, NAVY_DIM, "100%", "30,5 juta orang"),
        (11.83 * 0.19, CORAL, "19%", "sadar bahwa dirinya mengidap diabetes"),
        (11.83 * 0.09, PULSE, "9%", "gula darahnya terkendali")]
for i, (w, col, big, cap) in enumerate(rows):
    y = 2.3 + i * 1.4
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, y, w, 1.1, fill=col, radius=0.12)
    if i == 0:
        text(s, 1.1, y, 10, 1.1, [[(big + "  ", {"font": XB, "size": 40}), (cap, {"font": SB})]],
             size=22, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    else:
        text(s, 0.75 + w + 0.35, y, 9, 1.1, [[(big + "  ", {"font": XB, "size": 40, "color": col}), (cap, {"font": SB})]],
             size=22, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
foot(s, "Sumber: Kemenkes, Survei Kesehatan Indonesia (SKI) 2023, via Tempo Data, 19 November 2026.")
notes(s, """[0:40] "Masalahnya, diabetes sering datang diam-diam. Dari sekitar 30 juta pengidap, hanya 19 persen yang sadar. Dan yang gula darahnya benar-benar terkendali cuma 9 persen."
"Artinya, yang tahu pun masih kesulitan mengendalikan. Kenapa sulit? Tiga alasan." (klik)""")

# 6 · Three problems
s = new_slide(NAVY)
text(s, 0.75, 0.7, 11.8, 0.8, "Kenapa mengendalikan makan itu sulit?", size=40, font=XB, color=WHITE)
cards = [
    ("01", "Efeknya baru terasa setelah makan",
     "Gula darah naik 1–2 jam kemudian. Saat itu, makanannya sudah terlanjur masuk.", "60–120 menit"),
    ("02", "Alat pemantaunya mahal",
     "Sensor CGM sekitar Rp 1,4 juta per 14 hari. Satu glukometer saja setara 5–7 hari upah pegawai pemerintah bergaji terendah.",
     "Rp 1,4 juta"),
    ("03", "Belum kenal piring kita",
     "Alat prediksi gula darah yang ada belum dirancang untuk hidangan Indonesia — rendang, pecel, gulai daun singkong.",
     "Rendang = ?"),
]
for i, (num, head, body, hero) in enumerate(cards):
    x = 0.75 + i * 4.04
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.85, 3.75, 4.85, fill=NAVY_CARD, radius=0.06)
    text(s, x + 0.4, 2.15, 3.0, 0.7, num, size=40, font=XB, color=CORAL)
    text(s, x + 0.4, 2.95, 3.0, 0.9, head, size=22, font=SB, color=WHITE, spacing=1.05)
    text(s, x + 0.4, 3.95, 2.95, 1.6, body, size=15, font=RG, color=MUTED_D, spacing=1.2)
    shape(s, MSO_SHAPE.RECTANGLE, x + 0.4, 5.6, 2.95, 0.02, fill="2C4A72")
    text(s, x + 0.4, 5.75, 3.0, 0.6, hero, size=26, font=XB, color=PULSE)
foot(s, "Harga sensor: FreeStyle Libre 2 di Tokopedia (Nov 2026). Glukometer: Ramadaniati dkk., PLOS ONE (2024).")
notes(s, """[0:40] Satu kalimat per kartu.
01 "Efek makanan baru kelihatan satu-dua jam kemudian. Saat itu sudah telat untuk memilih."
02 "Alat yang bisa menunjukkan efek itu, sensor CGM, harganya sekitar 1,4 juta per dua minggu. Bahkan glukometer biasa setara 5–7 hari gaji pegawai bergaji terendah."
03 "Dan alat prediksi yang ada belum dirancang untuk makanan kita."
Transisi: "Dari situ GlucoSight lahir." (klik)""")

# 7 · Meet GlucoSight
s = new_slide(LIGHT)
shape(s, MSO_SHAPE.OVAL, 7.3, -1.2, 9.6, 9.6, fill="DDF3EF")
pic(s, "phone-01-landing.png", 6.95, 1.05, h=6.1)
pic(s, "phone-04-result.png", 9.35, 0.45, h=6.75)
pic(s, "mark-light.png", 0.62, 0.95, w=1.0)
label(s, 0.75, 2.0, 5, "KENALKAN", color=TEAL_INK)
text(s, 0.75, 2.35, 6.4, 1.1, "GlucoSight", size=64, font=XB, color=NAVY)
text(s, 0.75, 3.5, 6.2, 1.3, [["Foto makananmu."], [("Lihat gula darahmu 1–2 jam lagi.", {"color": TEAL_INK})]],
     size=28, font=SB, color=NAVY, spacing=1.08)
for j, (w, t) in enumerate([(2.15, "Bahasa Indonesia"), (2.15, "Tanpa wajib CGM"), (2.3, "Makanan Indonesia")]):
    pill(s, 0.75 + [0, 2.3, 4.6][j], 5.05, w, t, TEAL_INK, bg="E2F3F0", size=13)
text(s, 0.75, 5.85, 6.0, 0.8, "Cukup ponsel dan glukometer. Berjalan di browser, tanpa instal aplikasi.",
     size=16, font=MD, color=MUTED_L, spacing=1.15)
notes(s, """[0:30] "Kenalkan, GlucoSight. Idenya sederhana: foto makananmu, lalu lihat perkiraan gula darahmu satu dan dua jam setelah makan."
"Bahasa Indonesia, makanan Indonesia, dan tidak wajib pakai sensor mahal. Cukup ponsel dan glukometer — bahkan tidak perlu instal aplikasi, jalan di browser."
Tunjuk layar kanan: "Ini hasilnya: perkiraan 60 menit dan 120 menit." """)

# 8 · Three steps, four teams
s = new_slide(LIGHT)
text(s, 0.75, 0.55, 11.8, 0.8, "Tiga langkah, empat tim.", size=40, font=XB, color=NAVY)
text(s, 0.75, 1.3, 11.8, 0.4, [[("Setiap langkah dibangun satu tim. ", {}),
                                ("Tim Integration", {"font": SB, "color": NAVY}),
                                (" menyatukan semuanya jadi satu aplikasi.", {})]],
     size=17, font=MD, color=MUTED_L)
steps = [
    ("1", "Gula darah sekarang", "Dari glukometer, CGM, atau scan jari dengan kamera.",
     "Tim Contact PPG", "B4232F", "FFE6E3", "phone-02b-meter.png"),
    ("2", "Foto makanan", "AI menamai hidangannya; gizinya diambil dari tabel resmi Kemenkes (TKPI).",
     "Tim CV + NLP", "9A5B00", "FFF0D6", "phone-03-confirm.png"),
    ("3", "Prediksi 1 & 2 jam", "Perkiraan gula darah 60 dan 120 menit setelah suapan pertama.",
     "Tim Forecasting", TEAL_INK, "DDF3EF", "phone-04-result.png"),
]
for i, (n, head, body, team, fg, bg, img) in enumerate(steps):
    x = 0.75 + i * 4.04
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.0, 3.75, 6.0, fill=WHITE, line=LINE_L, radius=0.05, line_w=1, soft=True)
    c = shape(s, MSO_SHAPE.OVAL, x + 0.35, 2.3, 0.5, 0.5, fill=NAVY)
    text(s, 0, 0, 0, 0, n, size=16, font=XB, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, box=c)
    text(s, x + 1.0, 2.3, 2.65, 0.5, head, size=18, font=SB, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.35, 2.95, 3.1, 0.85, body, size=14, font=RG, color=MUTED_L, spacing=1.15)
    pill(s, x + 0.35, 3.85, 1.95 if i else 2.1, team, fg, bg=bg, size=12, h=0.36)
    pic(s, img, x + (3.75 - 2.9) / 2, 4.35, w=2.9)
    if i < 2:
        a = shape(s, MSO_SHAPE.OVAL, x + 3.75 + 0.145 - 0.21, 2.34, 0.42, 0.42, fill=WHITE, line=LINE_L, line_w=1)
        text(s, 0, 0, 0, 0, "→", size=14, font=SB, color=TEAL_INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, box=a)
notes(s, """[1:00] Jelaskan alurnya dari sisi pengguna, sebut timnya.
1 "Pertama, gula darah sekarang: dari glukometer, CGM, atau scan jari pakai kamera — itu kerja Tim Contact PPG."
2 "Kedua, foto makanan. AI menamai hidangannya, lalu nilai gizinya diambil dari tabel resmi Kemenkes. Itu Tim CV dan NLP."
3 "Ketiga, prediksi gula darah 1 dan 2 jam setelah makan — Tim Forecasting."
"Dan Tim Integration yang menyatukan semuanya jadi satu aplikasi. Daripada saya jelaskan, langsung kita coba." (klik)""")

# 9 · Live demo
s = new_slide(TEAL)
shape(s, MSO_SHAPE.OVAL, -2.2, 3.9, 6.5, 6.5, fill=WHITE, alpha=0.12)
pic(s, "phone-03-confirm.png", 8.55, 0.25, h=7.4, rot=5)
d = shape(s, MSO_SHAPE.OVAL, 0.8, 1.72, 0.42, 0.42, fill=PULSE)
shape(s, MSO_SHAPE.OVAL, 0.68, 1.6, 0.66, 0.66, fill=PULSE, alpha=0.25)
text(s, 1.5, 1.6, 5, 0.65, [[("LIVE", {"spc": 400})]], size=26, font=XB, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.75, 2.35, 8, 1.9, "Demo", size=120, font=XB, color=NAVY)
text(s, 0.75, 4.25, 7.3, 0.6, "Skenario: makan siang nasi padang.", size=24, font=SB, color=NAVY)
for j, t in enumerate(["Gula darah 118 mg/dL", "Foto piring", "Lihat prediksi"]):
    y = 5.2 + j * 0.55
    c = shape(s, MSO_SHAPE.OVAL, 0.75, y, 0.4, 0.4, fill=NAVY)
    text(s, 0, 0, 0, 0, str(j + 1), size=13, font=XB, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, box=c)
    text(s, 1.35, y, 6, 0.4, t, size=18, font=MD, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
notes(s, """[2:00] DEMO LANGSUNG DI PONSEL (teman satu tim yang pegang).
Siapkan SEBELUM presentasi: backend (uvicorn) + frontend (npm run dev:phone) berjalan, ponsel di Wi-Fi yang sama, sudah login, kunci Gemini aktif, foto nasi padang siap di galeri.
Alur: 1) Pilih Glukometer, isi 118  2) Foto/galeri nasi padang → tunjukkan item 'Dari foto' dan item yang perlu dipilih  3) Lihat prediksi T+60 dan T+120 beserta rentangnya.
Kalimat kunci saat item ditanya: "Kalau aplikasi tidak yakin, dia bertanya, bukan asal tebak."
JIKA GAGAL: klik ke slide cadangan berikutnya (tersembunyi) dan jelaskan dari tangkapan layar.""")

# 9b · Hidden backup
s = new_slide(LIGHT)
if not os.environ.get("SHOW_HIDDEN"):
    s._element.set("show", "0")
text(s, 0.75, 0.5, 11.8, 0.7, "Cadangan demo: alur di aplikasi", size=32, font=XB, color=NAVY)
text(s, 0.75, 1.15, 11.8, 0.4, "Tampilan asli aplikasi. Angka pada layar adalah data contoh.", size=15, font=MD, color=MUTED_L)
shots = [("phone-02b-meter.png", "1 · Isi gula darah"), ("phone-03-confirm.png", "2 · Foto dikenali"),
         ("phone-03b-guess.png", "3 · Ragu? Pengguna memilih"), ("phone-04-result.png", "4 · Prediksi 1 & 2 jam")]
for i, (img, cap) in enumerate(shots):
    x = 0.85 + i * 3.0
    pic(s, img, x, 1.6, h=5.1)
    text(s, x, 6.75, 2.7, 0.4, cap, size=14, font=SB, color=NAVY, align=PP_ALIGN.CENTER)
notes(s, "Slide tersembunyi: hanya dipakai jika demo langsung gagal. Ceritakan alurnya dari kiri ke kanan.")

# 10 · Traffic light
s = new_slide(LIGHT)
text(s, 0.75, 0.55, 11.8, 0.8, "Di mana kita sekarang?", size=40, font=XB, color=NAVY)
text(s, 0.75, 1.3, 11.8, 0.4, "Jujur, per bagian. Setiap hasil diadu dengan tebakan sederhana.", size=17, font=MD, color=MUTED_L)
tl = [
    (GREEN, "BERHASIL", "Prediksi gula darah", "Tim Forecasting",
     "Lebih akurat dari tebakan sederhana pada pasien yang belum pernah dilihat model. Metodenya juga lolos saat diuji di 100 pasien diabetes tipe 2 di Shanghai.",
     "23/25", "uji dimenangkan"),
    (AMBER, "SEBAGIAN", "Foto makanan", "Tim CV + NLP",
     "Aplikasi yakin pada ±6 dari 10 makanan, dan saat yakin, 9 dari 10 benar. Sisanya pengguna memilih dari saran — tidak asal tebak.",
     "9/10", "benar saat yakin"),
    (RED, "BELUM BISA", "Gula darah dari scan jari", "Tim Contact PPG",
     "Detak jantung dari kamera akurat (rata-rata meleset 3,8 bpm vs EKG). Gula darahnya belum lebih baik dari menebak rata-rata, jadi ditampilkan sebagai rentang kasar.",
     "±25", "mg/dL, rentang kasar"),
]
for i, (col, tag, head, team, body, hero, cap) in enumerate(tl):
    y = 1.95 + i * 1.72
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, y, 11.83, 1.55, fill=WHITE, line=LINE_L, radius=0.1, line_w=1, soft=True)
    shape(s, MSO_SHAPE.OVAL, 1.0, y + 0.28, 1.0, 1.0, fill=col, alpha=0.18)
    shape(s, MSO_SHAPE.OVAL, 1.18, y + 0.46, 0.64, 0.64, fill=col)
    text(s, 2.35, y + 0.2, 3.5, 0.3, [[(tag, {"spc": 250})]], size=11, font=XB, color=col)
    text(s, 2.35, y + 0.47, 6.6, 0.45, [[(head, {}), ("   " + team, {"font": MD, "size": 13, "color": MUTED_L})]],
         size=21, font=SB, color=NAVY)
    text(s, 2.35, y + 0.92, 7.0, 0.6, body, size=12.5, font=RG, color=MUTED_L, spacing=1.12)
    text(s, 9.55, y + 0.2, 2.8, 0.75, hero, size=40, font=XB, color=col, align=PP_ALIGN.RIGHT)
    text(s, 9.55, y + 0.98, 2.8, 0.35, cap, size=12, font=MD, color=MUTED_L, align=PP_ALIGN.RIGHT)
foot(s, "Sumber: makalah GlucoSight (2026), Bagian 4. Tebakan sederhana = gula darah sekarang + rata-rata kenaikan setelah makan.", dark=False, t=7.12)
notes(s, """[1:30] Tiap ketua tim membacakan barisnya (±20 detik).
HIJAU, Forecasting: "Prediksi kami lebih akurat daripada tebakan sederhana — menang di 23 dari 25 uji, pada pasien yang tidak pernah dilihat model. Saat metodenya diulang pada 100 pasien diabetes di Shanghai, hasilnya juga lolos."
KUNING, CV+NLP: "Dari foto, aplikasi yakin pada kira-kira 6 dari 10 makanan, dan saat yakin, 9 dari 10 benar. Yang ragu, pengguna memilih sendiri."
MERAH, Contact PPG: "Kamera ponsel bisa membaca detak jantung dengan akurat. Tapi gula darah dari kamera belum bisa — hasilnya tidak lebih baik dari menebak rata-rata. Jadi aplikasi jujur: menampilkannya sebagai rentang kasar dan menyarankan glukometer."
Jangan sebut angka Clarke Zone A (lihat docs/METRICS.md §8).""")

# 11 · What we learned
s = new_slide(LIGHT)
text(s, 0.75, 0.55, 11.8, 0.8, "Kami ganti arah saat data bilang begitu.", size=40, font=XB, color=NAVY)
label(s, 0.75, 1.65, 4, "DULU", color=MUTED_L)
label(s, 6.35, 1.65, 4, "SEKARANG", color=TEAL_INK)
pivots = [
    ("Menebak gram karbohidrat langsung dari foto", "Foto hanya menamai hidangan; gizinya dari tabel resmi Kemenkes"),
    ("Kolom teks bebas untuk mencatat makan", "Pilih hidangan dan porsi: lebih cepat, lebih pasti"),
    ("Angka yang terlihat bagus", "Setiap hasil diadu dulu dengan tebakan sederhana"),
]
for i, (old, new) in enumerate(pivots):
    y = 2.1 + i * 1.45
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, y, 4.95, 1.15, fill="E9EEED", radius=0.15)
    text(s, 1.05, y, 4.4, 1.15, [[(old, {"strike": True})]], size=17, font=MD, color=MUTED_L, anchor=MSO_ANCHOR.MIDDLE, spacing=1.1)
    a = shape(s, MSO_SHAPE.OVAL, 5.8, y + 0.355, 0.44, 0.44, fill=NAVY)
    text(s, 0, 0, 0, 0, "→", size=14, font=SB, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, box=a)
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 6.35, y, 6.23, 1.15, fill=WHITE, line=TEAL, radius=0.15, line_w=1.5, soft=True)
    text(s, 6.65, y, 5.7, 1.15, new, size=18, font=SB, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, spacing=1.1)
text(s, 0.75, 6.55, 11.8, 0.5, [[("Hasil negatif juga hasil. ", {"font": SB, "color": NAVY}),
                                 ("Yang tidak berhasil kami laporkan apa adanya.", {})]], size=17, font=MD, color=MUTED_L)
notes(s, """[0:40] Opsional — lewati jika waktu mepet.
"Satu hal yang kami pelajari: kami harus berani ganti arah. Dulu kami mencoba menebak gram karbohidrat langsung dari foto; sekarang foto cukup untuk menamai hidangan, gizinya dari tabel Kemenkes."
"Kami juga belajar bahwa angka yang terlihat bagus bisa menipu, jadi setiap hasil harus menang dulu melawan tebakan sederhana."
"Dan yang tidak berhasil — seperti gula darah dari kamera — kami laporkan apa adanya." """)

# 12 · Roadmap
s = new_slide(LIGHT)
text(s, 0.75, 0.55, 11.8, 0.8, "Yang berikutnya", size=40, font=XB, color=NAVY)
text(s, 0.75, 1.3, 11.8, 0.4, "Dari prototipe ke data orang Indonesia.", size=17, font=MD, color=MUTED_L)
bar = shape(s, MSO_SHAPE.RECTANGLE, 0.95, 2.42, 11.4, 0.07, fill=CORAL)
bar.fill.gradient(); bar.fill.gradient_angle = 0
bar.fill.gradient_stops[0].color.rgb = rgb(PULSE); bar.fill.gradient_stops[1].color.rgb = rgb(TEAL)
cols = [
    (0.75, 3.55, PULSE, "SEKARANG · NOV 2026", "Prototipe berjalan",
     ["Aplikasi jalan di ponsel lewat browser", "Draf makalah siap"]),
    (4.75, 3.55, CORAL, "DESEMBER 2026", "Makalah direview",
     ["Hasil tiap bagian diperiksa reviewer", "Kode dan rekaman demo disiapkan untuk reviewer"]),
    (8.75, 3.85, TEAL, "BERIKUTNYA", "Data dari Indonesia",
     ["Foto, scan jari, dan glukometer dari orang yang sama", "Uji foto nasi campur",
      "Izin tabel gizi TKPI dari Kemenkes", "Ukur porsi dengan benar"]),
]
for x, w, col, tag, head, items in cols:
    shape(s, MSO_SHAPE.OVAL, x + 0.05, 2.27, 0.38, 0.38, fill=WHITE, line=col, line_w=4)
    text(s, x, 2.95, w, 0.3, [[(tag, {"spc": 250})]], size=11, font=XB, color=TEAL_INK if col == TEAL else col)
    text(s, x, 3.3, w, 0.5, head, size=24, font=SB, color=NAVY)
    text(s, x, 3.95, w, 2.0, [[("•  ", {"color": col, "font": XB}), (t, {})] for t in items],
         size=15, font=RG, color=MUTED_L, spacing=1.1, after=6)
band = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, 6.25, 11.83, 0.8, fill=NAVY, radius=0.25)
text(s, 0, 0, 0, 0, [[("Tujuan jangka panjang:  ", {"color": TEAL, "font": XB}),
                      ("prediksi yang teruji pada orang Indonesia, dengan makanan Indonesia.", {})]],
     size=17, font=SB, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, box=band)
notes(s, """[0:50] "Sekarang prototipenya sudah jalan di ponsel dan draf makalah sudah siap. Desember, makalahnya direview."
"Langkah besar berikutnya: data dari orang Indonesia sendiri. Selama ini model belajar dari data publik luar negeri — Amerika dan Shanghai. Kami butuh foto makanan, scan jari, dan hasil glukometer dari orang yang sama, supaya bisa menguji semuanya dari ujung ke ujung."
"Juga: menguji foto nasi campur, minta izin resmi pakai tabel gizi Kemenkes, dan mengukur porsi dengan benar." """)

# 13 · Close
s = new_slide(NAVY)
pic(s, "bg-close.jpg", 0, 0, w=13.333)
pic(s, "mark-dark.png", 6.17, 0.55, w=1.0)
text(s, 0.5, 1.6, 12.33, 2.3, [["Untuk Ria —"], [("dan keluarga yang tadi Anda pikirkan.", {"color": "FF8A80"})]],
     size=42, font=XB, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.08)
label(s, 0.75, 4.35, 11.83, "TIM GLUCOSIGHT  ·  IRIS", align=PP_ALIGN.CENTER)
text(s, 0.75, 4.75, 11.83, 0.9, [
    "Muhammad Naufal Aulia  ·  Shahnaz Fatharani Azhima  ·  I Wayan Satya Dharma Sadhana  ·  Ashif Dyan Armawan",
    "Evia Ayu Damarani  ·  Mahad Madani Rafan  ·  Ryan Zufar Ahmadi"], size=15, font=MD, color=WHITE,
     align=PP_ALIGN.CENTER, spacing=1.3)
text(s, 0.75, 5.85, 11.83, 0.5, "Terima kasih  ·  Tanya jawab", size=22, font=SB, color=WHITE, align=PP_ALIGN.CENTER)
text(s, 0.75, 6.95, 11.83, 0.3, "Prototipe riset, bukan alat medis.   ·   Foto: 3enn / Pexels", size=10, color=MUTED_D,
     align=PP_ALIGN.CENTER)
notes(s, """[0:30] Pelan. Kembali ke pembuka.
"Kami mulai dengan pertanyaan: siapa yang punya keluarga dengan diabetes. GlucoSight kami bangun untuk Ria — dan untuk keluarga yang tadi Anda pikirkan."
"Terima kasih. Kami buka untuk pertanyaan." """)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
