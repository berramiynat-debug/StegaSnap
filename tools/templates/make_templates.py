#!/usr/bin/env python3
"""
BLACKGLASS - fictional template generator (COMP 4360)

Generates screen and paper templates filled with FICTIONAL personal data,
plus exact ground truth (text lines, bounding boxes, sensitive targets) for
every image. The team photographs these templates (screens shown on a
monitor/laptop/phone, papers printed) to build the E1-E3 dataset.

Usage:
    python make_templates.py --out templates_out --per-template 5 --seed 42
    python make_templates.py --out templates_out --types email_view,invoice --debug-overlay

Outputs (inside --out):
    screens/<template_id>.png        1920x1080 screen mockups (show full-screen and photograph)
    papers/<template_id>.png         A4 @ 200 dpi documents / ID badges @ 300 dpi
    print/papers_for_print.pdf       all paper templates ready to print (badges tiled at true size)
    ground_truth/<template_id>.json  lines, bboxes and sensitive targets (pixel coords of the PNG)
    debug/<template_id>.png          optional overlay (blue = line, red = sensitive target)
    templates_manifest.csv           one row per template image (sha256, seed, counts ...)

All personal data is fictional:
    * e-mails use the reserved example.com / example.org / example.net domains
    * T.C. numbers are 11 digits with a deliberately INVALID checksum
    * phone numbers use a 0xx subscriber block that is not assigned to subscribers
    * institutions and companies are invented
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from faker import Faker
from faker.providers.date_time import change_year
from PIL import Image, ImageDraw, ImageFont

GENERATOR_VERSION = "1.0.0"

# --------------------------------------------------------------------------------------
# Fonts (Turkish characters need a real TTF; matplotlib ships DejaVu on every platform)
# --------------------------------------------------------------------------------------
FONT_NAMES = {
    "regular": ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf", "segoeui.ttf"],
    "bold": ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf", "segoeuib.ttf"],
    "mono": ["DejaVuSansMono.ttf", "consola.ttf", "LiberationMono-Regular.ttf", "cour.ttf"],
}


def _font_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        import matplotlib

        dirs.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    dirs += [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/TTF"),
        Path("C:/Windows/Fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/System/Library/Fonts"),
    ]
    return dirs


@lru_cache(maxsize=None)
def font_path(style: str) -> str:
    for d in _font_dirs():
        for name in FONT_NAMES[style]:
            p = d / name
            if p.is_file():
                return str(p)
    sys.exit(
        f"[error] No TTF font found for style '{style}'. Install matplotlib "
        f"(pip install matplotlib) - it ships DejaVu fonts with Turkish characters."
    )


@lru_cache(maxsize=None)
def get_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path(style), size)


# --------------------------------------------------------------------------------------
# Canvas: draws text and records ground truth at the same time
# --------------------------------------------------------------------------------------
def union_bbox(boxes: list[list[int]]) -> list[int]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


class Canvas:
    def __init__(self, width: int, height: int, bg: tuple[int, int, int]):
        self.img = Image.new("RGB", (width, height), bg)
        self.draw = ImageDraw.Draw(self.img)
        self.lines: list[dict] = []

    # ---- low level -------------------------------------------------------------------
    def measure(self, text: str, size: int, style: str = "regular") -> tuple[int, int]:
        b = self.draw.textbbox((0, 0), text, font=get_font(style, size))
        return b[2] - b[0], b[3] - b[1]

    def write(self, x: int, y: int, text: str, size: int, style: str = "regular", color=(20, 20, 20)) -> list[int]:
        f = get_font(style, size)
        self.draw.text((x, y), text, font=f, fill=color)
        return [int(v) for v in self.draw.textbbox((x, y), text, font=f)]

    def rect(self, box, fill=None, outline=None, width: int = 1, radius: int = 0):
        if radius:
            self.draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
        else:
            self.draw.rectangle(box, fill=fill, outline=outline, width=width)

    def hline(self, x1: int, x2: int, y: int, color, width: int = 1):
        self.draw.line([(x1, y), (x2, y)], fill=color, width=width)

    # ---- ground-truth aware helpers -------------------------------------------------
    def add_line(self, segments: list[dict]):
        """segments: [{'text', 'bbox', 'field', 'sensitive'}] drawn on one visual line."""
        segments = [s for s in segments if s["text"]]
        if not segments:
            return
        self.lines.append(
            {
                "line_id": len(self.lines),
                "text": " ".join(s["text"] for s in segments),
                "bbox": union_bbox([s["bbox"] for s in segments]),
                "targets": [
                    {"field": s["field"], "text": s["text"], "bbox": s["bbox"]} for s in segments if s.get("sensitive")
                ],
            }
        )

    def text_line(self, x, y, text, size, style="regular", color=(20, 20, 20), field="text", sensitive=False):
        bbox = self.write(x, y, text, size, style, color)
        self.add_line([{"text": text, "bbox": bbox, "field": field, "sensitive": sensitive}])
        return bbox

    def kv(self, x, y, label, value, size, field, sensitive=True, value_x=None, gap=12,
           label_style="bold", value_style="regular", label_color=(60, 60, 60), value_color=(15, 15, 15)):
        lb = self.write(x, y, label, size, label_style, label_color)
        vx = value_x if value_x is not None else lb[2] + gap
        vb = self.write(vx, y, value, size, value_style, value_color)
        self.add_line(
            [
                {"text": label, "bbox": lb, "field": "label", "sensitive": False},
                {"text": value, "bbox": vb, "field": field, "sensitive": sensitive},
            ]
        )
        return vb

    def wrap(self, text: str, size: int, max_width: int, style: str = "regular") -> list[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if self.measure(cand, size, style)[0] <= max_width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def fit(self, text: str, size: int, max_width: int, style: str = "regular") -> str:
        if self.measure(text, size, style)[0] <= max_width:
            return text
        while text and self.measure(text + "…", size, style)[0] > max_width:
            text = text[:-1]
        return text + "…"


# --------------------------------------------------------------------------------------
# Fictional data
# --------------------------------------------------------------------------------------
TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")

CITIES = {
    "İzmir": ["Bornova", "Karşıyaka", "Buca", "Konak", "Bayraklı", "Çiğli"],
    "İstanbul": ["Kadıköy", "Beşiktaş", "Üsküdar", "Şişli", "Bakırköy", "Ataşehir"],
    "Ankara": ["Çankaya", "Keçiören", "Yenimahalle", "Etimesgut"],
    "Zonguldak": ["Merkez", "Ereğli", "Çaycuma", "Devrek"],
    "Bursa": ["Nilüfer", "Osmangazi", "Yıldırım"],
}
NEIGHBOURHOODS = ["Atatürk", "Cumhuriyet", "Yeşilova", "Kazımdirik", "Mavişehir", "Barbaros", "Fevzipaşa",
                  "Gazi", "İnönü", "Yenidoğan", "Erzene", "Çamlık", "Güzelyalı", "Bahçelievler"]
STREETS = ["Lale", "Menekşe", "Zeytin", "Çınar", "Gül", "Defne", "Papatya", "Ihlamur", "Kardelen",
           "Sedir", "Begonya", "Akasya", "Nergis", "Mimoza"]
STREET_TYPES = ["Sokak", "Caddesi", "Bulvarı"]

UNIVERSITY = "ÖRNEK TEKNİK ÜNİVERSİTESİ"
DEPARTMENTS = ["Bilgisayar Mühendisliği", "Elektrik-Elektronik Mühendisliği", "Endüstri Mühendisliği",
               "Yazılım Mühendisliği", "İşletme", "Mimarlık", "Psikoloji"]
COMPANIES = ["Kuzey Ufuk Yazılım A.Ş.", "Mavi Liman Lojistik Ltd. Şti.", "Ege Kristal Danışmanlık A.Ş.",
             "Pusula Vadi Teknoloji A.Ş.", "Yıldız Koru Gıda San. Ltd. Şti.", "Defne Bulut Bilişim A.Ş."]
STAFF_DEPTS = ["İnsan Kaynakları", "Finans", "Ar-Ge", "Satış", "Bilgi İşlem", "Hukuk", "Pazarlama"]
TITLES = ["Uzman", "Kıdemli Uzman", "Mühendis", "Takım Lideri", "Analist", "Stajyer", "Müdür Yardımcısı"]
RELATIONS = ["Anne", "Baba", "Kardeş", "Eş", "Amca", "Teyze"]
SERVICES = ["Yazılım danışmanlık hizmeti", "Bulut sunucu kiralama (aylık)", "Teknik destek paketi",
            "Lisans yenileme bedeli", "Eğitim ve kurulum hizmeti", "Veri yedekleme hizmeti",
            "Web sitesi bakım hizmeti", "Ağ altyapı kontrolü"]
SUBJECTS = ["Kayıt yenileme belgeleri", "Toplantı notları ve ekler", "Fatura bilgileri hk.",
            "Staj başvurusu - eksik evraklar", "Şifre sıfırlama talebi", "Proje teslim tarihi",
            "Kargo adresi güncellemesi", "Bordro bilgilendirmesi", "Sözleşme taslağı", "Etkinlik katılım formu"]
MAIL_DOMAINS = ["example.com", "example.org", "example.net"]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", ".", s.translate(TR_MAP).lower()).strip(".")


def fictional_tc(rng: random.Random) -> str:
    """11-digit number shaped like a T.C. no but with a deliberately invalid 10th check digit."""
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    bad10 = (d10 + rng.randint(1, 9)) % 10          # guaranteed != valid digit
    d11 = (sum(d) + bad10) % 10
    return "".join(map(str, d)) + str(bad10) + str(d11)


def fictional_phone(rng: random.Random) -> str:
    # Turkish mobile subscriber numbers do not start with 0 -> 0xx block is unassigned.
    return f"0 (5{rng.randint(0, 5)}{rng.randint(0, 9)}) 0{rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def fictional_address(rng: random.Random) -> str:
    city = rng.choice(list(CITIES))
    return (f"{rng.choice(NEIGHBOURHOODS)} Mah. {rng.choice(STREETS)} {rng.choice(STREET_TYPES)} "
            f"No: {rng.randint(1, 180)} D: {rng.randint(1, 24)} {rng.choice(CITIES[city])}/{city}")


# Birth dates are drawn relative to this day. Faker's own date_of_birth() uses the computer's
# current date, so the same seed would give other images on another day. The frozen set was
# generated on 2026-12-08; --today changes the value.
REFERENCE_TODAY = date(2026, 12, 8)


def birth_date(fake: Faker, minimum_age: int = 18, maximum_age: int = 62) -> date:
    """Same draw as Faker's date_of_birth(), with REFERENCE_TODAY instead of the current date."""
    start = change_year(REFERENCE_TODAY, -(maximum_age + 1))
    end = change_year(REFERENCE_TODAY, -minimum_age)
    dob = fake.date_time_ad(start_datetime=start, end_datetime=end).date()
    return dob if dob != start else dob + timedelta(days=1)


def make_person(fake: Faker, rng: random.Random) -> dict:
    first, last = fake.first_name(), fake.last_name()
    return {
        "name": f"{first} {last}",
        "first": first,
        "last": last,
        "tc": fictional_tc(rng),
        "email": f"{slug(first)}.{slug(last)}{rng.randint(1, 99)}@{rng.choice(MAIL_DOMAINS)}",
        "phone": fictional_phone(rng),
        "birth": birth_date(fake).strftime("%d.%m.%Y"),
        "address": fictional_address(rng),
        "student_no": f"{rng.randint(2019, 2025)}{rng.randint(0, 999999):06d}",
        "staff_no": f"P-{rng.randint(10000, 99999)}",
    }


def tl(x: float) -> str:
    s = f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s} TL"


# --------------------------------------------------------------------------------------
# Themes
# --------------------------------------------------------------------------------------
ACCENTS = [(37, 99, 235), (13, 148, 136), (124, 58, 237), (220, 38, 38), (234, 88, 12), (22, 163, 74)]


def screen_theme(rng: random.Random) -> dict:
    accent = rng.choice(ACCENTS)
    if rng.random() < 0.35:
        return {"name": "dark", "bg": (24, 26, 31), "panel": (34, 37, 44), "panel2": (42, 46, 54),
                "line": (60, 64, 74), "text": (232, 234, 238), "muted": (150, 156, 168), "accent": accent}
    return {"name": "light", "bg": (243, 244, 247), "panel": (255, 255, 255), "panel2": (248, 249, 251),
            "line": (222, 225, 231), "text": (24, 27, 33), "muted": (108, 114, 126), "accent": accent}


def footer_label(tid: str) -> str:
    return f"ÖRNEK · KURGUSAL VERİ · BLACKGLASS COMP 4360 · ID: {tid}"


# --------------------------------------------------------------------------------------
# Screen templates (1920x1080)
# --------------------------------------------------------------------------------------
SCREEN_W, SCREEN_H = 1920, 1080


def screen_chrome(c: Canvas, t: dict, url: str, app_name: str):
    c.rect([0, 0, SCREEN_W, 44], fill=t["panel2"])
    for i, col in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        c.draw.ellipse([20 + i * 26, 15, 34 + i * 26, 29], fill=col)
    c.rect([120, 8, 1100, 36], fill=t["panel"], outline=t["line"], radius=14)
    c.text_line(140, 12, url, 17, color=t["muted"], field="url")
    c.rect([0, 44, SCREEN_W, 108], fill=t["panel"])
    c.hline(0, SCREEN_W, 108, t["line"])
    c.text_line(32, 60, app_name, 28, "bold", t["accent"], field="app")


def screen_footer(c: Canvas, t: dict, tid: str):
    c.text_line(24, SCREEN_H - 32, footer_label(tid), 15, color=t["muted"], field="footer")


def tpl_email_view(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    t = screen_theme(rng)
    c = Canvas(SCREEN_W, SCREEN_H, t["bg"])
    screen_chrome(c, t, "https://posta.example.com/mail/inbox", "OrtakPosta")
    c.rect([1500, 58, 1880, 94], fill=t["panel2"], outline=t["line"], radius=8)
    c.text_line(1516, 65, "Postalarda ara…", 18, color=t["muted"], field="ui")

    # Sidebar
    c.rect([0, 109, 250, SCREEN_H], fill=t["panel2"])
    c.rect([20, 130, 230, 174], fill=t["accent"], radius=10)
    c.text_line(54, 141, "+ Yeni ileti", 20, "bold", (255, 255, 255), field="ui")
    folders = [("Gelen Kutusu", str(rng.randint(3, 40))), ("Yıldızlı", ""), ("Gönderilenler", ""),
               ("Taslaklar", str(rng.randint(1, 5))), ("Arşiv", ""), ("Çöp Kutusu", "")]
    for i, (name, n) in enumerate(folders):
        y = 205 + i * 50
        label = f"{name}  {n}".strip()
        c.text_line(36, y, label, 20, "bold" if i == 0 else "regular", t["text"] if i == 0 else t["muted"], field="ui")

    # Message list
    c.rect([251, 109, 760, SCREEN_H], fill=t["panel"])
    c.hline(760, 760, 109, t["line"])
    c.draw.line([(760, 109), (760, SCREEN_H)], fill=t["line"])
    others = [make_person(fake, rng) for _ in range(8)]
    sel = rng.randint(0, 3)
    for i, p in enumerate(others):
        y = 125 + i * 112
        if i == sel:
            c.rect([252, y - 12, 759, y + 96], fill=t["panel2"])
            c.rect([252, y - 12, 258, y + 96], fill=t["accent"])
        c.text_line(280, y, p["name"], 21, "bold", t["text"], field="name", sensitive=True)
        c.text_line(280, y + 32, c.fit(rng.choice(SUBJECTS), 19, 440), 19, color=t["text"], field="subject")
        c.text_line(280, y + 62, f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.2026  {rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}",
                    16, color=t["muted"], field="date")

    # Reading pane
    sender, me = others[sel], make_person(fake, rng)
    x0 = 800
    c.text_line(x0, 140, c.fit(rng.choice(SUBJECTS), 32, 1060, "bold"), 32, "bold", t["text"], field="subject")
    c.kv(x0, 205, "Kimden:", f"{sender['name']} <{sender['email']}>", 21, "name_email",
         label_color=t["muted"], value_color=t["text"])
    c.kv(x0, 243, "Kime:", f"{me['name']} <{me['email']}>", 21, "name_email",
         label_color=t["muted"], value_color=t["text"])
    c.text_line(x0, 281, f"{rng.randint(1, 28)} Aralık 2026, {rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}", 19,
                color=t["muted"], field="date")
    c.hline(x0, 1880, 325, t["line"])

    y, size = 355, 23
    c.text_line(x0, y, f"Merhaba {me['first']},", size, color=t["text"], field="greeting")
    y += 48
    intro = ("Talep ettiğiniz kayıt güncellemesi için aşağıdaki bilgileri kontrol edip onaylamanızı rica ederim. "
             "Bilgilerde bir hata varsa bu iletiyi yanıtlayarak bildirebilirsiniz.")
    for ln in c.wrap(intro, size, 1040):
        c.text_line(x0, y, ln, size, color=t["text"], field="body")
        y += 36
    y += 18
    for label, key, field in [("Ad Soyad:", "name", "name"), ("T.C. Kimlik No:", "tc", "tc_no"),
                              ("Doğum Tarihi:", "birth", "birth_date"), ("Telefon:", "phone", "phone"),
                              ("E-posta:", "email", "email")]:
        c.kv(x0 + 20, y, label, me[key], size, field, value_x=x0 + 250,
             label_color=t["muted"], value_color=t["text"])
        y += 40
    addr_lines = c.wrap(me["address"], size, 790)
    c.kv(x0 + 20, y, "Adres:", addr_lines[0], size, "address", value_x=x0 + 250,
         label_color=t["muted"], value_color=t["text"])
    for ln in addr_lines[1:]:
        y += 36
        c.text_line(x0 + 250, y, ln, size, color=t["text"], field="address", sensitive=True)
    y += 66
    c.text_line(x0, y, "İyi çalışmalar,", size, color=t["text"], field="body")
    c.text_line(x0, y + 38, sender["name"], size, "bold", t["text"], field="name", sensitive=True)
    c.text_line(x0, y + 74, sender["phone"], 20, color=t["muted"], field="phone", sensitive=True)
    screen_footer(c, t, tid)
    return c


def tpl_hr_table(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    t = screen_theme(rng)
    c = Canvas(SCREEN_W, SCREEN_H, t["bg"])
    company = rng.choice(COMPANIES)
    screen_chrome(c, t, "https://ik.example.com/personel/liste", "İK Paneli")
    c.text_line(260, 64, company, 22, color=t["muted"], field="company")
    c.text_line(40, 135, "Personel Listesi", 34, "bold", t["text"], field="title")
    c.text_line(40, 185, f"{rng.randint(40, 300)} kayıt · Son güncelleme: {rng.randint(1, 28):02d}.12.2026",
                19, color=t["muted"], field="meta")
    c.rect([1640, 140, 1880, 186], fill=t["accent"], radius=8)
    bw, _ = c.measure("Excel'e aktar", 20, "bold")
    c.text_line(1760 - bw // 2, 151, "Excel'e aktar", 20, "bold", (255, 255, 255), field="ui")

    cols = [("#", 70), ("Ad Soyad", 300), ("Departman", 240), ("E-posta", 470), ("Telefon", 290), ("T.C. Kimlik No", 470)]
    x_start, y0, row_h, size = 40, 235, 54, 20
    table_w = sum(w for _, w in cols)
    c.rect([x_start, y0, x_start + table_w, y0 + row_h], fill=t["panel2"], outline=t["line"])
    x, segs = x_start, []
    for name, w in cols:
        segs.append({"text": name, "bbox": c.write(x + 14, y0 + 15, name, size, "bold", t["muted"]),
                     "field": "header", "sensitive": False})
        x += w
    c.add_line(segs)

    n_rows = 13
    for r in range(n_rows):
        p = make_person(fake, rng)
        y = y0 + row_h * (r + 1)
        c.rect([x_start, y, x_start + table_w, y + row_h], fill=t["panel"] if r % 2 == 0 else t["panel2"], outline=t["line"])
        values = [(str(r + 1), "index", False), (p["name"], "name", True), (rng.choice(STAFF_DEPTS), "department", False),
                  (p["email"], "email", True), (p["phone"], "phone", True), (p["tc"], "tc_no", True)]
        x, segs = x_start, []
        for (val, field, sens), (_, w) in zip(values, cols):
            val = c.fit(val, size, w - 28)
            segs.append({"text": val, "bbox": c.write(x + 14, y + 15, val, size, color=t["text"]),
                         "field": field, "sensitive": sens})
            x += w
        c.add_line(segs)
    screen_footer(c, t, tid)
    return c


def tpl_profile_settings(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    t = screen_theme(rng)
    c = Canvas(SCREEN_W, SCREEN_H, t["bg"])
    p = make_person(fake, rng)
    screen_chrome(c, t, "https://hesap.example.org/ayarlar/profil", "Hesabım")

    c.rect([0, 109, 320, SCREEN_H], fill=t["panel"])
    c.draw.line([(320, 109), (320, SCREEN_H)], fill=t["line"])
    for i, item in enumerate(["Profil", "Güvenlik", "Bildirimler", "Gizlilik", "Bağlı cihazlar", "Faturalandırma"]):
        y = 150 + i * 56
        if i == 0:
            c.rect([16, y - 12, 304, y + 36], fill=t["panel2"], radius=8)
        c.text_line(40, y, item, 21, "bold" if i == 0 else "regular", t["text"] if i == 0 else t["muted"], field="ui")

    cx0, cx1 = 380, 1860
    c.rect([cx0, 140, cx1, 1020], fill=t["panel"], outline=t["line"], radius=14)
    c.text_line(cx0 + 40, 170, "Hesap Ayarları", 34, "bold", t["text"], field="title")
    c.text_line(cx0 + 40, 220, "Kişisel bilgilerinizi buradan güncelleyebilirsiniz.", 20, color=t["muted"], field="body")

    # avatar with initials (decorative, not a text target)
    c.draw.ellipse([cx0 + 40, 280, cx0 + 160, 400], fill=t["accent"])
    ini = (p["first"][0] + p["last"][0]).upper()
    w, h = c.measure(ini, 44, "bold")
    c.write(cx0 + 100 - w // 2, 340 - h // 2 - 8, ini, 44, "bold", (255, 255, 255))
    c.text_line(cx0 + 190, 305, p["name"], 30, "bold", t["text"], field="name", sensitive=True)
    c.text_line(cx0 + 190, 350, f"Üyelik tarihi: {rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2015, 2025)}",
                19, color=t["muted"], field="meta")

    fields = [("Ad Soyad", p["name"], "name"), ("E-posta", p["email"], "email"),
              ("Telefon", p["phone"], "phone"), ("Doğum Tarihi", p["birth"], "birth_date"),
              ("T.C. Kimlik No", p["tc"], "tc_no"), ("Şifre", "••••••••••", "password_mask")]
    colx = [cx0 + 40, cx0 + 760]
    for i, (label, val, field) in enumerate(fields):
        x, y = colx[i % 2], 450 + (i // 2) * 130
        c.text_line(x, y, label, 19, "bold", t["muted"], field="label")
        c.rect([x, y + 34, x + 660, y + 92], fill=t["panel2"], outline=t["line"], radius=8)
        c.text_line(x + 18, y + 48, val, 22, color=t["text"], field=field, sensitive=field != "password_mask")
    y = 450 + 3 * 130
    c.text_line(colx[0], y, "Adres", 19, "bold", t["muted"], field="label")
    c.rect([colx[0], y + 34, cx0 + 1420, y + 92], fill=t["panel2"], outline=t["line"], radius=8)
    c.text_line(colx[0] + 18, y + 48, c.fit(p["address"], 22, 1340), 22, color=t["text"], field="address", sensitive=True)

    c.rect([cx1 - 360, 960, cx1 - 200, 1004], fill=t["panel2"], outline=t["line"], radius=8)
    c.text_line(cx1 - 318, 971, "İptal", 20, color=t["text"], field="ui")
    c.rect([cx1 - 180, 960, cx1 - 40, 1004], fill=t["accent"], radius=8)
    c.text_line(cx1 - 146, 971, "Kaydet", 20, "bold", (255, 255, 255), field="ui")
    screen_footer(c, t, tid)
    return c


# --------------------------------------------------------------------------------------
# Paper templates
# --------------------------------------------------------------------------------------
A4_W, A4_H = 1654, 2339            # A4 @ 200 dpi
BADGE_W, BADGE_H = 1011, 638       # 85.6 x 54 mm @ 300 dpi
INK, GREY, LIGHT = (20, 20, 20), (95, 95, 95), (236, 238, 241)


def paper_bg(rng: random.Random) -> tuple[int, int, int]:
    return rng.choice([(255, 255, 255), (252, 252, 249), (250, 250, 250)])


def paper_footer(c: Canvas, tid: str, width: int, height: int, size: int = 20):
    c.hline(100, width - 100, height - 110, (200, 200, 200), 2)
    c.text_line(100, height - 90, footer_label(tid), size, color=GREY, field="footer")


def tpl_student_form(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    c = Canvas(A4_W, A4_H, paper_bg(rng))
    p, contact = make_person(fake, rng), make_person(fake, rng)
    m = 120
    c.text_line(m, 110, UNIVERSITY, 46, "bold", INK, field="institution")
    c.text_line(m, 175, "Öğrenci İşleri Daire Başkanlığı", 28, color=GREY, field="institution")
    c.text_line(m, 250, "ÖĞRENCİ BİLGİ FORMU", 40, "bold", INK, field="title")
    form_no = f"Form No: OBF-{rng.randint(1000, 9999)}"
    w, _ = c.measure(form_no, 24)
    c.text_line(A4_W - m - w, 262, form_no, 24, color=GREY, field="form_no")
    c.hline(m, A4_W - m, 320, INK, 3)

    label_w, row_h, size = 520, 92, 28

    def section(y, title):
        c.text_line(m, y, title, 30, "bold", INK, field="section")
        return y + 60

    def row(y, label, value_lines, field, sensitive=True):
        h = row_h + (len(value_lines) - 1) * 44
        c.rect([m, y, m + label_w, y + h], fill=LIGHT, outline=(150, 150, 150), width=2)
        c.rect([m + label_w, y, A4_W - m, y + h], outline=(150, 150, 150), width=2)
        c.kv(m + 24, y + 28, label, value_lines[0], size, field, sensitive=sensitive,
             value_x=m + label_w + 28, label_color=(50, 50, 50), value_color=INK)
        for i, ln in enumerate(value_lines[1:], 1):
            c.text_line(m + label_w + 28, y + 28 + i * 44, ln, size, color=INK, field=field, sensitive=sensitive)
        return y + h

    y = section(370, "1. Kişisel Bilgiler")
    y = row(y, "Adı Soyadı", [p["name"]], "name")
    y = row(y, "T.C. Kimlik No", [p["tc"]], "tc_no")
    y = row(y, "Doğum Tarihi", [p["birth"]], "birth_date")
    y = row(y, "Öğrenci No", [p["student_no"]], "student_no")
    y = row(y, "Bölüm", [rng.choice(DEPARTMENTS)], "department", sensitive=False)
    y = row(y, "E-posta", [p["email"]], "email")
    y = row(y, "Cep Telefonu", [p["phone"]], "phone")
    y = row(y, "Adres", c.wrap(p["address"], size, A4_W - m - label_w - m - 60), "address")

    y = section(y + 50, "2. Acil Durumda Ulaşılacak Kişi")
    y = row(y, "Adı Soyadı", [contact["name"]], "name")
    y = row(y, "Yakınlık Derecesi", [rng.choice(RELATIONS)], "relation", sensitive=False)
    y = row(y, "Telefon", [contact["phone"]], "phone")

    y = section(y + 50, "3. Beyan")
    decl = ("Yukarıda verdiğim bilgilerin doğru olduğunu, değişiklik olması halinde en geç on beş gün içinde "
            "Öğrenci İşleri Daire Başkanlığına bildireceğimi beyan ederim.")
    for ln in c.wrap(decl, 26, A4_W - 2 * m):
        c.text_line(m, y, ln, 26, color=INK, field="body")
        y += 42
    y += 50
    c.kv(m, y, "Tarih:", f"{rng.randint(1, 28):02d}.{rng.randint(9, 12):02d}.2026", 28, "date", sensitive=False,
         label_color=(50, 50, 50), value_color=INK)
    c.text_line(A4_W - m - 520, y, "İmza:", 28, "bold", (50, 50, 50), field="label")
    c.hline(A4_W - m - 420, A4_W - m, y + 34, INK, 2)
    paper_footer(c, tid, A4_W, A4_H)
    return c


def tpl_invoice(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    c = Canvas(A4_W, A4_H, paper_bg(rng))
    cust = make_person(fake, rng)
    company = rng.choice(COMPANIES)
    accent = rng.choice(ACCENTS)
    m = 120
    c.rect([0, 0, A4_W, 28], fill=accent)
    c.text_line(m, 100, company, 40, "bold", INK, field="company")
    comp_addr = fictional_address(rng)
    c.text_line(m, 160, comp_addr, 24, color=GREY, field="company_address")
    c.text_line(m, 198, f"Vergi Dairesi: Örnek VD · VKN: {rng.randint(10**9, 10**10 - 1)}", 24, color=GREY, field="company_tax")
    c.text_line(m, 236, f"info@{slug(company.split()[0])}.example.com", 24, color=GREY, field="company_email")
    w, _ = c.measure("FATURA", 64, "bold")
    c.text_line(A4_W - m - w, 100, "FATURA", 64, "bold", accent, field="title")
    inv_no = f"Fatura No: FTR2026{rng.randint(100000, 999999)}"
    date = f"Tarih: {rng.randint(1, 28):02d}.{rng.randint(10, 12):02d}.2026"
    for i, txt in enumerate([inv_no, date]):
        w, _ = c.measure(txt, 24)
        c.text_line(A4_W - m - w, 190 + i * 38, txt, 24, color=INK, field="invoice_meta")
    c.hline(m, A4_W - m, 300, (190, 190, 190), 2)

    c.text_line(m, 340, "SAYIN", 26, "bold", accent, field="label")
    y = 390
    c.text_line(m, y, cust["name"], 32, "bold", INK, field="name", sensitive=True)
    y += 54
    for ln in c.wrap(cust["address"], 26, 900):
        c.text_line(m, y, ln, 26, color=INK, field="address", sensitive=True)
        y += 40
    for label, key, field in [("T.C. Kimlik No:", "tc", "tc_no"), ("E-posta:", "email", "email"), ("Telefon:", "phone", "phone")]:
        c.kv(m, y, label, cust[key], 26, field, label_color=(60, 60, 60), value_color=INK)
        y += 42

    y += 50
    cols = [("Açıklama", 700), ("Miktar", 170), ("Birim Fiyat", 270), ("Tutar", 274)]
    c.rect([m, y, A4_W - m, y + 64], fill=accent)
    x, segs = m, []
    for name, w in cols:
        segs.append({"text": name, "bbox": c.write(x + 20, y + 17, name, 26, "bold", (255, 255, 255)),
                     "field": "header", "sensitive": False})
        x += w
    c.add_line(segs)
    y += 64
    subtotal = 0.0
    for i, service in enumerate(rng.sample(SERVICES, rng.randint(3, 6))):
        qty = rng.randint(1, 12)
        price = rng.choice([250, 480, 750, 1200, 1850, 2400, 3600]) + rng.choice([0, 0.5, 0.9])
        amount = qty * price
        subtotal += amount
        c.rect([m, y, A4_W - m, y + 62], fill=LIGHT if i % 2 else None, outline=(210, 210, 210))
        vals = [service, str(qty), tl(price), tl(amount)]
        x, segs = m, []
        for v, (_, w) in zip(vals, cols):
            segs.append({"text": v, "bbox": c.write(x + 20, y + 17, v, 25, color=INK), "field": "item", "sensitive": False})
            x += w
        c.add_line(segs)
        y += 62

    y += 40
    vat = subtotal * 0.20
    for label, val, bold in [("Ara Toplam:", tl(subtotal), False), ("KDV (%20):", tl(vat), False),
                             ("GENEL TOPLAM:", tl(subtotal + vat), True)]:
        size = 30 if bold else 26
        style = "bold" if bold else "regular"
        lw, _ = c.measure(label, size, style)
        vw, _ = c.measure(val, size, style)
        lb = c.write(A4_W - m - 600, y, label, size, style, INK)
        vb = c.write(A4_W - m - vw, y, val, size, style, INK)
        c.add_line([{"text": label, "bbox": lb, "field": "total", "sensitive": False},
                    {"text": val, "bbox": vb, "field": "total", "sensitive": False}])
        y += 50

    y += 70
    note = ("Ödeme vadesi fatura tarihinden itibaren 30 gündür. Bu belge BLACKGLASS projesi için üretilmiş "
            "kurgusal bir örnektir ve mali değeri yoktur.")
    for ln in c.wrap(note, 22, A4_W - 2 * m):
        c.text_line(m, y, ln, 22, color=GREY, field="body")
        y += 34
    paper_footer(c, tid, A4_W, A4_H)
    return c


def tpl_employee_badge(tid: str, fake: Faker, rng: random.Random) -> Canvas:
    c = Canvas(BADGE_W, BADGE_H, (255, 255, 255))
    p = make_person(fake, rng)
    accent = rng.choice(ACCENTS)
    company = rng.choice(COMPANIES)
    c.rect([0, 0, BADGE_W, 150], fill=accent)
    c.text_line(40, 40, c.fit(company, 40, BADGE_W - 80, "bold"), 40, "bold", (255, 255, 255), field="company")
    c.text_line(40, 98, "PERSONEL KİMLİK KARTI", 24, "bold", (235, 235, 235), field="title")

    # photo placeholder with a simple silhouette
    px0, py0, px1, py1 = 40, 185, 270, 470
    c.rect([px0, py0, px1, py1], fill=(222, 226, 232), outline=(170, 170, 170), width=2)
    c.draw.ellipse([px0 + 70, py0 + 40, px1 - 70, py0 + 135], fill=(160, 166, 176))
    c.draw.pieslice([px0 + 25, py0 + 150, px1 - 25, py1 + 130], 180, 360, fill=(160, 166, 176))

    x = 310
    c.text_line(x, 195, c.fit(p["name"], 44, BADGE_W - x - 30, "bold"), 44, "bold", INK, field="name", sensitive=True)
    c.text_line(x, 258, f"{rng.choice(TITLES)} · {rng.choice(STAFF_DEPTS)}", 26, color=GREY, field="role")
    c.kv(x, 320, "Personel No:", p["staff_no"], 28, "staff_no", label_color=(70, 70, 70), value_color=INK)
    c.kv(x, 368, "T.C. No:", p["tc"], 28, "tc_no", label_color=(70, 70, 70), value_color=INK)
    c.kv(x, 416, "Geçerlilik:", f"{rng.randint(1, 12):02d}/{rng.randint(2027, 2029)}", 28, "valid_until",
         sensitive=False, label_color=(70, 70, 70), value_color=INK)

    # decorative barcode
    bx = BADGE_W - 380
    while bx < BADGE_W - 40:
        w = rng.choice([2, 3, 4, 6])
        c.rect([bx, 490, bx + w, 560], fill=INK)
        bx += w + rng.choice([2, 3, 5])
    c.text_line(40, BADGE_H - 52, f"ÖRNEK KART · KURGUSAL · ID: {tid}", 18, color=GREY, field="footer")
    return c


TEMPLATES = {
    # name: (function, kind)
    "email_view": (tpl_email_view, "screen"),
    "hr_table": (tpl_hr_table, "screen"),
    "profile_settings": (tpl_profile_settings, "screen"),
    "student_form": (tpl_student_form, "paper"),
    "invoice": (tpl_invoice, "paper"),
    "employee_badge": (tpl_employee_badge, "paper"),
}


# --------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def variant_seed(base_seed: int, template: str, idx: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{template}:{idx}".encode()).hexdigest()
    return int(digest[:8], 16)


def draw_overlay(img: Image.Image, lines: list[dict]) -> Image.Image:
    ov = img.copy()
    d = ImageDraw.Draw(ov)
    for ln in lines:
        d.rectangle(ln["bbox"], outline=(37, 99, 235), width=2)
        for tg in ln["targets"]:
            d.rectangle(tg["bbox"], outline=(220, 38, 38), width=3)
    return ov


def build_print_pdf(paper_pngs: list[Path], badge_pngs: list[Path], out_pdf: Path):
    pages: list[Image.Image] = [Image.open(p).convert("RGB") for p in paper_pngs]
    # badges at true size (85.6 x 54 mm) on A4 @ 200 dpi -> 674 x 425 px, 2 x 4 per page
    bw, bh = round(85.6 / 25.4 * 200), round(54 / 25.4 * 200)
    per_page, gap = 8, 60
    ox = (A4_W - (2 * bw + gap)) // 2
    oy = (A4_H - (4 * bh + 3 * gap)) // 2
    for start in range(0, len(badge_pngs), per_page):
        page = Image.new("RGB", (A4_W, A4_H), (255, 255, 255))
        d = ImageDraw.Draw(page)
        for k, path in enumerate(badge_pngs[start:start + per_page]):
            r, col = divmod(k, 2)
            x, y = ox + col * (bw + gap), oy + r * (bh + gap)
            page.paste(Image.open(path).convert("RGB").resize((bw, bh), Image.LANCZOS), (x, y))
            d.rectangle([x - 1, y - 1, x + bw, y + bh], outline=(180, 180, 180))  # cut line
        pages.append(page)
    if pages:
        pages[0].save(out_pdf, "PDF", resolution=200, save_all=True, append_images=pages[1:])


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate BLACKGLASS fictional screen/paper templates with ground truth.")
    ap.add_argument("--out", type=Path, default=Path("templates_out"), help="output directory")
    ap.add_argument("--per-template", type=int, default=5, help="variants per template type (default 5)")
    ap.add_argument("--seed", type=int, default=42, help="base seed (default 42)")
    ap.add_argument("--today", type=date.fromisoformat, default=REFERENCE_TODAY, metavar="YYYY-MM-DD",
                    help=f"reference day for birth dates (default {REFERENCE_TODAY}, the frozen set)")
    ap.add_argument("--types", default="all", help=f"comma separated subset of: {', '.join(TEMPLATES)}")
    ap.add_argument("--debug-overlay", action="store_true", help="also write bbox overlays to debug/")
    ap.add_argument("--no-pdf", action="store_true", help="skip the printable PDF")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete previous generator output in --out before writing (prevents stale files)")
    return ap.parse_args()


GENERATED_ITEMS = ["screens", "papers", "ground_truth", "print", "debug", "templates_manifest.csv"]


def prepare_out_dir(out: Path, overwrite: bool) -> None:
    """Refuse to mix runs: old files that are not in the new manifest would silently remain."""
    existing = [name for name in GENERATED_ITEMS if (out / name).exists()]
    if not existing:
        return
    if not overwrite:
        sys.exit(
            f"[error] '{out}' already contains generator output ({', '.join(existing)}).\n"
            f"        Mixing runs leaves stale images that are missing from the new manifest.\n"
            f"        Re-run with --overwrite to replace it, or choose another --out folder."
        )
    import shutil

    for name in existing:
        p = out / name
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"[info] cleared previous output in {out}: {', '.join(existing)}")


def main() -> None:
    global REFERENCE_TODAY
    args = parse_args()
    REFERENCE_TODAY = args.today
    types = list(TEMPLATES) if args.types == "all" else [s.strip() for s in args.types.split(",") if s.strip()]
    unknown = [s for s in types if s not in TEMPLATES]
    if unknown:
        sys.exit(f"[error] unknown template type(s): {unknown}. Choose from {list(TEMPLATES)}")
    if args.per_template < 1:
        sys.exit("[error] --per-template must be >= 1")

    out = args.out
    prepare_out_dir(out, args.overwrite)
    for sub in ["screens", "papers", "ground_truth", "print"] + (["debug"] if args.debug_overlay else []):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows, paper_pngs, badge_pngs = [], [], []
    for ttype in types:
        fn, kind = TEMPLATES[ttype]
        for i in range(1, args.per_template + 1):
            tid = f"{ttype}_{i:03d}"
            seed = variant_seed(args.seed, ttype, i)
            rng = random.Random(seed)
            fake = Faker("tr_TR")
            fake.seed_instance(seed)

            canvas = fn(tid, fake, rng)
            folder = "screens" if kind == "screen" else "papers"
            png_path = out / folder / f"{tid}.png"
            canvas.img.save(png_path, "PNG", optimize=True)

            gt = {
                "template_id": tid,
                "template_type": ttype,
                "kind": kind,
                "width": canvas.img.width,
                "height": canvas.img.height,
                "seed": seed,
                "base_seed": args.seed,
                "generator_version": GENERATOR_VERSION,
                "fictional": True,
                "coordinate_system": "pixels of the PNG; origin top-left; bbox = [x1, y1, x2, y2]",
                "lines": canvas.lines,
            }
            gt_path = out / "ground_truth" / f"{tid}.json"
            gt_path.write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")

            if args.debug_overlay:
                draw_overlay(canvas.img, canvas.lines).save(out / "debug" / f"{tid}.png")

            if kind == "paper":
                (badge_pngs if ttype == "employee_badge" else paper_pngs).append(png_path)

            n_targets = sum(len(ln["targets"]) for ln in canvas.lines)
            rows.append({
                "template_id": tid,
                "template_type": ttype,
                "kind": kind,
                "variant": i,
                "seed": seed,
                "width": canvas.img.width,
                "height": canvas.img.height,
                "n_lines": len(canvas.lines),
                "n_sensitive_targets": n_targets,
                "png_path": png_path.relative_to(out).as_posix(),
                "gt_path": gt_path.relative_to(out).as_posix(),
                "sha256": sha256_file(png_path),
                "fictional": True,
                "generator_version": GENERATOR_VERSION,
            })
            print(f"  {tid:<24} {kind:<6} lines={len(canvas.lines):<3} targets={n_targets}")

    manifest = out / "templates_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if not args.no_pdf and (paper_pngs or badge_pngs):
        build_print_pdf(paper_pngs, badge_pngs, out / "print" / "papers_for_print.pdf")

    print(f"\nDone: {len(rows)} templates -> {out.resolve()}")
    print(f"Manifest: {manifest}")
    if not args.no_pdf and (paper_pngs or badge_pngs):
        print(f"Print PDF: {out / 'print' / 'papers_for_print.pdf'}")


if __name__ == "__main__":
    main()
