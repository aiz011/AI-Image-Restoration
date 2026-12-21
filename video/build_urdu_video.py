"""Build an Urdu-narrated project video (slides + gTTS Urdu voice + ffmpeg).

Output: ~/workspace/your_files/ai-image-restoration-urdu-video.mp4
Narration is AI-generated Urdu speech (Google TTS, lang='ur'); all numbers
are the project's measured benchmark results.
"""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent / "build"
WORK.mkdir(exist_ok=True)
OUT = Path.home() / "workspace/your_files/ai-image-restoration-urdu-video.mp4"
OUT.parent.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
NAVY, NAVY2, TEAL, WHITE, LIGHT = (11, 42, 74), (16, 64, 96), (14, 160, 170), (255, 255, 255), (215, 238, 242)
F_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
F_URDU = "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"


def font(path, size):
    return ImageFont.truetype(path, size)


def urdu(draw, text, y, size=46, fill=LIGHT):
    # PIL + libraqm shapes Urdu correctly with direction="rtl".
    draw.text((W / 2, y), text, font=font(F_URDU, size), fill=fill,
              anchor="ma", direction="rtl", language="ur")


def base():
    img = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(NAVY[i] + (NAVY2[i] - NAVY[i]) * t) for i in range(3)))
    d.rectangle([0, H - 26, W, H], fill=TEAL)
    return img, d


def heading(d, text, y=70, size=64):
    d.text((110, y), text, font=font(F_BOLD, size), fill=WHITE)
    d.rectangle([112, y + size + 22, 330, y + size + 34], fill=TEAL)


def bullets(d, items, y=250, size=40, gap=86, x=130):
    for item in items:
        d.ellipse([x, y + 14, x + 18, y + 32], fill=TEAL)
        for j, line in enumerate(textwrap.wrap(item, 62)):
            d.text((x + 44, y + j * (size + 10)), line, font=font(F_REG, size), fill=LIGHT)
        y += gap + (len(textwrap.wrap(item, 62)) - 1) * (size + 10)
    return y


def paste_fit(img, path, box):
    pic = Image.open(path).convert("RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    pic.thumbnail((bw, bh))
    x = box[0] + (bw - pic.width) // 2
    y = box[1] + (bh - pic.height) // 2
    ImageDraw.Draw(img).rectangle([x - 6, y - 6, x + pic.width + 6, y + pic.height + 6], fill=WHITE)
    img.paste(pic, (x, y))


SCENES = [
    dict(
        title=None,
        narration=("السلام علیکم! ہمارے پروجیکٹ کا نام ہے: ہائبرڈ اے آئی بیسڈ امیج ریسٹوریشن سسٹم۔ "
                   "یہ بی ایس ڈیٹا سائنس کا سمسٹر پروجیکٹ ہے، جسے محمد اعز اور سہیب ظفر نے تیار کیا ہے۔"),
        urdu_line="ہائبرڈ اے آئی بیسڈ امیج ریسٹوریشن سسٹم",
    ),
    dict(
        title="The problem",
        bullets=["Noise ruins detail in low-quality photos",
                 "Low light hides faces, text and objects",
                 "Blur makes images unusable for study or work",
                 "Goal: one system that fixes all three - honestly measured"],
        narration=("اکثر تصویریں شور، کم روشنی، یا دھندلے پن کی وجہ سے خراب ہو جاتی ہیں۔ "
                   "ہمارا مقصد ایک ہی سسٹم بنانا تھا جو ان تینوں مسائل کو حل کرے، "
                   "اور جس کے نتائج ایمانداری سے ناپے جا سکیں۔"),
        urdu_line="مسئلہ: شور، کم روشنی اور دھندلا پن",
    ),
    dict(
        title="How the system works",
        bullets=["Upload image -> choose task and method -> compare -> download",
                 "Streamlit dashboard (10 pages) + Flask web app and API",
                 "One Python backend: traditional DIP + real deep learning",
                 "Runs fully on CPU - no GPU needed",
                 "Separate standalone MATLAB implementation included"],
        narration=("صارف تصویر اپ لوڈ کرتا ہے، کام اور طریقہ منتخب کرتا ہے، نتیجہ اصل تصویر سے موازنہ کرتا ہے، "
                   "اور پھر ڈاؤن لوڈ کر لیتا ہے۔ یہ سسٹم اسٹریم لٹ ڈیش بورڈ اور فلاسک ویب ایپ دونوں پر چلتا ہے، "
                   "اور اس کے لیے گرافکس کارڈ کی ضرورت نہیں، صرف سی پی یو کافی ہے۔"),
        urdu_line="سسٹم کیسے کام کرتا ہے؟",
    ),
    dict(
        title="Denoising with DnCNN (AI)",
        image="outputs/comparisons/demo_dncnn.png",
        caption="Noisy (20.30 dB)  ->  DnCNN (31.46 dB, SSIM 0.9473)  ->  Ground truth",
        narration=("شور ختم کرنے کے لیے ہم نے ڈی این سی این این ماڈل استعمال کیا ہے، جو ایک اصل تربیت یافتہ ڈیپ لرننگ ماڈل ہے۔ "
                   "ہمارے ٹیسٹ میں تصویر کا معیار بیس اعشاریہ تین صفر ڈیسی بل سے بڑھ کر اکتیس اعشاریہ چار چھ ڈیسی بل ہو گیا، "
                   "اور ایس ایس آئی ایم صفر اعشاریہ نو چار سات تین رہا، جو سب سے بہترین نتیجہ تھا۔"),
        urdu_line="شور کا خاتمہ: ڈی این سی این این",
    ),
    dict(
        title="Low-light with Zero-DCE (AI)",
        image="outputs/comparisons/demo_zero_dce.png",
        caption="Low-light (8.07 dB)  ->  Zero-DCE (19.03 dB, SSIM 0.9030)  ->  Ground truth",
        narration=("کم روشنی والی تصویروں کے لیے زیرو ڈی سی ای ماڈل استعمال کیا گیا ہے۔ "
                   "اندھیری تصویر کا معیار آٹھ اعشاریہ صفر سات ڈیسی بل سے بڑھ کر انیس اعشاریہ صفر تین ڈیسی بل ہو گیا۔ "
                   "اس کے مقابلے میں روایتی سی ایل اے ایچ ای طریقہ صرف نو اعشاریہ سات چھ ڈیسی بل تک پہنچ سکا۔ "
                   "یعنی یہاں اے آئی واضح طور پر آگے ہے۔"),
        urdu_line="کم روشنی کی بہتری: زیرو ڈی سی ای",
    ),
    dict(
        title="Deblurring + traditional methods",
        bullets=["Wiener deconvolution deblurring: 25.22 dB, SSIM 0.9021",
                 "Median / Gaussian / Bilateral / Non-Local Means filters",
                 "Gamma, histogram equalization, CLAHE enhancement",
                 "Salt-and-pepper noise: median filter wins - 32.43 dB",
                 "Lesson: traditional methods sometimes beat AI"],
        narration=("دھندلی تصویروں کے لیے وینر ڈی کنوولوشن استعمال کیا گیا، جس کا نتیجہ پچیس اعشاریہ دو دو ڈیسی بل رہا۔ "
                   "دلچسپ بات یہ ہے کہ نمک اور کالی مرچ جیسے شور پر روایتی میڈین فلٹر نے بتیس اعشاریہ چار تین ڈیسی بل کے ساتھ "
                   "سب کو پیچھے چھوڑ دیا۔ اس سے ثابت ہوتا ہے کہ ہر مسئلے کا بہترین حل ہمیشہ اے آئی نہیں ہوتا۔"),
        urdu_line="دھندلا پن اور روایتی طریقے",
    ),
    dict(
        title="Honest evaluation",
        bullets=["MSE, PSNR and SSIM - only against a clean reference",
                 "No reference = no invented quality numbers",
                 "32 automated tests passed, 1 skipped",
                 "Same results verified through Streamlit and Flask API"],
        narration=("ہم نے معیار ناپنے کے لیے ایم ایس ای، پی ایس این آر اور ایس ایس آئی ایم استعمال کیے، "
                   "لیکن صرف اس وقت جب صاف اصل تصویر موجود ہو۔ اگر حوالہ تصویر نہ ہو تو ہم کوئی نمبر نہیں بناتے۔ "
                   "سسٹم کے بتیس خودکار ٹیسٹ کامیاب ہوئے، اور یہی نتائج فلاسک اے پی آئی سے بھی تصدیق ہوئے۔"),
        urdu_line="ایماندارانہ جانچ: صرف اصل حوالے کے ساتھ",
    ),
    dict(
        title="Real photo demo",
        image="outputs/comparisons/user_comparison.png",
        caption="Real motorcycle photo: sharpness 560 -> 1739 after restoration",
        narration=("یہ ایک اصل موٹر سائیکل کی تصویر ہے۔ بحالی کے بعد اس کی تیزی پانچ سو ساٹھ سے بڑھ کر "
                   "ایک ہزار سات سو انتالیس ہو گئی، اور تفصیلات واضح نظر آنے لگیں۔"),
        urdu_line="اصل تصویر پر آزمائش",
    ),
    dict(
        title=None,
        narration=("آخر میں، یہ سسٹم ثابت کرتا ہے کہ ڈیپ لرننگ اور روایتی امیج پروسیسنگ کو ملا کر "
                   "بہترین نتائج حاصل کیے جا سکتے ہیں۔ آپ کے وقت کا شکریہ۔ محمد اعز اور سہیب ظفر۔"),
        urdu_line="شکریہ! محمد اعز اور سہیب ظفر",
        closing=True,
    ),
]


def make_card(scene, idx):
    img, d = base()
    if idx == 0:
        paste_fit(img, ROOT / "outputs/comparisons/demo_dncnn.png", (260, 470, 1660, 880))
        d = ImageDraw.Draw(img)
        for j, line in enumerate(["Hybrid AI-Based Image", "Restoration System"]):
            f = font(F_BOLD, 92)
            bbox = d.textbbox((0, 0), line, font=f)
            d.text(((W - (bbox[2] - bbox[0])) / 2, 90 + j * 115), line, font=f, fill=WHITE)
        urdu(d, scene["urdu_line"], 925, 52, TEAL)
    elif scene.get("closing"):
        f = font(F_BOLD, 130)
        bbox = d.textbbox((0, 0), "Thank You", font=f)
        d.text(((W - (bbox[2] - bbox[0])) / 2, 300), "Thank You", font=f, fill=WHITE)
        for j, line in enumerate(["Muhammad Aiz & Suhaib Zafar",
                                  "BS Data Science semester project - GitHub @aiz011"]):
            f2 = font(F_REG, 48 if j == 0 else 38)
            bbox = d.textbbox((0, 0), line, font=f2)
            d.text(((W - (bbox[2] - bbox[0])) / 2, 540 + j * 80), line, font=f2, fill=LIGHT)
        urdu(d, scene["urdu_line"], 800, 56, TEAL)
    else:
        heading(d, scene["title"])
        if scene.get("image"):
            paste_fit(img, ROOT / scene["image"], (150, 240, 1770, 830))
            d = ImageDraw.Draw(img)
            f = font(F_REG, 38)
            bbox = d.textbbox((0, 0), scene["caption"], font=f)
            d.text(((W - (bbox[2] - bbox[0])) / 2, 855), scene["caption"], font=f, fill=LIGHT)
        else:
            bullets(d, scene["bullets"])
        urdu(d, scene["urdu_line"], 950, 48, TEAL)
    path = WORK / f"scene_{idx}.png"
    img.save(path)
    return path


def duration(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], text=True)
    return float(out.strip())


segments = []
for i, scene in enumerate(SCENES):
    card = make_card(scene, i)
    audio = WORK / f"scene_{i}.mp3"
    audio.exists() or gTTS(scene["narration"], lang="ur").save(str(audio))
    seg = WORK / f"segment_{i}.mp4"
    dur = duration(audio) + 0.7
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(card),
        "-i", str(audio), "-t", f"{dur:.2f}",
        "-vf", "fade=t=in:st=0:d=0.4,fade=t=out:st=%.2f:d=0.4,format=yuv420p" % (dur - 0.4),
        "-c:v", "libx264", "-preset", "veryfast", "-r", "24", "-c:a", "aac", "-b:a", "160k",
        "-af", "apad=pad_dur=0.7", "-shortest", str(seg)], check=True)
    segments.append(seg)
    print(f"scene {i}: {dur:.1f}s")

concat = WORK / "concat.txt"
concat.write_text("".join(f"file '{s}'\n" for s in segments))
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                "-i", str(concat), "-c", "copy", str(OUT)], check=True)

script = WORK.parent / "urdu_narration_script.txt"
script.write_text("\n\n".join(f"Scene {i+1}: {s['narration']}" for i, s in enumerate(SCENES)),
                  encoding="utf-8")
print("video:", OUT, f"{duration(OUT):.1f}s", OUT.stat().st_size, "bytes")
