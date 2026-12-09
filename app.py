"""סורק הקלטות גן: YAMNet מזהה צרחות/בכי, Whisper מתמלל עברית, ואפשר לשמוע כל רגע חשוד."""
import os, re, csv, glob, subprocess, tempfile
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_hub as hub
from faster_whisper import WhisperModel

tf.config.set_visible_devices([], "GPU")  # YAMNet רץ מהר גם על מעבד רגיל; ה-GPU נשאר ל-Whisper
SR, HOP, WIN = 16000, 0.48, 0.96
GPU = subprocess.run("nvidia-smi", shell=True, capture_output=True).returncode == 0
WHISPER = os.getenv("WHISPER_MODEL", "ivrit-ai/whisper-large-v3-turbo-ct2")
AF = "highpass=f=120,lowpass=f=7500,dynaudnorm=f=150:g=15"  # מחזק דיבור שקט לפני התמלול
BAD = re.compile(r"[A-Za-z\u3040-\u9fff\uac00-\ud7af]")  # תמלול עברית לא אמור להכיל אנגלית או סינית
TARGETS = {"Screaming": "צרחה", "Shout": "צעקה", "Yell": "צעקה", "Baby cry, infant cry": "בכי",
           "Crying, sobbing": "בכי", "Whimper": "יבבה", "Wail, moan": "יללה", "Slap, smack": "חבטה או סטירה"}
KEYWORDS = "תשתוק, שתוק, שתקי, סתום, מטומטם, טיפש, תפסיק לבכות, אני אתן לך, מכה, תיכף תקבל, אורי, שקט, מטומטמת, טיפשה, די, רע, רעה, מעצבן, מעצבנת, תשתקי, תסתום, תסתמי, סתמי, תפסיקי לבכות, אידיוט, אידיוטית, דפוק, חרא, זבל, תתביישי, מפונק, מפונקת, בוכן, בוכנית, נמאס לי, אני אכה אותך, אני אחטוף לך, תיכף תקבלי, מכות, סטירה, אל תבכה, אל תבכי, תעמוד בפינה, תעמדי בפינה, ילד רע, ילדה רעה, אף אחד לא אוהב אותך"
_models = {}
DRIVE = os.getenv("DRIVE_DIR", "/content/drive/MyDrive/recordings")


def drive_files():
    return sorted(p for p in glob.glob(DRIVE + "/*")
                  if p.lower().endswith((".mp3", ".m4a", ".wav", ".aac", ".ogg", ".mp4", ".flac")))


def yamnet():
    if "y" not in _models:
        m = hub.load("https://tfhub.dev/google/yamnet/1")
        with open(m.class_map_path().numpy().decode()) as f:
            names = [r[2] for r in csv.reader(f)][1:]
        _models["y"] = (m, names)
    return _models["y"]


def whisper():
    if "w" not in _models:
        _models["w"] = WhisperModel(WHISPER, device="cuda" if GPU else "cpu",
                                    compute_type="float16" if GPU else "int8")
    return _models["w"]


def hms(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def load(path, af=None):
    cmd = ["ffmpeg", "-v", "error", "-i", path] + (["-af", af] if af else [])
    out = subprocess.run(cmd + ["-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16)


def scan(pcm):
    m, names = yamnet()
    cols = [names.index(k) for k in TARGETS if k in names]
    labs = np.array([TARGETS[names[c]] for c in cols])
    T, S, L = [], [], []
    step = SR * 600
    for o in range(0, len(pcm), step):
        x = pcm[o:o + step].astype(np.float32) / 32768
        if len(x) < SR:
            continue
        s = m(x)[0].numpy()[:, cols]
        T.append(o / SR + np.arange(len(s)) * HOP)
        S.append(s.max(1))
        L.append(labs[s.argmax(1)])
    return np.concatenate(T), np.concatenate(S), np.concatenate(L)


def find_events(T, S, L, thr):
    ev, cur = [], None
    for t, s, l in zip(T, S, L):
        if s < thr:
            continue
        if cur and t - cur["e"] <= 5:
            cur.update(e=t + WIN, n=cur["n"] + 1, sc=cur["sc"] + s * HOP, pk=max(cur["pk"], s))
            cur["labs"].append(l)
        else:
            if cur:
                ev.append(cur)
            cur = dict(s=t, e=t + WIN, n=1, sc=s * HOP, pk=s, labs=[l])
    if cur:
        ev.append(cur)
    ev = [e for e in ev if e["n"] >= 2]
    for e in ev:
        e["label"] = max(set(e["labs"]), key=e["labs"].count)
        e["lv"] = 2 if e["sc"] >= 8 or e["e"] - e["s"] >= 20 else 1 if e["sc"] >= 3 else 0
    return ev


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def transcribe(pcm, spans, progress):
    wh, segs = whisper(), []
    for k, (a, b) in enumerate(spans):
        x = pcm[int(a * SR):int(b * SR)].astype(np.float32) / 32768
        it, _ = wh.transcribe(x, language="he", vad_filter=True, beam_size=5, condition_on_previous_text=False,
                              no_speech_threshold=0.5, log_prob_threshold=-1.0)
        for s in it:
            t = s.text.strip()
            if (not t or s.avg_logprob < -1.0 or s.no_speech_prob > 0.6 or s.compression_ratio > 2.4
                    or BAD.search(t)):
                continue  # סינון המצאות של המודל
            segs.append((a + s.start, a + s.end, t))
        progress(0.2 + 0.75 * (k + 1) / len(spans), desc="מתמלל")
    return segs


def fetch(url):
    import gdown
    out = os.path.join(tempfile.mkdtemp(), "rec")
    p = gdown.download(url.strip(), out, quiet=True, fuzzy=True)
    if not p or not os.path.exists(p):
        raise gr.Error("לא הצלחתי להוריד. בדקו שהשיתוף הוא 'כל מי שיש לו את הקישור' ושהקישור מלא")
    return p


def run(f, d, url, thr, full, kws, progress=gr.Progress()):
    if not (f or d or url):
        raise gr.Error("בחרו קובץ הקלטה")
    if url and url.strip():
        progress(0, desc="מוריד מהדרייב")
        path = fetch(url)
    else:
        path = d or (f if isinstance(f, str) else f.name)
    progress(0, desc="טוען את ההקלטה")
    pcm = load(path)
    dur = len(pcm) / SR
    progress(0.1, desc="מחפש צרחות ובכי")
    T, S, L = scan(pcm)
    ev = find_events(T, S, L, thr)
    if full:
        spans = [[o, min(dur, o + 600)] for o in range(0, int(dur), 600)]
    else:
        spans = merge([(max(0, e["s"] - 12), min(dur, e["e"] + 12)) for e in ev])
    segs = transcribe(load(path, AF), spans, progress) if spans else []
    words = [w.strip() for w in re.split(r"[,\n]", kws) if w.strip()]
    # התאמה למילה שלמה, עם אפשרות לאותיות שימוש (ה, ו, ב, ל...) לפני מילים של 3 אותיות ומעלה
    pats = [(w, re.compile(r"(?<![א-ת])" + ("[והבלכמש]{0,2}" if len(w) >= 3 else "") + re.escape(w) + r"(?![א-ת])"))
            for w in words]
    for a, b, t in segs:
        hit = [w for w, p in pats if p.search(t)]
        if hit:
            ev.append(dict(s=a, e=b, label="מילה חשודה: " + hit[0], lv=1, sc=0, pk=1, n=1))
    ev.sort(key=lambda e: e["s"])
    for i, e in enumerate(ev, 1):
        e["id"] = i
    rows = [[e["id"], hms(e["s"]), round(e["e"] - e["s"]), e["label"], ["נמוכה", "בינונית", "גבוהה"][e["lv"]]] for e in ev]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.plot(T / 60, S, lw=.6)
    ax.axhline(thr, color="r", ls="--", lw=.8)
    for e in ev:
        ax.axvspan(e["s"] / 60, max(e["e"], e["s"] + 20) / 60, color="red", alpha=.25)
    ax.set_xlabel("minutes")
    ax.set_ylabel("score")
    fig.tight_layout()
    txt = os.path.join(tempfile.mkdtemp(), "transcript.txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(f"[{hms(a)}] {t}" for a, b, t in segs))
    choices = [f"#{e['id']} | {hms(e['s'])} | {e['label']}" for e in ev]
    state = dict(path=path, ev=ev, segs=segs)
    return fig, rows, gr.update(choices=choices, value=None), txt, state, f"נמצאו {len(ev)} רגעים לבדיקה. תמלול: {WHISPER} על {'GPU' if GPU else 'מעבד רגיל'}"


def pick(choice, state):
    if not choice or not state:
        return None, ""
    e = next(x for x in state["ev"] if x["id"] == int(re.match(r"#(\d+)", choice).group(1)))
    out = os.path.join(tempfile.mkdtemp(), "clip.mp3")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(max(0, e["s"] - 6)), "-t", str(e["e"] - e["s"] + 12),
                    "-i", state["path"], "-ac", "1", "-b:a", "64k", out], check=True)
    text = "\n".join(f"[{hms(a)}] {t}" for a, b, t in state["segs"] if b >= e["s"] - 12 and a <= e["e"] + 12)
    return out, text or "(אין דיבור מתומלל בקטע)"


with gr.Blocks(title="סורק הקלטות גן") as demo:
    gr.Markdown("# סורק הקלטות גן\nמעלים הקלטה ארוכה ומקבלים רשימת רגעים לבדיקה, עם נגן ותמלול לכל רגע.")
    st = gr.State()
    f = gr.File(label="קובץ הקלטה", file_types=["audio"])
    dd = gr.Dropdown(choices=drive_files(), label="או בחרו הקלטה מתיקיית recordings ב-Google Drive")
    rf = gr.Button("רענון רשימת הקבצים מהדרייב", size="sm")
    rf.click(lambda: gr.update(choices=drive_files()), None, dd)
    url = gr.Textbox(label="או הדביקו קישור שיתוף של קובץ מ-Google Drive (כל מי שיש לו את הקישור)")
    thr = gr.Slider(0.15, 0.7, 0.35, step=0.05, label="סף זיהוי (נמוך יותר = יותר התראות)")
    full = gr.Checkbox(label="תמלל את כל היום (איטי יותר, מאפשר חיפוש מילים בכל ההקלטה)")
    kws = gr.Textbox(KEYWORDS, label="מילים לחיפוש בתמלול, מופרדות בפסיק")
    go = gr.Button("התחל ניתוח", variant="primary")
    info = gr.Markdown()
    plot = gr.Plot(label="ציר זמן")
    table = gr.Dataframe(headers=["#", "שעה בהקלטה", "משך בשניות", "סוג", "חומרה"], interactive=False)
    sel = gr.Dropdown(label="בחרו רגע להאזנה")
    clip = gr.Audio(label="הקטע", type="filepath")
    seg = gr.Textbox(label="תמלול סביב הרגע", lines=6)
    dl = gr.File(label="תמלול מלא")
    go.click(run, [f, dd, url, thr, full, kws], [plot, table, sel, dl, st, info])
    sel.change(pick, [sel, st], [clip, seg])

if __name__ == "__main__":
    pw = os.getenv("APP_PASS")
    demo.queue().launch(server_name="0.0.0.0", share=bool(os.getenv("SHARE")),
                        auth=("parent", pw) if pw else None)
