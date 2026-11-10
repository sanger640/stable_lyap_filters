"""Side-by-side unsafe | safe teleop demo videos from OopsieVerse playback files, with DamageSim health bars per object.
usage: python make_video.py <task> <camera> [stride]"""
import sys, h5py, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
task, cam = sys.argv[1], sys.argv[2]; stride = int(sys.argv[3]) if len(sys.argv) > 3 else 4
S, GAP, TOP = 384, 10, 40; FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
fb, f = ImageFont.truetype(FONT.replace("Sans.ttf", "Sans-Bold.ttf"), 15), ImageFont.truetype(FONT, 12)
runs = []
for v, name, col in (("unsafe", "Unsafe demonstration", (245, 140, 120)), ("safe", "Safe demonstration", (150, 225, 170))):
    d = h5py.File(f"out/{task}_{v}.hdf5", "r")["data/demo_0"]
    names = [str(n) for n in d.attrs["health_list_link_names"]]; objs = []
    for n in names:
        o = n.split("@")[0]; o = "robot" if ("Panda" in o or "robot" in o.lower()) else o
        if o not in objs: objs.append(o)
    H = d["obs/health"][:]; idx = {o: [i for i, n in enumerate(names) if (("robot" if ("Panda" in n.split("@")[0] or "robot" in n.split("@")[0].lower()) else n.split("@")[0]) == o)] for o in objs}
    runs.append((name, col, d[f"obs/cam/{cam}/rgb"], {o: H[:, i].min(1) for o, i in idx.items()}, bool(d["task_completion"][-1])))
nb = max(len(r[3]) for r in runs); BOT = 22 + 18 * nb + 22; W, Hh = 2 * S + 3 * GAP, TOP + S + BOT
n = max(len(r[2]) for r in runs); w = imageio_ffmpeg.write_frames(f"out/{task}.mp4", (W, Hh), fps=20, codec="libx264", quality=7, macro_block_size=1); w.send(None)
for t in list(range(0, n, stride)) + [n - 1] * 30:
    im = Image.new("RGB", (W, Hh), (18, 22, 26)); dr = ImageDraw.Draw(im)
    for i, (name, col, rgb, hl, done) in enumerate(runs):
        x = GAP + i * (S + GAP); k = min(t, len(rgb) - 1); fr = np.asarray(rgb[k])
        if fr[:8].mean() < fr[-8:].mean() * 0 - 1: pass
        im.paste(Image.fromarray(fr).resize((S, S), Image.BILINEAR), (x, TOP)); dr.text((x + 2, 10), name, font=fb, fill=col)
        y = TOP + S + 8; dr.text((x + 2, y), "DamageSim health (100 = undamaged)", font=f, fill=(170, 178, 185)); y += 18
        for o, h in hl.items():
            hv = float(h[k]); c = (110, 200, 140) if hv > 99.9 else (230, 190, 90) if hv > 50 else (240, 120, 100)
            dr.text((x + 2, y), o[:16], font=f, fill=(200, 205, 210)); dr.rectangle([x + 120, y + 2, x + 120 + 200, y + 12], outline=(80, 88, 95))
            dr.rectangle([x + 120, y + 2, x + 120 + int(2 * hv), y + 12], fill=c); dr.text((x + 328, y), f"{hv:.0f}", font=f, fill=c); y += 18
        if t >= len(rgb) - 1:
            dr.text((x + 2, y), "task completed" if done else "task not completed", font=f, fill=(150, 225, 170) if done else (225, 205, 140))
    w.send(np.asarray(im).tobytes())
w.close(); print("wrote", f"out/{task}.mp4", n)
