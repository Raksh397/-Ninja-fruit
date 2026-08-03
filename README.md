# 🍉 Fruit Ninja — Hand Tracking Edition (Pro)

The classic **Fruit Ninja** game, but you slice fruits with **your own hand** — no mouse, no touchscreen. Your webcam tracks your index finger and turns it into a glowing blade!

Built with **Python + OpenCV + MediaPipe + NumPy**.

---

## 🎮 How to Run

```bash
pip install -r requirements.txt
python fruit_ninja.py
```

> The hand-tracking model (`models/hand_landmarker.task`, ~8 MB) is already included.
> If missing, the game downloads it automatically on first run.

## 🖐️ How to Play — Last Ninja Standing

Your **points are your life bar**. Start with **25 points** — drain to **0** and it's **GAME OVER**!

- Show your hand to the camera — a **glowing blade** follows your index finger.
- **Slice fruits** → **+1 point**
- 🍎 **Red apples** → **+2 points** (critical!)
- ⚡ Slice **3+ fruits fast** → **COMBO bonus**
- 💣 **Bomb** → **big explosion, -10 points**
- 🍂 **Miss a fruit** → **-1 point** (missing bombs is fine!)
- ☠️ **Points reach 0 → GAME OVER**
- 🏆 Your best run is **saved to `highscore.txt`**

The action ramps up over time: faster spawns, double fruits, more bombs!

### Controls
| Key / Action | Effect            |
|--------------|-------------------|
| `SPACE`      | Start / Restart   |
| `P`          | Pause / Resume    |
| `R`          | Back to menu      |
| `Q` / `ESC` / **window X** | Quit  |

## ✨ Features

- ✅ **Fullscreen** — automatically covers your entire screen
- ✅ **Fast tracking** — inference at 640×480 (~50 FPS), mapped to your full screen
- ✅ Instant swiping — every fast finger movement can slice, no lag
- ✅ Neon **glow blade** trail
- ✅ 6 fruit types + bombs with fuses 💣
- ✅ Fruits split into spinning halves, juice splashes, explosions, screen shake
- ✅ Combo system, critical apples, floating score popups
- ✅ **High score saved permanently** (`highscore.txt`)
- ✅ Gradient background, professional HUD and menu

## 🧪 Self-Test (no webcam needed)

```bash
python fruit_ninja.py --self-test
```

Runs 10 checks covering physics, slicing, bombs, score floor, endless mode and rendering.

## 📁 Files

```
fruit_ninja_game/
├── fruit_ninja.py          # the entire game
├── requirements.txt
├── README.md
├── highscore.txt           # your best score (auto-created)
└── models/
    └── hand_landmarker.task   # MediaPipe hand model
```

## 💡 Tips

- Play in a **well-lit room** for best tracking.
- Keep your hand **~40–80 cm** from the camera.
- **Fast, decisive swipes** slice better than slow movements!
