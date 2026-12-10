# How to Run Glass-GPT

One command starts **everything**: the backend (the AI model) and the frontend (the website).

---

## What you need

| Need | How to check | Get it |
|---|---|---|
| **Python 3.10 or newer** | `python --version` | [python.org/downloads](https://www.python.org/downloads/). Tick **"Add Python to PATH"** while installing |
| **Internet** (first run only) | n/a | Downloads Python packages and the ~550 MB model once |
| **~3 GB free disk** | n/a | Packages (~2 GB) + model (~550 MB) |
| **~2 GB free RAM** | n/a | Glass-GPT uses about 0.8 GB while running and 1.2 GB at peak while starting |

No GPU needed. No Node.js / npm needed.

---

## Run it

### Step 1: Open a terminal in the project folder

The project folder is the one containing `run.py`.

```bash
cd path/to/Glass-GPT
```

### Step 2: Start

```bash
python run.py
```

**Or on Windows:** just double-click **`start.bat`** in the project folder.

### Step 3: Use it

Your browser opens **http://127.0.0.1:8000** automatically when the model is ready.
If it doesn't, open that address yourself.

### Step 4: Stop

Press **Ctrl+C** in the terminal (or close the `start.bat` window).

---

## What happens when you run it

```mermaid
flowchart LR
    A["python run.py"] --> B{"Python packages<br/>installed?"}
    B -- "no (first run)" --> C["installs them<br/>~2–5 min"]
    B -- yes --> D{"model<br/>downloaded?"}
    C --> D
    D -- "no (first run)" --> E["downloads ~550 MB<br/>~1–3 min"]
    D -- yes --> F["loads model<br/>~2 s"]
    E --> F
    F --> G["opens browser<br/>127.0.0.1:8000"]
```

**First run:** a few minutes (installing + downloading).
**Every run after that:** ready in about 5 seconds.

What you'll see in the terminal:

```
INFO:     Started server process [12040]
INFO:     Waiting for application startup.
Loading Glass-GPT model ...
Model ready on cpu in 1.4s
Open http://127.0.0.1:8000
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Keep this terminal open while you use the website. Closing it stops the app.

---

## Using the website

| Part | What to do |
|---|---|
| **Prompt** | Type the start of a sentence |
| **Length** | How many words-pieces (tokens) to add |
| **Temperature** | `0` = always the safest word · `0.8` = balanced · `1.5+` = wild |
| **Top-k** | Only choose from the k most likely words |
| **Seed** | Type a number to get the same result every time |
| **Generate** | Starts writing. Text appears word by word |
| **Stop** | Stops writing immediately |
| **Look inside** (right side; click its title to fold it to the side) | Shows how your prompt is split into tokens and the top 10 next words. Click one to add it |
| **Model** (top bar) | Opens a side panel with the model's size and architecture |
| **Learn** (top bar) | 11 simple lessons with animations: how text becomes a prediction |
| **Architecture** (top bar) | Opens a page showing every step of a prediction ([guide](docs/ARCHITECTURE_PAGE.md)) |
| **Theme** (top bar) | Switches dark / light |

---

## Options

| I want to… | Run |
|---|---|
| Start without opening the browser | `python run.py --no-browser` |
| Use a different port (e.g. 9000) | PowerShell: `$env:GLASS_PORT="9000"; python run.py` · Command Prompt: `set GLASS_PORT=9000 && python run.py` |
| Open it from my phone on the same Wi-Fi | PowerShell: `$env:GLASS_HOST="0.0.0.0"; python run.py`, then open `http://<your PC's IP>:8000` on the phone (Windows may ask to allow Python through the firewall) |
| See / try the API | Open **http://127.0.0.1:8000/docs** while it's running |
| Check the model is correct | `cd backend` then `python -m scripts.verify` (should print `PASS`) |
| Generate in the terminal only | `cd backend` then `python -m scripts.generate "Once upon a time"` |

---

## Problems?

| You see | Fix |
|---|---|
| `'python' is not recognized` | Python isn't installed or not on PATH. Reinstall from python.org and tick **"Add Python to PATH"**, then open a new terminal. Or try `py run.py` |
| `Glass-GPT needs Python 3.10 or newer` | Install a newer Python from python.org |
| `can't open file '...run.py'` | You're in the wrong folder. `cd` into the folder that contains `run.py` |
| `error while attempting to bind on address ... 8000` / `address already in use` | Glass-GPT (or something else) is already running on port 8000. Close the other terminal, or use another port (see Options) |
| Package install fails | Run it yourself to see the error: `python -m pip install -r backend/requirements.txt` |
| Website says **"Backend offline"** | The terminal running `python run.py` was closed or crashed. Start it again |
| Website stuck on **"Loading model…"** | First run is still downloading the model. Watch the terminal |
| Download fails / very slow | Check your internet and run again; it continues where it stopped. Optional faster downloader: `pip install hf_xet` |
| Browser didn't open | Open **http://127.0.0.1:8000** manually |
| Generating feels slow | Normal on CPU: about 13 tokens per second. Use a smaller **Length** |

---

## More

- [README.md](README.md): what this project is
- [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md): which file does what
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): how the AI model works inside
