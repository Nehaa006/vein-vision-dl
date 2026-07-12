# Vein Vision DL

## Environment Setup (Windows)

This project should run in a local virtual environment using Python 3.11.

### 1) Install Python 3.11 (via uv)

```powershell
uv python install 3.11
```

### 2) Create the project virtual environment

Run from the project root:

```powershell
uv venv --python 3.11 .venv
```

### 3) Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5) Verify

```powershell
python -V
pip list
```

Expected Python version: `3.11.x`

## Run

### Training

```powershell
python training/train.py
```

### Web app / deployment

```powershell
python deployment/vein_web.py
```

## Troubleshooting

- If `pip install -r requirements.txt` exits without installing anything, check file size:

```powershell
(Get-Item requirements.txt).Length
```

- If the size is `0`, restore the dependency entries in `requirements.txt` and rerun install.
- If you see compiler errors around `numpy` on Python 3.14, recreate `.venv` with Python 3.11 and reinstall.
