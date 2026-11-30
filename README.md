# Amazon Review Explorer

Analyze an English product review locally with Streamlit. The app shows its top three LDA topics and the Negative, Neutral and Positive RoBERTa probabilities. It uses CPU inference.

## Windows PowerShell

Use 64-bit CPython 3.12. This machine was tested with Python 3.12.12 from the base Anaconda installation. On a different Windows PC, install [64-bit Python 3.12 with the Windows launcher](https://www.python.org/downloads/release/python-31210/) and use that machine's project path.

### First-time setup and launch

```powershell
Set-Location -LiteralPath 'F:\github\amazon-review-explorer'
if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } elseif (Test-Path -LiteralPath "$env:ProgramData\anaconda3\python.exe") {
        & "$env:ProgramData\anaconda3\python.exe" -m venv .venv
    } else {
        throw 'Install 64-bit Python 3.12 with the Windows launcher first.'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip installation failed.' }
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
.\.venv\Scripts\python.exe prepare.py
if ($LASTEXITCODE -ne 0) { throw 'Model preparation failed.' }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Subsequent launches

```powershell
Set-Location -LiteralPath 'F:\github\amazon-review-explorer'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## macOS Terminal

Run the commands from the project root. Use macOS 14 or later. On Apple Silicon, install native arm64 Python 3.12 and open Terminal without Rosetta. The version check should print 3.12.x and arm64. [Python 3.12 macOS installer](https://www.python.org/downloads/release/python-31210/)

### First-time setup on Apple Silicon

```bash
python3.12 -c 'import platform; print(platform.python_version(), platform.machine())'
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install torch==2.7.1
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python prepare.py
```

### Subsequent launches on Apple Silicon

```bash
./.venv/bin/python -m streamlit run app.py
```

### Intel Mac setup and launch

Conda-forge provides the Intel CPU build of PyTorch 2.7.1. Install [x86-64 Miniforge](https://github.com/conda-forge/miniforge#requirements-and-installers) and reopen Terminal before setup.

```bash
conda create --yes --prefix ./.intel-env --override-channels -c conda-forge python=3.12 pytorch-cpu=2.7.1 numpy=2.2.6 pip
conda activate ./.intel-env
python -m pip install -r requirements.txt
python prepare.py
```

On subsequent launches from the project root, run the following.

```bash
conda activate ./.intel-env
python -m streamlit run app.py
```

## Open, stop, and verify

Open [the local app](http://127.0.0.1:8501/) and click **Analyze**. Press Ctrl+C in the server's terminal to stop it. If port 8501 is busy, append `--server.port 8502` to the launch command and open [port 8502](http://127.0.0.1:8502/).

First-time setup needs network access if dependencies or model files are missing. `prepare.py` verifies the bundled fitted LDA model and topic labels in `models/`. The fitted model contains its 5,411-term vocabulary. If either LDA file is missing, restore it from this project. Setup also reuses the local RoBERTa snapshot or fetches revision `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` and verifies its SHA-256 checksums. Keep the roughly 501 MB snapshot under `models/roberta/` for offline use. [Pinned Cardiff NLP checkpoint](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)

Run `verify.py` with the same interpreter used to launch the app for an offline check of the 13 labels, preprocessing and sample predictions. The migrated app was tested directly on Windows 11 x64 with Chrome, including offline restart and fresh inference. Apple Silicon and Intel macOS still need a native smoke test. On the presentation Mac, complete setup before class, disconnect the network, launch the app, and analyze a new review.

For a short demo, analyze the prefilled headphones review, then replace it with “The headphones sound great.” On Windows, Audio Quality rose from 40.0% to 59.2%, and the Positive probability rose from 22.2% to 97.7%. Then invite someone to type a review of their own.
