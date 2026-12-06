# PhishGuard — URL-Based Phishing Detection

A Windows-friendly Tkinter desktop application that trains two text-based classifiers (Logistic Regression and XGBoost) on a CSV dataset and compares their predictions for an entered URL/page string.

## Dataset

The app expects a CSV named `major.combined.csv` containing:
- `page`: URL or page-text sample
- `label`: `B` (Benign) or `M` (Malicious)

The original dataset is not included in this GitHub upload. Place `major.combined.csv` beside `url.py`, or choose a compatible CSV from the app.

## Run on Windows

1. Install Python 3.10 or newer.
2. Double-click `run.bat` (first launch creates a virtual environment and installs dependencies).
3. Choose a compatible dataset CSV if it is not present.
4. Click **Train Logistic Regression + XGBoost**.
5. Enter a URL/page string and click **Check URL**.

## Build a Windows executable

On Windows, run `build_windows.bat`. PyInstaller creates `dist\PhishGuard\PhishGuard.exe`. Distribute the entire `dist\PhishGuard` folder.

A Windows build is produced by the GitHub Actions workflow on pushes to `main`; download the `PhishGuard-Windows` artifact from the workflow run.

## Notes

- Metrics are computed on a stratified 20% hold-out split.
- Confusion matrix order is `[Benign, Malicious]`.
- The consensus is conservative: if either classifier predicts Malicious, the combined result is Malicious.
- This is a screening aid, not a guarantee that a website is safe.
