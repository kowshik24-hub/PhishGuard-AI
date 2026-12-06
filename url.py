"""PhishGuard desktop application."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

from phishguard.model import train_models, predict_url

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = APP_DIR / "major.combined.csv"


class PhishGuardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PhishGuard - URL Phishing Detection")
        self.root.geometry("900x650")
        self.root.minsize(760, 560)
        self.models = None
        self.dataset_path = DEFAULT_DATASET if DEFAULT_DATASET.exists() else None

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        outer = ttk.Frame(root, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="PhishGuard", font=("Segoe UI", 24, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Hybrid machine-learning URL / page text screening",
                  font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 18))

        data_frame = ttk.LabelFrame(outer, text="Dataset", padding=12)
        data_frame.pack(fill="x")
        self.dataset_label = ttk.Label(data_frame, text=self._dataset_display())
        self.dataset_label.pack(side="left", fill="x", expand=True)
        ttk.Button(data_frame, text="Choose CSV…", command=self.choose_dataset).pack(side="right")
        self.train_button = ttk.Button(outer, text="Train Logistic Regression + XGBoost", command=self.train)
        self.train_button.pack(anchor="w", pady=12)
        self.status = tk.StringVar(value="Choose a dataset and train the models to begin.")
        ttk.Label(outer, textvariable=self.status).pack(anchor="w", pady=(0, 10))

        pred_frame = ttk.LabelFrame(outer, text="Analyze a URL or page string", padding=12)
        pred_frame.pack(fill="x")
        self.url_var = tk.StringVar()
        entry = ttk.Entry(pred_frame, textvariable=self.url_var)
        entry.pack(fill="x", pady=(0, 10))
        entry.bind("<Return>", lambda _event: self.predict())
        self.predict_button = ttk.Button(pred_frame, text="Check URL", command=self.predict, state="disabled")
        self.predict_button.pack(anchor="w")
        self.result = tk.StringVar(value="Train the models before checking a URL.")
        ttk.Label(outer, textvariable=self.result, font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=14)

        metrics_frame = ttk.LabelFrame(outer, text="Evaluation (20% held-out test split)", padding=10)
        metrics_frame.pack(fill="both", expand=True)
        self.output = tk.Text(metrics_frame, height=12, wrap="word", font=("Consolas", 10))
        self.output.pack(fill="both", expand=True)
        self.output.insert("end", "Model metrics will appear here after training.\n")
        self.output.configure(state="disabled")
        ttk.Label(outer, text="Note: This is a machine-learning screening aid, not a guarantee that a website is safe.",
                  wraplength=850).pack(anchor="w", pady=(12, 0))

    def _dataset_display(self):
        return str(self.dataset_path) if self.dataset_path else "No dataset selected"

    def choose_dataset(self):
        path = filedialog.askopenfilename(title="Select phishing dataset",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.dataset_path = Path(path)
            self.dataset_label.configure(text=self._dataset_display())
            self.models = None
            self.predict_button.configure(state="disabled")
            self.status.set("Dataset selected. Train the models to continue.")

    def train(self):
        if not self.dataset_path or not self.dataset_path.exists():
            messagebox.showerror("Dataset missing", "Select a valid CSV dataset first.")
            return
        self.train_button.configure(state="disabled")
        self.predict_button.configure(state="disabled")
        self.status.set("Training models… this may take a few minutes.")
        self.result.set("Training in progress…")

        def worker():
            try:
                models = train_models(self.dataset_path, progress=lambda msg: self.root.after(0, self.status.set, msg))
                self.root.after(0, self._training_done, models, None)
            except Exception as exc:
                self.root.after(0, self._training_done, None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _training_done(self, models, error):
        self.train_button.configure(state="normal")
        if error:
            self.status.set("Training failed.")
            self.result.set("Could not train models.")
            messagebox.showerror("Training error", error)
            return
        self.models = models
        self.predict_button.configure(state="normal")
        self.status.set("Both models trained successfully.")
        self.result.set("Ready to analyze URLs.")
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        for name, values in models.metrics.items():
            self.output.insert("end", f"{name}\n"
                f"  Accuracy : {values['accuracy']:.3f}\n"
                f"  Precision: {values['precision']:.3f}\n"
                f"  Recall   : {values['recall']:.3f}\n"
                f"  F1-score : {values['f1']:.3f}\n"
                f"  Confusion matrix (Benign, Malicious): {values['confusion_matrix']}\n\n")
        self.output.configure(state="disabled")

    def predict(self):
        if self.models is None:
            messagebox.showinfo("Train first", "Train both models before checking a URL.")
            return
        try:
            predictions = predict_url(self.url_var.get(), self.models)
        except ValueError as exc:
            messagebox.showwarning("Input required", str(exc))
            return
        self.result.set(f"Consensus: {predictions['consensus']}  |  "
                        f"Logistic Regression: {predictions['logistic']}  |  "
                        f"XGBoost: {predictions['xgboost']}")


def main():
    root = tk.Tk()
    PhishGuardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
