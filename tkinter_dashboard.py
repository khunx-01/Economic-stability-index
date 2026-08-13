# =========================================================
# ADVANCED ECONOMIC STABILITY FORECASTING MODEL
# PROFESSIONAL TKINTER GUI
# =========================================================

# =========================================================
# INSTALL REQUIRED LIBRARIES
# =========================================================
# pip install pandas numpy matplotlib scikit-learn

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================================
# MAIN WINDOW
# =========================================================

root = tk.Tk()

root.title("Economic Stability Forecasting System")
root.geometry("1350x760")
root.configure(bg="#0f172a")

# =========================================================
# COLORS
# =========================================================

BG_COLOR = "#0f172a"
CARD_COLOR = "#1e293b"
ACCENT = "#38bdf8"
TEXT = "#f8fafc"
BUTTON = "#2563eb"
BUTTON_HOVER = "#1d4ed8"
SUCCESS = "#22c55e"

# =========================================================
# STYLE
# =========================================================

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "Treeview",
    background="#1e293b",
    foreground="white",
    rowheight=28,
    fieldbackground="#1e293b",
    bordercolor="#1e293b"
)

style.configure(
    "Treeview.Heading",
    background=ACCENT,
    foreground="black",
    font=("Segoe UI", 10, "bold")
)

# =========================================================
# HEADER
# =========================================================

header = tk.Frame(
    root,
    bg=ACCENT,
    height=70
)

header.pack(fill="x")

title = tk.Label(
    header,
    text="ADVANCED ECONOMIC STABILITY FORECASTING SYSTEM",
    bg=ACCENT,
    fg="black",
    font=("Segoe UI", 22, "bold")
)

title.pack(pady=15)

# =========================================================
# LEFT CONTROL PANEL
# =========================================================

left_panel = tk.Frame(
    root,
    bg=CARD_COLOR,
    width=300
)

left_panel.pack(
    side="left",
    fill="y",
    padx=10,
    pady=10
)

# =========================================================
# RIGHT PANEL
# =========================================================

right_panel = tk.Frame(
    root,
    bg=BG_COLOR
)

right_panel.pack(
    side="right",
    expand=True,
    fill="both",
    padx=10,
    pady=10
)

# =========================================================
# VARIABLES
# =========================================================

df = None
model = None

# =========================================================
# BUTTON HOVER EFFECTS
# =========================================================

def on_enter(e):
    e.widget["background"] = BUTTON_HOVER

def on_leave(e):
    e.widget["background"] = BUTTON

# =========================================================
# LOAD DATA FUNCTION
# =========================================================

def load_data():

    global df

    file_path = filedialog.askopenfilename(
        filetypes=[("CSV Files", "*.csv")]
    )

    if file_path:

        try:

            df = pd.read_csv(file_path)

            # CLEAR OLD DATA
            data_table.delete(*data_table.get_children())

            # ADD NEW HEADINGS
            data_table["columns"] = list(df.columns)

            data_table["show"] = "headings"

            for col in df.columns:

                data_table.heading(col, text=col)

                data_table.column(
                    col,
                    width=120,
                    anchor="center"
                )

            # INSERT ROWS
            for row in df.head(20).values:

                data_table.insert(
                    "",
                    "end",
                    values=list(row)
                )

            status_label.config(
                text="Dataset Loaded Successfully",
                fg=SUCCESS
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

# =========================================================
# TRAIN MODEL FUNCTION
# =========================================================

def train_model():

    global df
    global model

    if df is None:

        messagebox.showwarning(
            "Warning",
            "Please load a dataset first."
        )

        return

    try:

        # =================================================
        # COPY DATASET
        # =================================================

        data = df.copy()

        # =================================================
        # CONVERT TEXT COLUMNS TO NUMERIC
        # =================================================

        categorical_cols = data.select_dtypes(
            include=['object']
        ).columns

        for col in categorical_cols:

            data[col] = (
                data[col]
                .astype("category")
                .cat.codes
            )

        # =================================================
        # FEATURES & TARGET
        # =================================================

        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        # =================================================
        # SCALE DATA
        # =================================================

        scaler = MinMaxScaler()

        X_scaled = scaler.fit_transform(X)

        # =================================================
        # TRAIN TEST SPLIT
        # =================================================

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y,
            test_size=0.2,
            random_state=42
        )

        # =================================================
        # MODEL SELECTION
        # =================================================

        selected_model = model_choice.get()

        if selected_model == "Random Forest":

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

        else:

            model = LogisticRegression(
                max_iter=1000
            )

        # =================================================
        # TRAIN MODEL
        # =================================================

        model.fit(X_train, y_train)

        # =================================================
        # MAKE PREDICTIONS
        # =================================================

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        report = classification_report(
            y_test,
            y_pred
        )

        # =================================================
        # DISPLAY RESULTS
        # =================================================

        results_box.delete("1.0", tk.END)

        results_box.insert(
            tk.END,
            f"MODEL USED: {selected_model}\n\n"
        )

        results_box.insert(
            tk.END,
            f"ACCURACY SCORE: {accuracy:.2f}\n\n"
        )

        results_box.insert(
            tk.END,
            "CLASSIFICATION REPORT:\n\n"
        )

        results_box.insert(
            tk.END,
            report
        )

        status_label.config(
            text="Model Trained Successfully",
            fg=SUCCESS
        )

        # =================================================
        # CLEAR OLD CHARTS
        # =================================================

        for widget in chart_frame.winfo_children():

            if widget != chart_title:
                widget.destroy()

        # =================================================
        # CONFUSION MATRIX
        # =================================================

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.imshow(cm)

        ax.set_title(
            "Confusion Matrix",
            fontsize=14
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for i in range(len(cm)):

            for j in range(len(cm)):

                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=12
                )

        chart = FigureCanvasTkAgg(
            fig,
            master=chart_frame
        )

        chart.draw()

        chart.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

    except Exception as e:

        messagebox.showerror(
            "Error",
            str(e)
        )

# =========================================================
# LEFT PANEL CONTENT
# =========================================================

control_title = tk.Label(
    left_panel,
    text="CONTROL PANEL",
    bg=CARD_COLOR,
    fg=TEXT,
    font=("Segoe UI", 18, "bold")
)

control_title.pack(pady=20)

# =========================================================
# MODEL DROPDOWN
# =========================================================

model_label = tk.Label(
    left_panel,
    text="Select Machine Learning Model",
    bg=CARD_COLOR,
    fg=TEXT,
    font=("Segoe UI", 12)
)

model_label.pack(pady=10)

model_choice = ttk.Combobox(
    left_panel,
    values=[
        "Random Forest",
        "Logistic Regression"
    ],
    state="readonly",
    font=("Segoe UI", 11)
)

model_choice.current(0)

model_choice.pack(
    pady=10,
    ipadx=10,
    ipady=5
)

# =========================================================
# BUTTONS
# =========================================================

load_btn = tk.Button(
    left_panel,
    text="LOAD DATASET",
    command=load_data,
    bg=BUTTON,
    fg="white",
    font=("Segoe UI", 12, "bold"),
    relief="flat",
    padx=15,
    pady=10,
    cursor="hand2"
)

load_btn.pack(
    pady=20,
    fill="x",
    padx=20
)

train_btn = tk.Button(
    left_panel,
    text="TRAIN MODEL",
    command=train_model,
    bg=BUTTON,
    fg="white",
    font=("Segoe UI", 12, "bold"),
    relief="flat",
    padx=15,
    pady=10,
    cursor="hand2"
)

train_btn.pack(
    pady=10,
    fill="x",
    padx=20
)

# HOVER EFFECTS
for btn in [load_btn, train_btn]:

    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)

# =========================================================
# STATUS LABEL
# =========================================================

status_label = tk.Label(
    left_panel,
    text="System Ready",
    bg=CARD_COLOR,
    fg=ACCENT,
    font=("Segoe UI", 11, "italic")
)

status_label.pack(
    side="bottom",
    pady=20
)

# =========================================================
# DATA TABLE
# =========================================================

table_frame = tk.Frame(
    right_panel,
    bg=CARD_COLOR
)

table_frame.pack(
    fill="both",
    expand=True
)

table_title = tk.Label(
    table_frame,
    text="Economic Dataset Preview",
    bg=CARD_COLOR,
    fg=TEXT,
    font=("Segoe UI", 16, "bold")
)

table_title.pack(pady=10)

data_table = ttk.Treeview(table_frame)

data_table.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=10
)

# =========================================================
# BOTTOM SECTION
# =========================================================

bottom_frame = tk.Frame(
    right_panel,
    bg=BG_COLOR
)

bottom_frame.pack(
    fill="both",
    expand=True
)

# =========================================================
# RESULTS FRAME
# =========================================================

results_frame = tk.Frame(
    bottom_frame,
    bg=CARD_COLOR
)

results_frame.pack(
    side="left",
    fill="both",
    expand=True,
    padx=5,
    pady=5
)

results_title = tk.Label(
    results_frame,
    text="Model Performance",
    bg=CARD_COLOR,
    fg=TEXT,
    font=("Segoe UI", 16, "bold")
)

results_title.pack(pady=10)

results_box = tk.Text(
    results_frame,
    bg="#111827",
    fg="#e5e7eb",
    font=("Consolas", 11),
    relief="flat"
)

results_box.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=10
)

# =========================================================
# CHART FRAME
# =========================================================

chart_frame = tk.Frame(
    bottom_frame,
    bg=CARD_COLOR
)

chart_frame.pack(
    side="right",
    fill="both",
    expand=True,
    padx=5,
    pady=5
)

chart_title = tk.Label(
    chart_frame,
    text="Visualization",
    bg=CARD_COLOR,
    fg=TEXT,
    font=("Segoe UI", 16, "bold")
)

chart_title.pack(pady=10)

# =========================================================
# RUN APPLICATION
# =========================================================

root.mainloop()