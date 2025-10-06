import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np
import pandas as pd
import random

# Load model and scaler
model = joblib.load('fraud_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load dataset to fetch random samples
df = pd.read_csv('creditcard.csv')

# Create GUI window
window = tk.Tk()
window.title("Credit Card Fraud Detection")
window.geometry("900x400")  # Wider and shorter window

# Instructions label
tk.Label(window, text="Enter transaction feature values (30 total):", font=("Arial", 14)).pack(pady=10)

# Frame for entries in grid
entries_frame = tk.Frame(window)
entries_frame.pack()

# List to hold entry widgets
entries = []

# Labels for features (Time, V1-V28, Amount)
feature_names = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']

# Arrange inputs in 5 rows and 6 columns (total 30)
rows = 5
cols = 6

for i, feature in enumerate(feature_names):
    r = i // cols
    c = i % cols
    frame = tk.Frame(entries_frame)
    frame.grid(row=r*2, column=c, padx=5, pady=2, sticky='w')  # row*2 to leave space for label and entry

    label = tk.Label(frame, text=f"{feature}:", width=10, anchor='w')
    label.pack()

    entry = tk.Entry(entries_frame, width=12)
    entry.grid(row=r*2+1, column=c, padx=5, pady=2)
    entries.append(entry)

# Buttons Frame - below the grid
buttons_frame = tk.Frame(window)
buttons_frame.pack(pady=15)

def predict():
    try:
        input_values = [float(entry.get()) for entry in entries]
        input_array = np.array([input_values])
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled)[0]

        if prediction == 1:
            message = "⚠️ Fraudulent Transaction Detected!"
        else:
            message = "✅ Genuine Transaction."

        messagebox.showinfo("Prediction Result", message)

    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numbers for all 30 features.")

def load_random_sample():
    random_index = random.randint(0, len(df) - 1)
    sample = df.iloc[random_index]

    for i, feature in enumerate(feature_names):
        entries[i].delete(0, tk.END)
        entries[i].insert(0, str(sample[feature]))

    messagebox.showinfo("Sample Loaded", f"Loaded sample from row {random_index}")

# Buttons
detect_button = tk.Button(buttons_frame, text="Detect Fraud", command=predict, font=("Arial", 14), bg="green", fg="white", width=15)
detect_button.pack(side=tk.LEFT, padx=10)

load_button = tk.Button(buttons_frame, text="Load Random Sample", command=load_random_sample, font=("Arial", 14), bg="blue", fg="white", width=18)
load_button.pack(side=tk.LEFT, padx=10)

window.mainloop()
