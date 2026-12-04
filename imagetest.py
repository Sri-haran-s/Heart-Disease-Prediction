import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import tensorflow as tf
import os

model = tf.keras.models.load_model("CNN.model")


data_dir = "data"  
class_names = os.listdir(data_dir)


IMG_SIZE = 50


def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    return img


def select_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )

    if not file_path:
        return

    img = preprocess_image(file_path)
    if img is None:
        messagebox.showerror("Error", "Invalid Image")
        return

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    result_label.config(
        text=f"Prediction: {class_names[class_index]}\nConfidence: {confidence:.2f}%"
    )


root = tk.Tk()
root.title("CNN Image Testing")
root.geometry("400x250")
root.configure(bg="#202124")

title = tk.Label(
    root,
    text="CNN Image Classification",
    font=("Arial", 16, "bold"),
    fg="white",
    bg="#202124"
)
title.pack(pady=20)

btn = tk.Button(
    root,
    text="Select Image",
    command=select_image,
    font=("Arial", 12),
    bg="#4CAF50",
    fg="white",
    padx=20,
    pady=10
)
btn.pack(pady=20)

result_label = tk.Label(
    root,
    text="Prediction: ",
    font=("Arial", 12),
    fg="cyan",
    bg="#202124"
)
result_label.pack(pady=20)

root.mainloop()
