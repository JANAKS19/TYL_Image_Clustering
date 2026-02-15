import os
import shutil
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import threading
import subprocess


# --------------------------------
# White Background Detection (Your Previous Working Logic)
# --------------------------------

def is_white_background(image_np):

    h, w, _ = image_np.shape
    border = int(min(h, w) * 0.07)   # smaller border (7%)

    # Extract border
    bg = np.concatenate([
        image_np[:border,:,:].reshape(-1,3),
        image_np[-border:,:,:].reshape(-1,3),
        image_np[:, :border,:].reshape(-1,3),
        image_np[:, -border:,:].reshape(-1,3),
    ]).astype(np.float32)

    # Convert to grayscale brightness
    gray = 0.299 * bg[:,0] + 0.587 * bg[:,1] + 0.114 * bg[:,2]

    # Take only bright pixels (ignore object leak)
    bright_pixels = gray[gray > 150]

    if len(bright_pixels) < len(gray) * 0.4:
        return False

    mean_brightness = np.mean(bright_pixels)
    std_brightness = np.std(bright_pixels)

    # Color neutrality check
    color_diff = np.mean(
        np.abs(bg[:,0] - bg[:,1]) +
        np.abs(bg[:,1] - bg[:,2]) +
        np.abs(bg[:,0] - bg[:,2])
    )

    if (
        mean_brightness > 190 and
        std_brightness < 40 and
        color_diff < 40
    ):
        return True

    return False


# --------------------------------
# GUI App
# --------------------------------

class ImageClusteringApp:

    def __init__(self, root):
        self.root = root
        self.root.title("TYL Image Clustering AI")
        self.root.geometry("520x300")
        self.root.resizable(False, False)

        self.folder_path = tk.StringVar()

        tk.Label(root, text="Select Image Folder", font=("Arial", 14, "bold")).pack(pady=15)

        tk.Button(root, text="Browse Folder", width=20, command=self.browse_folder).pack()

        tk.Button(root, text="Start Processing", width=20, command=self.start_thread).pack(pady=15)

        self.progress = ttk.Progressbar(root, orient="horizontal", length=400, mode="determinate")
        self.progress.pack(pady=10)

        self.status_label = tk.Label(root, text="", font=("Arial", 10))
        self.status_label.pack()

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.folder_path.set(folder)

    def process_images(self):

        input_folder = self.folder_path.get()

        if not input_folder:
            messagebox.showerror("Error", "Please select a folder.")
            return

        image_extensions = (".jpg", ".jpeg", ".png")

        image_paths = [
            os.path.join(input_folder, f)
            for f in os.listdir(input_folder)
            if f.lower().endswith(image_extensions)
        ]

        if len(image_paths) == 0:
            messagebox.showerror("Error", "No images found.")
            return

        output_base = os.path.join(input_folder, "output_clusters")

        if os.path.exists(output_base):
            shutil.rmtree(output_base)

        white_folder = os.path.join(output_base, "white_background")
        creative_folder = os.path.join(output_base, "creative_background")

        os.makedirs(white_folder, exist_ok=True)
        os.makedirs(creative_folder, exist_ok=True)

        total = len(image_paths)

        for idx, path in enumerate(image_paths):
            try:
                pil_image = Image.open(path).convert("RGB")
                image_np = np.array(pil_image)

                if is_white_background(image_np):
                    shutil.copy(path, white_folder)
                else:
                    shutil.copy(path, creative_folder)

            except Exception as e:
                print(f"Error processing {path}: {e}")

            percent = int(((idx + 1) / total) * 100)
            self.progress["value"] = percent
            self.status_label.config(
                text=f"Processing {idx+1}/{total} images ({percent}%)"
            )
            self.root.update_idletasks()

        messagebox.showinfo("Success", f"Done!\nOutput saved in:\n{output_base}")
        self.status_label.config(text="Completed.")

        # Auto open output folder (Windows)
        # subprocess.Popen(f'explorer "{output_base}"')

    def start_thread(self):
        threading.Thread(target=self.process_images, daemon=True).start()


# --------------------------------
# Run
# --------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClusteringApp(root)
    root.mainloop()
