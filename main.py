import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk


def calc_kullback(d1: float, d2: float, alpha: float, beta: float) -> float:
    denom = alpha + beta
    if denom <= 1e-12:
        return 0.0
    val = 0.5 * np.log2(max((d1 + d2) / denom, 1e-12)) * ((d1 + d2) - denom)
    return float(val) if np.isfinite(val) else 0.0


def calc_shannon(d1: float, d2: float, alpha: float, beta: float) -> float:
    def term(num: float, den: float) -> float:
        if num <= 1e-12 or den <= 1e-12:
            return 0.0
        p = num / den
        if p <= 1e-12 or p >= 1.0 - 1e-12:
            return 0.0
        return float(p * np.log2(p))

    t1 = term(alpha, alpha + d2)
    t2 = term(d1, d1 + beta)
    t3 = term(beta, d1 + beta)
    t4 = term(d2, alpha + d2)
    e_val = 1.0 + 0.5 * (t1 + t2 + t3 + t4)
    return float(e_val) if np.isfinite(e_val) else 0.0


class RecognitionSystem:
    def __init__(self, m: int, N: int, l: int):
        self.m = m
        self.N = N
        self.l = l
        self.Y = []
        self.X = []
        self.step_KD = 25
        self.base_center = None
        self.VD = None
        self.ND = None
        self.base = 1
        self.EV = []
        self.PARA = []
        self.isteached = False

        # Масиви оптимізації для m класів (Завдання 4)
        self.DO = []
        self.EM = []
        self.A = []
        self.B = []
        self.D1 = []
        self.D2 = []

        # Криві для базового класу (Завдання 5)
        self.radii = []
        self.E_curve = []
        self.J_curve = []
        self.in_work_area = []
        self.best_radius = 1

    def new_input_description(self, matrices_2d: list[np.ndarray]):
        self.Y = matrices_2d
        self.X = []
        self.EV = []
        self.PARA = []
        self.isteached = False
        return self.Y

    def build_binary_and_ev(self, base_class: int = 1, step_kd: int = 25):
        if not self.Y or len(self.Y) < 2:
            raise ValueError("Завантажте щонайменше 2 зображення класів.")
        if not (1 <= base_class <= len(self.Y)):
            raise ValueError(f"Базовий клас має бути в межах 1..{len(self.Y)}.")
        if not (0 <= step_kd <= 255):
            raise ValueError("Крок delta має бути в межах 0..255.")

        self.base = base_class
        self.step_KD = step_kd

        base_matrix = self.Y[self.base - 1].astype(np.float64)
        self.base_center = np.mean(base_matrix, axis=0)
        self.ND = self.base_center - self.step_KD
        self.VD = self.base_center + self.step_KD

        self.X = []
        self.EV = []
        for mat in self.Y:
            m_float = mat.astype(np.float64)
            bin_mat = ((m_float > self.ND) & (m_float < self.VD)).astype(np.int32)
            self.X.append(bin_mat)
            ev_vec = (np.mean(bin_mat, axis=0) > 0.5).astype(np.int32)
            self.EV.append(ev_vec)

        self.PARA = []
        for i in range(len(self.EV)):
            best_j = None
            best_dist = float("inf")
            for j in range(len(self.EV)):
                if i == j:
                    continue
                dist = int(np.sum(self.EV[i] != self.EV[j]))
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
            self.PARA.append(best_j)

    def metrics_for_radius(self, curr_idx: int, neigh_idx: int, radius: int):
        n_own = max(1, self.X[curr_idx].shape[0])
        n_neigh = max(1, self.X[neigh_idx].shape[0])

        dist_own = np.sum(self.X[curr_idx] != self.EV[curr_idx][np.newaxis, :], axis=1)
        dist_neigh = np.sum(self.X[neigh_idx] != self.EV[curr_idx][np.newaxis, :], axis=1)

        k1 = int(np.sum(dist_own <= radius))
        k2 = int(np.sum(dist_neigh <= radius))

        d1 = k1 / n_own
        alpha = 1.0 - d1
        beta = k2 / n_neigh
        d2 = 1.0 - beta

        e_val = calc_shannon(d1, d2, alpha, beta)
        j_val = calc_kullback(d1, d2, alpha, beta)
        return d1, alpha, beta, d2, e_val, j_val

    def optimize_containers(self, base_class: int = 1, step_kd: int = 25):
        self.build_binary_and_ev(base_class=base_class, step_kd=step_kd)

        max_r = max(1, self.N)
        radii_grid = list(range(1, max_r + 1))

        self.DO = []
        self.EM = []
        self.A = []
        self.B = []
        self.D1 = []
        self.D2 = []

        for c_idx in range(self.m):
            n_idx = self.PARA[c_idx]
            best_r = 1
            best_e = -1.0
            best_stats = (0.0, 1.0, 0.0, 1.0)

            r_list, e_list, j_list, work_list = [], [], [], []

            for r in radii_grid:
                d1, alpha, beta, d2, e_val, j_val = self.metrics_for_radius(c_idx, n_idx, r)
                in_work = (0.5 <= d1 <= 1.0) and (0.5 <= d2 <= 1.0)

                if c_idx == (self.base - 1):
                    r_list.append(r)
                    e_list.append(e_val)
                    j_list.append(j_val)
                    work_list.append(in_work)

                if in_work and e_val > best_e:
                    best_e = e_val
                    best_r = r
                    best_stats = (d1, alpha, beta, d2)

            if best_e < 0.0:
                for r in radii_grid:
                    d1, alpha, beta, d2, e_val, _ = self.metrics_for_radius(c_idx, n_idx, r)
                    if e_val > best_e:
                        best_e = e_val
                        best_r = r
                        best_stats = (d1, alpha, beta, d2)

            self.DO.append(best_r)
            self.EM.append(round(best_e, 4))
            self.D1.append(round(best_stats[0], 4))
            self.A.append(round(best_stats[1], 4))
            self.B.append(round(best_stats[2], 4))
            self.D2.append(round(best_stats[3], 4))

            if c_idx == (self.base - 1):
                self.radii = r_list
                self.E_curve = e_list
                self.J_curve = j_list
                self.in_work_area = work_list
                self.best_radius = best_r

        self.isteached = True


def load_brightness_matrix(path: str) -> tuple[np.ndarray, tuple[int, int]]:
    img = Image.open(path).convert("L")
    width, height = img.size
    matrix = np.array(img, dtype=np.int32)
    return matrix, (width, height)


class Lab15Window:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Лабораторна робота № 15 — Варіант 4")
        self.tk_images = []
        self.model: RecognitionSystem | None = None

        top_frame = tk.Frame(root)
        top_frame.pack(pady=8)

        tk.Label(top_frame, text="Класів:").grid(row=0, column=0, padx=4)
        self.classes_entry = tk.Entry(top_frame, width=6)
        self.classes_entry.insert(0, "2")
        self.classes_entry.grid(row=0, column=1, padx=4)

        tk.Label(top_frame, text="Базовий клас:").grid(row=0, column=2, padx=4)
        self.base_entry = tk.Entry(top_frame, width=6)
        self.base_entry.insert(0, "1")
        self.base_entry.grid(row=0, column=3, padx=4)

        tk.Label(top_frame, text="Крок delta (0..255):").grid(row=0, column=4, padx=4)
        self.delta_entry = tk.Entry(top_frame, width=6)
        self.delta_entry.insert(0, "25")
        self.delta_entry.grid(row=0, column=5, padx=4)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=4)

        tk.Button(
            btn_frame,
            text="1. Завантажити зображення",
            command=self.on_load_images
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="2. Розрахувати оптимізацію та критерії",
            command=self.on_optimize
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="3. Графік КФЕ та радіусів",
            command=self.on_show_plots
        ).pack(side="left", padx=5)

        self.stats_label = tk.Label(root, text="Зображення ще не завантажено", justify="left")
        self.stats_label.pack(pady=5)

        self.preview_frame = tk.Frame(root)
        self.preview_frame.pack(pady=6)

        self.result_text = tk.Text(root, height=14, width=95)
        self.result_text.pack(padx=10, pady=6)

    def clear_previews(self):
        for widget in self.preview_frame.winfo_children():
            widget.destroy()
        self.tk_images.clear()

    def show_images_row(self, pil_images: list[Image.Image], captions: list[str]):
        self.clear_previews()
        for im, cap in zip(pil_images, captions):
            col = tk.Frame(self.preview_frame)
            col.pack(side="left", padx=10)
            th = im.copy()
            th.thumbnail((120, 120))
            photo = ImageTk.PhotoImage(th)
            self.tk_images.append(photo)
            tk.Label(col, image=photo).pack()
            tk.Label(col, text=cap).pack()

    def on_load_images(self):
        try:
            num_classes = int(self.classes_entry.get().strip())
            if num_classes < 2:
                messagebox.showerror("Помилка", "Потрібно мінімум 2 класи.")
                return
        except ValueError:
            messagebox.showerror("Помилка", "Введіть ціле число класів.")
            return

        paths = filedialog.askopenfilenames(
            title="Оберіть файли зображень для класів (4 варіант)",
            filetypes=[("Зображення", "*.bmp *.jpg *.jpeg"), ("Усі файли", "*.*")]
        )
        if not paths:
            return

        if len(paths) != num_classes:
            messagebox.showerror(
                "Помилка кількості",
                f"Задано класів: {num_classes}, а обрано зображень: {len(paths)}."
            )
            return

        matrices = []
        sizes = []
        pil_orig = []
        captions = []

        for idx, p in enumerate(paths, start=1):
            try:
                mat, size = load_brightness_matrix(p)
                matrices.append(mat)
                sizes.append(size)
                pil_orig.append(Image.open(p).convert("RGB"))
                captions.append(f"Клас {idx}")
            except Exception as exc:
                messagebox.showerror("Помилка файлу", f"Не вдалося обробити {p}:\n{exc}")
                return

        if any(s != sizes[0] for s in sizes):
            messagebox.showerror(
                "Помилка розмірності",
                f"Зображення мають різні розміри: {sizes}."
            )
            return

        height, width = matrices[0].shape
        self.model = RecognitionSystem(m=num_classes, N=width, l=height)
        self.model.new_input_description(matrices)

        self.stats_label.config(
            text=(
                f"Класів (m): {self.model.m} | Ознак (N): {self.model.N} | "
                f"Реалізацій (l): {self.model.l} | Розмір: {width}x{height}"
            )
        )
        self.show_images_row(pil_orig, captions)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(
            tk.END,
            "Зображення завантажено. Натисніть '2. Розрахувати оптимізацію та критерії'.\n"
        )

    def on_optimize(self):
        if self.model is None or not self.model.Y:
            messagebox.showwarning("Увага", "Спочатку завантажте зображення.")
            return

        try:
            base_class = int(self.base_entry.get().strip())
            step_kd = int(self.delta_entry.get().strip())
            self.model.optimize_containers(base_class=base_class, step_kd=step_kd)
        except Exception as exc:
            messagebox.showerror("Помилка", str(exc))
            return

        curr_idx = self.model.base - 1
        neigh_idx = self.model.PARA[curr_idx]
        d1, alpha, beta, d2, e_val, j_val = self.model.metrics_for_radius(
            curr_idx, neigh_idx, self.model.best_radius
        )

        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(
            tk.END,
            f"Базовий клас: {curr_idx + 1} | Найближчий сусід: {neigh_idx + 1} | delta = {self.model.step_KD}\n"
            f"Оптимальний радіус (DO[{curr_idx + 1}]): {self.model.best_radius} (робоча область D1, D2 у [0.5, 1])\n"
            f"Точнісні характеристики при r={self.model.best_radius}: D1={d1:.4f}, alpha={alpha:.4f}, beta={beta:.4f}, D2={d2:.4f}\n"
            f"Критерій Шеннона E={e_val:.4f} | Критерій Кульбака J={j_val:.4f}\n\n"
            f"--- Масиви оптимізації для m={self.model.m} класів ---\n"
            f"DO[1..m] (оптимальні радіуси): {self.model.DO}\n"
            f"EM[1..m] (значення критерію):   {self.model.EM}\n"
            f"D1[1..m] (перша достовірність): {self.model.D1}\n"
            f"A[1..m]  (помилка 1 роду alpha): {self.model.A}\n"
            f"B[1..m]  (помилка 2 роду beta):  {self.model.B}\n"
            f"D2[1..m] (друга достовірність): {self.model.D2}\n"
        )

    def on_show_plots(self):
        if self.model is None or not self.model.isteached:
            messagebox.showwarning("Увага", "Спочатку виконайте крок 2.")
            return

        # 1. Вікно графіка КФЕ від радіуса контейнера з робочою областю
        win = tk.Toplevel(self.root)
        win.title("Залежність КФЕ (Шеннон E та Кульбак J) від радіуса контейнера")

        w, h = 780, 440
        pad_l, pad_r, pad_t, pad_b = 65, 30, 50, 55
        canvas = tk.Canvas(win, width=w, height=h, bg="white")
        canvas.pack(padx=10, pady=10)

        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b

        r_min = min(self.model.radii)
        r_max = max(self.model.radii)
        vals = self.model.E_curve + self.model.J_curve
        y_min = min(0.0, float(min(vals))) - 0.1
        y_max = max(1.0, float(max(vals))) + 0.1

        def to_xy(r_val: float, y_val: float) -> tuple[float, float]:
            x = pad_l + ((r_val - r_min) / max(1, r_max - r_min)) * plot_w
            y = pad_t + (1.0 - (y_val - y_min) / max(1e-9, y_max - y_min)) * plot_h
            return x, y

        for r_val, is_w in zip(self.model.radii, self.model.in_work_area):
            if is_w:
                x_px, _ = to_xy(r_val, y_min)
                step_px = plot_w / max(1, r_max - r_min)
                canvas.create_rectangle(
                    x_px - step_px / 2,
                    pad_t,
                    x_px + step_px / 2,
                    pad_t + plot_h,
                    fill="#e8f5e9",
                    outline=""
                )

        canvas.create_rectangle(pad_l, pad_t, pad_l + plot_w, pad_t + plot_h, outline="#888888")

        def draw_curve(y_arr: list[float], color: str):
            pts = []
            for r_val, y_val in zip(self.model.radii, y_arr):
                px, py = to_xy(float(r_val), float(y_val))
                pts.extend([px, py])
            if len(pts) >= 4:
                canvas.create_line(pts, fill=color, width=2)

        draw_curve(self.model.E_curve, "blue")
        draw_curve(self.model.J_curve, "green")

        opt_x, _ = to_xy(float(self.model.best_radius), y_min)
        canvas.create_line(opt_x, pad_t, opt_x, pad_t + plot_h, fill="red", width=2, dash=(4, 2))
        canvas.create_text(
            opt_x,
            pad_t - 10,
            text=f"Opt R = {self.model.best_radius}",
            fill="red",
            font=("Arial", 9, "bold")
        )

        canvas.create_text(pad_l + plot_w / 2, h - 18, text="Радіус контейнера (кількість ознак)", font=("Arial", 9))
        canvas.create_text(20, pad_t + plot_h / 2, text="Критерій", angle=90, font=("Arial", 9))

        canvas.create_line(pad_l + 10, 22, pad_l + 30, 22, fill="blue", width=2)
        canvas.create_text(pad_l + 35, 22, text="Шеннон (E)", anchor="w", font=("Arial", 8))

        canvas.create_line(pad_l + 120, 22, pad_l + 140, 22, fill="green", width=2)
        canvas.create_text(pad_l + 145, 22, text="Кульбак (J)", anchor="w", font=("Arial", 8))

        canvas.create_rectangle(pad_l + 235, 17, pad_l + 247, 27, fill="#e8f5e9", outline="#888888")
        canvas.create_text(pad_l + 252, 22, text="Робоча область [0.5..1]", anchor="w", font=("Arial", 8))

        # 2. Вікно розподілу реалізацій між поточним класом і сусідом з оптимальними радіусами
        curr_idx = self.model.base - 1
        neigh_idx = self.model.PARA[curr_idx]
        r_curr = self.model.DO[curr_idx]
        r_neigh = self.model.DO[neigh_idx]

        d_c_c = np.sum(self.model.X[curr_idx] != self.model.EV[curr_idx][np.newaxis, :], axis=1).astype(np.float64)
        d_c_n = np.sum(self.model.X[curr_idx] != self.model.EV[neigh_idx][np.newaxis, :], axis=1).astype(np.float64)
        d_n_c = np.sum(self.model.X[neigh_idx] != self.model.EV[curr_idx][np.newaxis, :], axis=1).astype(np.float64)
        d_n_n = np.sum(self.model.X[neigh_idx] != self.model.EV[neigh_idx][np.newaxis, :], axis=1).astype(np.float64)

        win2 = tk.Toplevel(self.root)
        win2.title(f"Розподіл реалізацій та оптимальні радіуси (DO[{curr_idx+1}]={r_curr}, DO[{neigh_idx+1}]={r_neigh})")

        w2, h2 = 780, 440
        c2 = tk.Canvas(win2, width=w2, height=h2, bg="white")
        c2.pack(padx=10, pady=10)

        x_left = 120
        x_right = w2 - 120
        y_axis = 115

        c2.create_line(x_left, y_axis, x_right, y_axis, fill="#333333", width=2)
        c2.create_oval(x_left - 7, y_axis - 7, x_left + 7, y_axis + 7, fill="blue", outline="black")
        c2.create_text(x_left, y_axis - 22, text=f"Центр {curr_idx + 1} (R={r_curr})", fill="blue", font=("Arial", 9, "bold"))

        c2.create_oval(x_right - 7, y_axis - 7, x_right + 7, y_axis + 7, fill="red", outline="black")
        c2.create_text(x_right, y_axis - 22, text=f"Центр {neigh_idx + 1} (R={r_neigh})", fill="red", font=("Arial", 9, "bold"))

        max_dist = max(1.0, float(max(np.max(d_c_c), np.max(d_c_n), np.max(d_n_c), np.max(d_n_n), r_curr, r_neigh)))
        span_px = (x_right - x_left) * 0.45

        r_c_px = min(span_px, (r_curr / max_dist) * span_px)
        r_n_px = min(span_px, (r_neigh / max_dist) * span_px)

        c2.create_rectangle(x_left, y_axis - 12, x_left + r_c_px, y_axis + 12, fill="#bbdefb", outline="blue", dash=(3, 2))
        c2.create_rectangle(x_right - r_n_px, y_axis - 12, x_right, y_axis + 12, fill="#ffcdd2", outline="red", dash=(3, 2))

        def horiz_pos(d_curr: np.ndarray, d_neigh: np.ndarray) -> np.ndarray:
            denom = d_curr + d_neigh
            ratio = np.where(denom > 0, d_curr / np.maximum(denom, 1e-9), 0.5)
            return x_left + ratio * (x_right - x_left)

        hx_curr = horiz_pos(d_c_c, d_c_n)
        hx_neigh = horiz_pos(d_n_c, d_n_n)

        vy_curr = y_axis + 30 + np.linspace(0, h2 - 205, len(hx_curr))
        vy_neigh = y_axis + 30 + np.linspace(0, h2 - 205, len(hx_neigh))

        for px, py in zip(hx_curr, vy_curr):
            c2.create_oval(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill="#1f77b4", outline="")

        for px, py in zip(hx_neigh, vy_neigh):
            c2.create_oval(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill="#d62728", outline="")

        c2.create_text(
            w2 / 2,
            h2 - 20,
            text="Пунктирні зони біля центрів — оптимальні радіуси контейнерів DO; точки — реалізації класів",
            font=("Arial", 8)
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = Lab15Window(root)
    root.mainloop()