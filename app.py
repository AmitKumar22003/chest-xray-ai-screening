"""
app.py — Chest X-Ray AI Screening Console (Offline)
----------------------------------------------------------------
Styled like an X-ray machine / radiology equipment control panel:
dark bezel, glowing cyan/green readouts, monitor-style image viewer.

Fully offline — no internet or API required.
Run: python app.py
"""

import os
import threading
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk

import generate_report as gr  # reuses model loading + predict_and_report logic
import gradcam
import pdf_report

# ─────────────────────────────────────────────
# THEME — X-Ray Machine Console palette
# ─────────────────────────────────────────────
BG_OUTER     = "#0a0e12"   # outer machine casing (almost black)
BG_PANEL     = "#12181f"   # control panel body
BG_SCREEN    = "#000000"   # monitor/display black
BG_BEZEL     = "#1b232c"   # bezel around monitor
GLOW_CYAN    = "#22d3ee"   # primary glow / active readout
GLOW_GREEN   = "#39ff8f"   # normal / ok status
GLOW_AMBER   = "#ffb020"   # warning
GLOW_RED     = "#ff4d4d"   # critical
TEXT_DIM     = "#5b6b78"
TEXT_LIGHT   = "#cdd9e0"
BORDER_LINE  = "#2a3540"

COLOR_BY_TAG = {"green": GLOW_GREEN, "orange": GLOW_AMBER, "red": GLOW_RED}

FONT_MONO_BIG   = ("Consolas", 18, "bold")
FONT_MONO       = ("Consolas", 10)
FONT_MONO_BOLD  = ("Consolas", 10, "bold")
FONT_LABEL      = ("Consolas", 8, "bold")


class XrayApp:
    def __init__(self, root):
        self.root = root
        self.image_path = None
        self.last_report = None
        self.last_pred_idx = None
        self.last_pred_label = None
        self.last_confidence = None
        self.last_probs = None
        self.showing_heatmap = False
        self._blink_state = True

        root.title("RADIOSCAN-X1 — Chest X-Ray Imaging Console")
        root.geometry("1300x800")
        root.minsize(1100, 700)
        root.configure(bg=BG_OUTER)

        self._build_top_bar()
        self._build_body()
        self._set_status("STANDBY — MODEL LOADED", GLOW_GREEN)
        self._blink_indicator()

    # ───────────────────────────────────────── TOP CONSOLE BAR
    def _build_top_bar(self):
        bar = tk.Frame(self.root, bg=BG_PANEL, height=70,
                        highlightbackground=BORDER_LINE, highlightthickness=1)
        bar.pack(fill="x", side="top")

        inner = tk.Frame(bar, bg=BG_PANEL)
        inner.pack(fill="both", expand=True, padx=20, pady=8)

        # Power/scan LED
        self.power_led = tk.Label(inner, text="●", font=("Consolas", 16),
                                   bg=BG_PANEL, fg=GLOW_GREEN)
        self.power_led.pack(side="left", padx=(0, 10))

        title_box = tk.Frame(inner, bg=BG_PANEL)
        title_box.pack(side="left")
        tk.Label(title_box, text="RADIOSCAN-X1", font=("Consolas", 16, "bold"),
                 bg=BG_PANEL, fg=GLOW_CYAN).pack(anchor="w")
        tk.Label(title_box, text="DIGITAL CHEST IMAGING UNIT — AI SCREENING MODULE",
                 font=("Consolas", 8), bg=BG_PANEL, fg=TEXT_DIM).pack(anchor="w")

        # Right-side console readouts
        readouts = tk.Frame(inner, bg=BG_PANEL)
        readouts.pack(side="right")

        device_text = "GPU" if gr.device.type == "cuda" else "CPU"
        self._console_chip(readouts, "MODE", "OFFLINE")
        self._console_chip(readouts, "UNIT", device_text)
        self._console_chip(readouts, "MODEL", "DENSENET-121")

    def _console_chip(self, parent, label, value):
        chip = tk.Frame(parent, bg=BG_BEZEL, highlightbackground=BORDER_LINE,
                         highlightthickness=1)
        chip.pack(side="left", padx=6)
        tk.Label(chip, text=label, font=FONT_LABEL, bg=BG_BEZEL, fg=TEXT_DIM
                 ).pack(padx=10, pady=(4, 0))
        tk.Label(chip, text=value, font=("Consolas", 10, "bold"), bg=BG_BEZEL,
                 fg=GLOW_CYAN).pack(padx=10, pady=(0, 5))

    def _blink_indicator(self):
        self._blink_state = not self._blink_state
        cur_color = self.power_led.cget("fg")
        if cur_color != BG_PANEL:
            self._idle_color = cur_color
        self.power_led.config(fg=self._idle_color if self._blink_state else BG_PANEL)
        self.root.after(900, self._blink_indicator)

    # ───────────────────────────────────────── BODY
    def _build_body(self):
        body = tk.Frame(self.root, bg=BG_OUTER)
        body.pack(fill="both", expand=True, padx=16, pady=14)

        # LEFT — imaging monitor + controls panel (scrollable)
        left = tk.Frame(body, bg=BG_PANEL, width=380,
                         highlightbackground=BORDER_LINE, highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 14))
        left.pack_propagate(False)

        self._panel_header(left, "IMAGING VIEWPORT")

        # Scrollable container for everything below the header
        scroll_outer = tk.Frame(left, bg=BG_PANEL)
        scroll_outer.pack(fill="both", expand=True)

        canvas = tk.Canvas(scroll_outer, bg=BG_PANEL, highlightthickness=0)
        vscroll = tk.Scrollbar(scroll_outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")

        left_scroll = tk.Frame(canvas, bg=BG_PANEL)
        canvas_window = canvas.create_window((0, 0), window=left_scroll, anchor="nw")

        def _on_frame_config(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        left_scroll.bind("<Configure>", _on_frame_config)

        def _on_canvas_config(event):
            canvas.itemconfig(canvas_window, width=event.width)
        canvas.bind("<Configure>", _on_canvas_config)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Monitor bezel
        bezel = tk.Frame(left_scroll, bg=BG_BEZEL, highlightbackground=BORDER_LINE,
                          highlightthickness=2)
        bezel.pack(padx=18, pady=(8, 3))
        self.screen = tk.Frame(bezel, bg=BG_SCREEN, width=220, height=220)
        self.screen.pack(padx=5, pady=5)
        self.screen.pack_propagate(False)
        self.image_label = tk.Label(
            self.screen, bg=BG_SCREEN,
            text="◇ NO IMAGE LOADED ◇\n\n[ UPLOAD X-RAY TO BEGIN ]",
            fg=TEXT_DIM, font=("Consolas", 9), justify="center"
        )
        self.image_label.pack(expand=True)

        scan_caption = tk.Label(left_scroll, text="── SCAN PREVIEW ──", font=FONT_LABEL,
                                 bg=BG_PANEL, fg=TEXT_DIM)
        scan_caption.pack(pady=(0, 6))

        # ── GROUP 0: PATIENT INFO ──
        self._group_label(left_scroll, "PATIENT INFO")
        patient_frame = tk.Frame(left_scroll, bg=BG_PANEL)
        patient_frame.pack(fill="x", padx=18, pady=(2, 4))

        self.name_var = tk.StringVar()
        self.age_var = tk.StringVar()
        self.gender_var = tk.StringVar(value="—")
        self.doctor_var = tk.StringVar()

        self._patient_text_field(patient_frame, "Name", self.name_var)
        self._patient_text_field(patient_frame, "Age", self.age_var)
        self._patient_gender_field(patient_frame, "Gender", self.gender_var)
        self._patient_text_field(patient_frame, "Doctor", self.doctor_var)

        # ── GROUP 1: SCAN CONTROLS ──
        self._group_label(left_scroll, "SCAN CONTROLS")
        grp1 = tk.Frame(left_scroll, bg=BG_PANEL)
        grp1.pack(fill="x", padx=18, pady=(2, 4))

        self.browse_btn = self._console_button(grp1, "▣  LOAD X-RAY", GLOW_CYAN,
                                                self.browse_image)
        self.browse_btn.pack(fill="x", pady=2)

        self.generate_btn = self._console_button(grp1, "▶  RUN SCAN ANALYSIS", GLOW_GREEN,
                                                  self.generate_report_threaded, state="disabled")
        self.generate_btn.pack(fill="x", pady=2)

        self.heatmap_btn = self._console_button(grp1, "🔥  TOGGLE HEATMAP", GLOW_AMBER,
                                                  self.toggle_heatmap, state="disabled")
        self.heatmap_btn.pack(fill="x", pady=2)

        self.clear_btn = self._console_button(grp1, "↺  RESET CONSOLE", TEXT_DIM,
                                               self.clear_all)
        self.clear_btn.pack(fill="x", pady=2)

        # ── GROUP 2: EXPORT ──
        self._group_label(left_scroll, "EXPORT")
        grp2 = tk.Frame(left_scroll, bg=BG_PANEL)
        grp2.pack(fill="x", padx=18, pady=(2, 4))

        self.save_btn = self._console_button(grp2, "⬇  EXPORT REPORT (.txt)", GLOW_CYAN,
                                              self.save_report, state="disabled")
        self.save_btn.pack(fill="x", pady=2)

        self.pdf_btn = self._console_button(grp2, "🖨  EXPORT PDF REPORT", GLOW_GREEN,
                                             self.export_pdf, state="disabled")
        self.pdf_btn.pack(fill="x", pady=2)

        # ── GROUP 3: MODEL INSIGHTS ──
        self._group_label(left_scroll, "MODEL INSIGHTS")
        grp3 = tk.Frame(left_scroll, bg=BG_PANEL)
        grp3.pack(fill="x", padx=18, pady=(2, 4))

        self.training_graph_btn = self._console_button(grp3, "📈  VIEW TRAINING GRAPH", GLOW_CYAN,
                                                          self.show_training_graph)
        self.training_graph_btn.pack(fill="x", pady=2)

        self.eval_btn = self._console_button(grp3, "📊  MODEL EVALUATION", GLOW_CYAN,
                                              self.show_model_evaluation)
        self.eval_btn.pack(fill="x", pady=2)

        # Diagnostic readout panel
        diag = tk.Frame(left_scroll, bg=BG_BEZEL, highlightbackground=BORDER_LINE,
                         highlightthickness=1)
        diag.pack(fill="x", padx=18, pady=(8, 14))
        tk.Label(diag, text="DIAGNOSTIC READOUT", font=FONT_LABEL,
                 bg=BG_BEZEL, fg=TEXT_DIM).pack(pady=(8, 2))
        self.pred_value = tk.Label(diag, text="-- --", font=FONT_MONO_BIG,
                                    bg=BG_BEZEL, fg=TEXT_DIM, wraplength=320,
                                    justify="center")
        self.pred_value.pack(pady=(0, 2))
        self.pred_conf = tk.Label(diag, text="confidence: --", font=("Consolas", 9),
                                   bg=BG_BEZEL, fg=TEXT_DIM)
        self.pred_conf.pack(pady=(0, 10))

        # RIGHT — report terminal
        right = tk.Frame(body, bg=BG_PANEL, highlightbackground=BORDER_LINE,
                          highlightthickness=1)
        right.pack(side="left", fill="both", expand=True)

        self._panel_header(right, "SCAN REPORT TERMINAL")

        term_wrap = tk.Frame(right, bg=BG_BEZEL, highlightbackground=BORDER_LINE,
                              highlightthickness=2)
        term_wrap.pack(fill="both", expand=True, padx=16, pady=(6, 16))

        self.report_box = scrolledtext.ScrolledText(
            term_wrap, wrap="word", bg=BG_SCREEN, fg=GLOW_GREEN, font=FONT_MONO,
            relief="flat", padx=16, pady=14, bd=0, highlightthickness=0,
            insertbackground=GLOW_GREEN
        )
        self.report_box.pack(fill="both", expand=True, padx=4, pady=4)

        self.report_box.tag_config("h1", font=("Consolas", 13, "bold"), foreground=GLOW_CYAN)
        self.report_box.tag_config("section", font=("Consolas", 10, "bold"), foreground=GLOW_CYAN)
        self.report_box.tag_config("muted", foreground=TEXT_DIM)
        self.report_box.tag_config("normal_tag", foreground=GLOW_GREEN, font=("Consolas", 10, "bold"))
        self.report_box.tag_config("warn_tag", foreground=GLOW_AMBER, font=("Consolas", 10, "bold"))
        self.report_box.tag_config("crit_tag", foreground=GLOW_RED, font=("Consolas", 10, "bold"))
        self.report_box.tag_config("body", foreground=TEXT_LIGHT)

        self._show_welcome()

        # Bottom status strip
        self.status_bar_frame = tk.Frame(self.root, bg="#0d1f14", height=30,
                                          highlightbackground=BORDER_LINE, highlightthickness=1)
        self.status_bar_frame.pack(fill="x", side="bottom")
        self.status_dot = tk.Label(self.status_bar_frame, text="●", font=("Consolas", 11),
                                    bg="#0d1f14", fg=GLOW_GREEN)
        self.status_dot.pack(side="left", padx=(16, 6), pady=4)
        self.status_var = tk.StringVar(value="INITIALIZING...")
        self.status_label = tk.Label(self.status_bar_frame, textvariable=self.status_var,
                                      font=("Consolas", 9, "bold"), bg="#0d1f14", fg=TEXT_LIGHT)
        self.status_label.pack(side="left", pady=4)

    # ───────────────────────────────────────── helpers
    def _panel_header(self, parent, text):
        bar = tk.Frame(parent, bg=BG_PANEL)
        bar.pack(fill="x", padx=18, pady=(16, 6))
        tk.Label(bar, text=f"◢ {text}", font=("Consolas", 11, "bold"),
                 bg=BG_PANEL, fg=GLOW_CYAN).pack(anchor="w")
        tk.Frame(parent, bg=BORDER_LINE, height=1).pack(fill="x", padx=18)

    def _group_label(self, parent, text):
        tk.Frame(parent, bg=BORDER_LINE, height=1).pack(fill="x", padx=18, pady=(8, 4))
        tk.Label(parent, text=text, font=FONT_LABEL, bg=BG_PANEL,
                 fg=GLOW_CYAN).pack(anchor="w", padx=18, pady=(0, 2))

    def _patient_text_field(self, parent, label, var):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, font=("Consolas", 9), bg=BG_PANEL,
                 fg=TEXT_DIM, width=8, anchor="w").pack(side="left")
        entry = tk.Entry(row, textvariable=var, font=("Consolas", 10),
                          bg=BG_BEZEL, fg=GLOW_CYAN, insertbackground=GLOW_CYAN,
                          relief="flat", highlightbackground=BORDER_LINE,
                          highlightthickness=1, highlightcolor=GLOW_CYAN)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 0), pady=2, ipady=3)

    def _patient_gender_field(self, parent, label, var):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, font=("Consolas", 9), bg=BG_PANEL,
                 fg=TEXT_DIM, width=8, anchor="w").pack(side="left")
        for option in ["Male", "Female", "Other"]:
            rb = tk.Radiobutton(
                row, text=option, variable=var, value=option,
                font=("Consolas", 8), bg=BG_PANEL, fg=TEXT_LIGHT,
                selectcolor=BG_BEZEL, activebackground=BG_PANEL,
                highlightthickness=0
            )
            rb.pack(side="left", padx=(2, 0))

    def _console_button(self, parent, text, glow_color, command, state="normal"):
        btn = tk.Button(parent, text=text, command=command, bg=BG_BEZEL, fg=glow_color,
                         font=FONT_MONO_BOLD, relief="flat", bd=0, padx=10, pady=10,
                         activebackground="#222e38", cursor="hand2", state=state,
                         highlightbackground=BORDER_LINE, highlightthickness=1)
        return btn

    def _set_status(self, text, color):
        self.status_var.set(text)
        self.status_dot.config(fg=color)
        self._idle_color = color

    def _show_welcome(self):
        t = self.report_box
        t.config(state="normal")
        t.delete("1.0", "end")
        t.insert("end", ">> RADIOSCAN-X1 TERMINAL READY\n", "h1")
        t.insert("end", ">> Offline chest X-ray AI screening module\n\n", "muted")
        t.insert("end", "[ OPERATING PROCEDURE ]\n", "section")
        t.insert("end", "  1. LOAD X-RAY      -> select chest X-ray image (PNG/JPG)\n", "body")
        t.insert("end", "  2. RUN SCAN ANALYSIS -> AI inference begins\n", "body")
        t.insert("end", "  3. Review structured report in this terminal\n", "body")
        t.insert("end", "  4. EXPORT REPORT   -> save as .txt file\n\n", "body")
        t.insert("end", "[ SAFETY NOTICE ]\n", "section")
        t.insert("end", "  >> RESEARCH / SCREENING USE ONLY.\n", "warn_tag")
        t.insert("end", "  >> NOT a substitute for radiologist diagnosis.\n", "warn_tag")
        t.insert("end", "  >> 'Silicosis_Pattern' is a PROXY finding (fibrosis/nodule\n", "warn_tag")
        t.insert("end", "     pattern match) — requires clinical + occupational history\n", "warn_tag")
        t.insert("end", "     correlation before any diagnostic conclusion.\n", "warn_tag")
        t.config(state="disabled")

    # ───────────────────────────────────────── actions
    def browse_image(self):
        path = filedialog.askopenfilename(
            title="Select Chest X-Ray Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        self.image_path = path
        try:
            img = Image.open(path).convert("RGB")
            self.original_pil_image = img.copy()
            img.thumbnail((210, 210))
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo
        except Exception as e:
            messagebox.showerror("Image error", str(e))
            return
        self.generate_btn.config(state="normal")
        self.heatmap_btn.config(state="disabled")
        self.pdf_btn.config(state="disabled")
        self.showing_heatmap = False
        self._set_status(f"IMAGE LOADED: {os.path.basename(path).upper()}", GLOW_CYAN)

    def generate_report_threaded(self):
        if not self.image_path:
            messagebox.showwarning("No image", "Please load an X-ray image first.")
            return
        self.generate_btn.config(state="disabled", text="⏳  ANALYZING...")
        self._set_status("RUNNING AI SCAN ANALYSIS...", GLOW_AMBER)
        threading.Thread(target=self.run_inference, daemon=True).start()

    def run_inference(self):
        try:
            report_text, pred_label, confidence, probs, pred_idx = gr.predict_and_report(self.image_path)
            self.last_report = report_text
            self.last_pred_idx = pred_idx
            self.root.after(0, self.display_report, report_text, pred_label, confidence, probs)
        except Exception as e:
            err = str(e)
            self.root.after(0, lambda: messagebox.showerror("Error", err))
            self.root.after(0, lambda: self._set_status(f"ERROR: {err}", GLOW_RED))
            self.root.after(0, lambda: self.generate_btn.config(state="normal", text="▶  RUN SCAN ANALYSIS"))

    def display_report(self, report_text, pred_label, confidence, probs):
        color_key = gr.REPORT_TEMPLATES[pred_label]["color"]
        color = COLOR_BY_TAG.get(color_key, GLOW_CYAN)
        tag = {"green": "normal_tag", "orange": "warn_tag", "red": "crit_tag"}.get(color_key, "body")

        t = self.report_box
        t.config(state="normal")
        t.delete("1.0", "end")

        t.insert("end", ">> CHEST X-RAY AI SCREENING REPORT\n", "h1")
        t.insert("end", f">> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n", "muted")
        t.insert("end", f">> Image: {os.path.basename(self.image_path)}\n\n", "muted")

        t.insert("end", "[ AI PREDICTION ]\n", "section")
        t.insert("end", f"  {pred_label}", tag)
        t.insert("end", f"   ({confidence:.1f}% confidence)\n\n", "muted")

        t.insert("end", "[ PROBABILITY DISTRIBUTION ]\n", "section")
        for i, cls in enumerate(gr.classes):
            p = probs[i] * 100
            bar = "█" * int(p / 4) + "░" * (25 - int(p / 4))
            t.insert("end", f"  {cls:20s} {bar} {p:5.1f}%\n", "body")
        t.insert("end", "\n")

        template = gr.REPORT_TEMPLATES[pred_label]
        t.insert("end", "[ FINDINGS SUMMARY ]\n", "section")
        t.insert("end", f"  {template['summary']}\n\n", "body")

        t.insert("end", "[ RECOMMENDATION ]\n", "section")
        t.insert("end", f"  {template['recommendation']}\n\n", "body")

        similar = gr.get_similar_cases(pred_label)
        if similar:
            t.insert("end", "[ SIMILAR REFERENCE CASES ]\n", "section")
            for case in similar:
                t.insert("end", f"  • {case['filename']}: ", "muted")
                t.insert("end", f"{case['findings'][:150]}...\n", "body")
            t.insert("end", "\n")

        t.insert("end", "[ DISCLAIMER ]\n", "section")
        t.insert("end", "  >> Offline AI screening tool, NOT a diagnostic device.\n", "warn_tag")
        t.insert("end", "  >> 'Silicosis_Pattern' is proxy-based (fibrosis/nodule\n", "warn_tag")
        t.insert("end", "     features), NOT a confirmed diagnosis. All findings\n", "warn_tag")
        t.insert("end", "     require radiologist review with clinical and\n", "warn_tag")
        t.insert("end", "     occupational history correlation.\n", "warn_tag")

        t.config(state="disabled")

        self.pred_value.config(text=pred_label.upper(), fg=color)
        self.pred_conf.config(text=f"confidence: {confidence:.1f}%", fg=TEXT_LIGHT)

        self._set_status(f"SCAN COMPLETE — {pred_label.upper()} ({confidence:.1f}%)", color)
        self.generate_btn.config(state="normal", text="▶  RUN SCAN ANALYSIS")
        self.save_btn.config(state="normal")
        self.pdf_btn.config(state="normal")
        self.heatmap_btn.config(state="normal")

        self.last_pred_label = pred_label
        self.last_confidence = confidence
        self.last_probs = probs

        if pred_label == "Silicosis_Pattern":
            self.show_custom_alert(
                title="Silicosis Pattern Detected",
                message=f"AI confidence: {confidence:.1f}%",
                subtitle=("This is a PROXY finding (fibrosis/nodule pattern) — NOT a\n"
                           "confirmed diagnosis. Correlate with occupational history\n"
                           "and refer for radiologist evaluation.")
            )

    def toggle_heatmap(self):
        if self.last_pred_idx is None or not self.image_path:
            return

        self.heatmap_btn.config(state="disabled", text="⏳  RENDERING...")
        self._set_status("GENERATING GRAD-CAM HEATMAP...", GLOW_AMBER)
        threading.Thread(target=self._run_toggle_heatmap, daemon=True).start()

    def _run_toggle_heatmap(self):
        try:
            if not self.showing_heatmap:
                overlay = gr.generate_heatmap(self.image_path, self.last_pred_idx)
                self.root.after(0, self._apply_heatmap_image, overlay)
            else:
                self.root.after(0, self._apply_original_image)
        except Exception as e:
            err = str(e)
            self.root.after(0, lambda: messagebox.showerror("Heatmap error", err))
            self.root.after(0, lambda: self.heatmap_btn.config(state="normal", text="🔥  TOGGLE HEATMAP"))

    def _apply_heatmap_image(self, overlay_img):
        img = overlay_img.copy()
        img.thumbnail((210, 210))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo
        self.showing_heatmap = True
        self.heatmap_btn.config(state="normal", text="🖼  SHOW ORIGINAL")
        self._set_status("SHOWING GRAD-CAM HEATMAP (model attention map)", GLOW_AMBER)

    def _apply_original_image(self):
        img = self.original_pil_image.copy()
        img.thumbnail((210, 210))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo
        self.showing_heatmap = False
        self.heatmap_btn.config(state="normal", text="🔥  TOGGLE HEATMAP")
        self._set_status("SHOWING ORIGINAL X-RAY", GLOW_CYAN)

    def show_model_evaluation(self):
        img_path = "confusion_matrix.png"
        report_path = "classification_report.txt"

        if not os.path.exists(img_path):
            messagebox.showinfo(
                "Not found",
                "confusion_matrix.png not found.\nRun 'python generate_confusion_matrix.py' first."
            )
            return

        win = tk.Toplevel(self.root)
        win.title("Model Evaluation Dashboard — RADIOSCAN-X1")
        win.configure(bg=BG_PANEL)
        win.geometry("1050x700")

        header = tk.Label(win, text="◢ MODEL EVALUATION — TEST SET PERFORMANCE",
                           font=("Consolas", 12, "bold"), bg=BG_PANEL, fg=GLOW_CYAN)
        header.pack(pady=(14, 6))

        try:
            img = Image.open(img_path)
            img.thumbnail((1000, 430))
            photo = ImageTk.PhotoImage(img)
            img_label = tk.Label(win, image=photo, bg=BG_PANEL)
            img_label.image = photo
            img_label.pack(padx=16, pady=(0, 10))
        except Exception as e:
            tk.Label(win, text=f"Error loading image: {e}", bg=BG_PANEL,
                     fg=GLOW_RED, font=FONT_MONO).pack(pady=20)

        if os.path.exists(report_path):
            with open(report_path, "r") as f:
                report_text = f.read()

            tk.Label(win, text="── CLASSIFICATION REPORT ──", font=FONT_LABEL,
                     bg=BG_PANEL, fg=TEXT_DIM).pack(pady=(4, 4))

            text_frame = tk.Frame(win, bg=BG_BEZEL, highlightbackground=BORDER_LINE,
                                   highlightthickness=1)
            text_frame.pack(fill="x", padx=16, pady=(0, 16))
            report_box = scrolledtext.ScrolledText(
                text_frame, wrap="none", bg=BG_SCREEN, fg=GLOW_GREEN,
                font=("Consolas", 9), height=10, relief="flat", padx=10, pady=8
            )
            report_box.pack(fill="x", padx=4, pady=4)
            report_box.insert("1.0", report_text)
            report_box.config(state="disabled")

    def show_training_graph(self):
        graph_path = "training_curves.png"
        if not os.path.exists(graph_path):
            messagebox.showinfo(
                "Not found",
                "training_curves.png not found.\nRun 'python plot_training_history.py' first."
            )
            return

        win = tk.Toplevel(self.root)
        win.title("Model Training Performance — RADIOSCAN-X1")
        win.configure(bg=BG_PANEL)
        win.geometry("950x520")

        header = tk.Label(win, text="◢ TRAINING PERFORMANCE CURVES",
                           font=("Consolas", 12, "bold"), bg=BG_PANEL, fg=GLOW_CYAN)
        header.pack(pady=(14, 6))

        try:
            img = Image.open(graph_path)
            img.thumbnail((900, 440))
            photo = ImageTk.PhotoImage(img)
            img_label = tk.Label(win, image=photo, bg=BG_PANEL)
            img_label.image = photo
            img_label.pack(padx=16, pady=(0, 16))
        except Exception as e:
            tk.Label(win, text=f"Error loading graph: {e}", bg=BG_PANEL,
                     fg=GLOW_RED, font=FONT_MONO).pack(pady=20)

    def export_pdf(self):
        if not self.image_path or self.last_pred_idx is None:
            messagebox.showinfo("No report", "Run a scan first.")
            return
        self.pdf_btn.config(state="disabled", text="⏳  BUILDING PDF...")
        self._set_status("GENERATING PDF REPORT...", GLOW_AMBER)
        threading.Thread(target=self._build_pdf_thread, daemon=True).start()

    def _build_pdf_thread(self):
        try:
            # Generate heatmap to a temp file for embedding
            heatmap_tmp = "_tmp_heatmap_export.png"
            overlay = gr.generate_heatmap(self.image_path, self.last_pred_idx)
            overlay.save(heatmap_tmp)

            template = gr.REPORT_TEMPLATES[self.last_pred_label]
            similar = gr.get_similar_cases(self.last_pred_label)

            default_name = f"xray_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            self.root.after(0, self._ask_pdf_path_and_save, heatmap_tmp, template, similar, default_name)
        except Exception as e:
            err = str(e)
            self.root.after(0, lambda: messagebox.showerror("PDF error", err))
            self.root.after(0, lambda: self._set_status(f"ERROR: {err}", GLOW_RED))
            self.root.after(0, lambda: self.pdf_btn.config(state="normal", text="🖨  EXPORT PDF REPORT"))

    def _ask_pdf_path_and_save(self, heatmap_tmp, template, similar, default_name):
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile=default_name
        )
        self.pdf_btn.config(state="normal", text="🖨  EXPORT PDF REPORT")
        if not path:
            self._set_status("PDF export cancelled", GLOW_CYAN)
            return
        try:
            patient_info = {
                "name": self.name_var.get().strip(),
                "age": self.age_var.get().strip(),
                "gender": self.gender_var.get() if self.gender_var.get() != "—" else "",
                "doctor": self.doctor_var.get().strip(),
            }
            pdf_report.build_pdf_report(
                output_path=path,
                image_path=self.image_path,
                heatmap_path=heatmap_tmp,
                pred_label=self.last_pred_label,
                confidence=self.last_confidence,
                probs=self.last_probs,
                classes=gr.classes,
                template=template,
                similar_cases=similar,
                patient_info=patient_info
            )
            messagebox.showinfo("PDF Saved", f"PDF report saved to:\n{path}")
            self._set_status(f"PDF EXPORTED: {os.path.basename(path).upper()}", GLOW_GREEN)
        except Exception as e:
            messagebox.showerror("PDF error", str(e))
            self._set_status(f"ERROR: {e}", GLOW_RED)
        finally:
            if os.path.exists(heatmap_tmp):
                try:
                    os.remove(heatmap_tmp)
                except Exception:
                    pass

    def show_custom_alert(self, title, message, subtitle=""):
        # Full-window dark overlay positioned exactly over the main window
        self.root.update_idletasks()
        x = self.root.winfo_rootx()
        y = self.root.winfo_rooty()
        w = self.root.winfo_width()
        h = self.root.winfo_height()

        overlay = tk.Toplevel(self.root)
        overlay.overrideredirect(True)
        overlay.geometry(f"{w}x{h}+{x}+{y}")
        overlay.configure(bg="#000000")
        overlay.attributes("-alpha", 0.94)
        overlay.transient(self.root)
        overlay.grab_set()
        overlay.lift()

        # Centered alert card
        card = tk.Frame(overlay, bg="#10161c", highlightbackground=GLOW_RED,
                         highlightthickness=2)
        card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=380)

        # Warning triangle icon (drawn on canvas)
        icon_canvas = tk.Canvas(card, width=120, height=120, bg="#10161c",
                                 highlightthickness=0)
        icon_canvas.pack(pady=(28, 10))
        icon_canvas.create_oval(8, 8, 112, 112, outline=GLOW_RED, width=4)
        icon_canvas.create_polygon(
            60, 32, 88, 84, 32, 84,
            outline=GLOW_RED, width=3, fill="#10161c", joinstyle="round"
        )
        icon_canvas.create_line(60, 50, 60, 70, fill=GLOW_RED, width=4, capstyle="round")
        icon_canvas.create_oval(58, 75, 62, 79, fill=GLOW_RED, outline=GLOW_RED)

        tk.Label(card, text=title.upper(), font=("Consolas", 14, "bold"),
                 bg="#10161c", fg=GLOW_RED, wraplength=370, justify="center").pack(pady=(0, 6))

        tk.Label(card, text=message, font=("Consolas", 11, "bold"),
                 bg="#10161c", fg=TEXT_LIGHT, wraplength=370, justify="center").pack(pady=(0, 10))

        if subtitle:
            tk.Label(card, text=subtitle, font=("Consolas", 9),
                     bg="#10161c", fg=TEXT_DIM, wraplength=370, justify="center").pack(pady=(0, 16))

        def close_alert():
            overlay.grab_release()
            overlay.destroy()

        ok_btn = tk.Button(card, text="ACKNOWLEDGE", command=close_alert,
                            bg=GLOW_RED, fg="#10161c", font=("Consolas", 10, "bold"),
                            relief="flat", bd=0, padx=20, pady=8, cursor="hand2",
                            activebackground="#ff7777")
        ok_btn.pack(pady=(4, 0))

        overlay.bind("<Escape>", lambda e: close_alert())
        overlay.focus_set()

    def save_report(self):
        if not self.last_report:
            messagebox.showinfo("No report", "Run a scan first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile=f"xray_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.last_report)
            messagebox.showinfo("Saved", f"Report saved to:\n{path}")
            self._set_status(f"REPORT EXPORTED: {os.path.basename(path).upper()}", GLOW_GREEN)

    def clear_all(self):
        self.image_path = None
        self.last_report = None
        self.last_pred_idx = None
        self.showing_heatmap = False
        self.image_label.config(image="", text="◇ NO IMAGE LOADED ◇\n\n[ UPLOAD X-RAY TO BEGIN ]")
        self.image_label.image = None
        self.generate_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.pdf_btn.config(state="disabled")
        self.heatmap_btn.config(state="disabled", text="🔥  TOGGLE HEATMAP")
        self.pred_value.config(text="-- --", fg=TEXT_DIM)
        self.pred_conf.config(text="confidence: --", fg=TEXT_DIM)
        self._show_welcome()
        self._set_status("STANDBY — MODEL LOADED", GLOW_GREEN)


if __name__ == "__main__":
    root = tk.Tk()
    app = XrayApp(root)
    root.mainloop()