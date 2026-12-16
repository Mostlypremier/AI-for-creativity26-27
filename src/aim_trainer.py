"""Local Tkinter aim trainer and telemetry collector."""

from __future__ import annotations

import csv
import math
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from fatigue_model import DATA_DIR, FEATURES, load_models, positive_probability


CANVAS_WIDTH = 900
CANVAS_HEIGHT = 500
RADIUS = 25
TRIAL_FIELDS = [
    "session_id",
    "trial",
    "timestamp_utc",
    *FEATURES,
    "predicted_hit_probability",
    "predicted_fatigue_probability",
    "predicted_fatigue",
    "actual_hit",
]


class AimTrainer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Aim & Focus Lab — Esports Research Demo")
        self.root.minsize(760, 650)
        self.accuracy_model, self.fatigue_model = load_models()
        self.session_id = ""
        self.session_start = 0.0
        self.keyboard_start = 0.0
        self.target_start = 0.0
        self.keyboard_latency_ms = 0.0
        self.target_active = False
        self.awaiting_space = False
        self.running = False
        self.trial_number = 0
        self.trial_limit = 30
        self.hits = 0
        self.recent_outcomes: list[int] = []
        self.mouse_path: list[tuple[float, float]] = []
        self.target_center = (0.0, 0.0)
        self.start_stress: int | None = None
        self.start_fatigue: int | None = None
        self.theme = "normal"

        self._build_ui()
        self.root.bind_all("<space>", self._on_space)
        self._draw_instructions()

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=(16, 12))
        top.pack(fill="x")
        ttk.Label(
            top, text="AIM & FOCUS LAB", font=("Segoe UI", 18, "bold")
        ).pack(anchor="w")
        ttk.Label(
            top,
            text=(
                "Local research demo • tracks click accuracy, reaction time, "
                "pointer path, and a short keyboard response"
            ),
            wraplength=850,
        ).pack(anchor="w", pady=(3, 10))

        controls = ttk.Frame(top)
        controls.pack(fill="x")
        ttk.Label(controls, text="Targets per session:").pack(side="left")
        self.target_count = tk.IntVar(value=30)
        ttk.Spinbox(
            controls,
            from_=10,
            to=100,
            increment=5,
            width=6,
            textvariable=self.target_count,
        ).pack(side="left", padx=(7, 12))
        ttk.Button(controls, text="Start session", command=self.start_session).pack(
            side="left"
        )
        ttk.Button(controls, text="Stop & save", command=self.stop_session).pack(
            side="left", padx=8
        )
        self.score_label = ttk.Label(controls, text="Score: 0 / 0")
        self.score_label.pack(side="right")

        self.status_label = ttk.Label(top, text="Ready. Start a session to begin.")
        self.status_label.pack(anchor="w", pady=(9, 0))
        self.prediction_label = ttk.Label(
            top, text="Model predictions appear after each target."
        )
        self.prediction_label.pack(anchor="w", pady=(3, 0))

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="#101827",
            highlightthickness=0,
        )
        self.canvas.pack(padx=16, pady=(0, 10), fill="both", expand=True)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Button-1>", self._on_click)

        ttk.Label(
            self.root,
            text=(
                "Not a medical or stress diagnosis. Take breaks when you want. "
                "Session files are saved locally in the data folder."
            ),
            wraplength=850,
            padding=(16, 0, 16, 12),
        ).pack(anchor="w")

    def _draw_instructions(self) -> None:
        self.canvas.delete("all")
        self.canvas.configure(bg="#101827")
        self.canvas.create_text(
            CANVAS_WIDTH / 2,
            CANVAS_HEIGHT / 2,
            text="Press Start session.\nPress SPACE to start each trial, then click the target.",
            fill="#dbeafe",
            font=("Segoe UI", 17),
            justify="center",
        )

    def start_session(self) -> None:
        if self.running:
            return
        try:
            self.trial_limit = max(10, min(100, int(self.target_count.get())))
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid target count", "Choose between 10 and 100.")
            return
        self.session_id = str(uuid.uuid4())
        self.session_start = perf_counter()
        self.trial_number = 0
        self.hits = 0
        self.recent_outcomes = []
        self.start_stress = self._ask_rating(
            "Before the session, rate your current stress from 1 (low) to 5 (high)."
        )
        self.start_fatigue = self._ask_rating(
            "Before the session, rate your current fatigue from 1 (low) to 5 (high)."
        )
        self.running = True
        self._set_theme(fatigued=False)
        self._show_keyboard_prompt()

    def _ask_rating(self, prompt: str) -> int | None:
        return simpledialog.askinteger(
            "Optional self-rating",
            prompt + "\nSelect Cancel to skip.",
            parent=self.root,
            minvalue=1,
            maxvalue=5,
        )

    def _show_keyboard_prompt(self) -> None:
        if not self.running:
            return
        if self.trial_number >= self.trial_limit:
            self.stop_session()
            return
        self.target_active = False
        self.awaiting_space = True
        self.keyboard_start = perf_counter()
        self.mouse_path = []
        self.canvas.delete("all")
        self.canvas.create_text(
            CANVAS_WIDTH / 2,
            CANVAS_HEIGHT / 2,
            text=f"Trial {self.trial_number + 1} of {self.trial_limit}\nPress SPACE",
            fill="#dbeafe",
            font=("Segoe UI", 20),
            justify="center",
        )
        self.status_label.configure(text="Keyboard cue: press SPACE to reveal the target.")

    def _on_space(self, _event: tk.Event) -> str | None:
        if not self.running or not self.awaiting_space:
            return None
        self.keyboard_latency_ms = (perf_counter() - self.keyboard_start) * 1000
        self.awaiting_space = False
        self.target_active = True
        self.target_start = perf_counter()
        self.trial_number += 1
        self.target_center = (
            random.randint(RADIUS + 15, CANVAS_WIDTH - RADIUS - 15),
            random.randint(RADIUS + 15, CANVAS_HEIGHT - RADIUS - 15),
        )
        self.mouse_path = []
        self.canvas.delete("all")
        self.canvas.create_oval(
            self.target_center[0] - RADIUS,
            self.target_center[1] - RADIUS,
            self.target_center[0] + RADIUS,
            self.target_center[1] + RADIUS,
            fill=self._target_color(),
            outline="#ffffff",
            width=2,
        )
        self.canvas.create_text(
            12,
            12,
            anchor="nw",
            text=f"Trial {self.trial_number}/{self.trial_limit}",
            fill="#dbeafe",
            font=("Segoe UI", 11),
        )
        self.status_label.configure(text="Click the target as quickly and accurately as you can.")
        return "break"

    def _on_mouse_move(self, event: tk.Event) -> None:
        if self.target_active:
            self.mouse_path.append((float(event.x), float(event.y)))

    def _mouse_jitter(self, end: tuple[float, float]) -> float:
        points = self.mouse_path + [end]
        if len(points) < 3:
            return 0.0
        start = points[0]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return 0.0
        deviations = [
            abs(dy * (x - start[0]) - dx * (y - start[1])) / length
            for x, y in points[1:-1]
        ]
        return math.sqrt(sum(value * value for value in deviations) / len(deviations))

    def _on_click(self, event: tk.Event) -> None:
        if not self.target_active:
            return
        self.target_active = False
        reaction_ms = (perf_counter() - self.target_start) * 1000
        jitter = self._mouse_jitter((float(event.x), float(event.y)))
        distance = math.hypot(
            event.x - self.target_center[0], event.y - self.target_center[1]
        )
        actual_hit = int(distance <= RADIUS)
        elapsed_minutes = (perf_counter() - self.session_start) / 60
        recent_error_rate = (
            1 - sum(self.recent_outcomes) / len(self.recent_outcomes)
            if self.recent_outcomes
            else 0.0
        )
        row = [
            reaction_ms,
            jitter,
            self.keyboard_latency_ms,
            elapsed_minutes,
            recent_error_rate,
        ]
        hit_probability = positive_probability(self.accuracy_model, row)
        fatigue_probability = positive_probability(self.fatigue_model, row)
        predicted_fatigue = int(fatigue_probability >= 0.60)
        self.hits += actual_hit
        self.recent_outcomes.append(actual_hit)
        self.recent_outcomes = self.recent_outcomes[-10:]
        self.score_label.configure(
            text=f"Score: {self.hits} / {self.trial_number} "
            f"({self.hits / self.trial_number:.0%})"
        )
        self.prediction_label.configure(
            text=(
                f"Predicted chance of hit: {hit_probability:.0%}    "
                f"Fatigue proxy: {fatigue_probability:.0%} "
                f"({'elevated' if predicted_fatigue else 'not elevated'})"
            )
        )
        self._set_theme(fatigued=bool(predicted_fatigue))
        self._append_trial(
            row, hit_probability, fatigue_probability, predicted_fatigue, actual_hit
        )
        self.status_label.configure(
            text=f"{'Hit' if actual_hit else 'Miss'} — "
            f"{reaction_ms:.0f} ms reaction. "
            f"{'Consider a short break.' if predicted_fatigue else 'Next: press SPACE.'}"
        )
        self.root.after(500, self._show_keyboard_prompt)

    def _set_theme(self, fatigued: bool) -> None:
        self.theme = "calm" if fatigued else "normal"
        self.canvas.configure(bg="#17333b" if fatigued else "#101827")

    def _target_color(self) -> str:
        return "#71e0c1" if self.theme == "calm" else "#63b3ff"

    def _append_trial(
        self,
        row: list[float],
        hit_probability: float,
        fatigue_probability: float,
        predicted_fatigue: int,
        actual_hit: int,
    ) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "sessions.csv"
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(
                {
                    "session_id": self.session_id,
                    "trial": self.trial_number,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    **dict(zip(FEATURES, row)),
                    "predicted_hit_probability": hit_probability,
                    "predicted_fatigue_probability": fatigue_probability,
                    "predicted_fatigue": predicted_fatigue,
                    "actual_hit": actual_hit,
                }
            )

    def stop_session(self) -> None:
        if not self.running:
            return
        self.running = False
        self.awaiting_space = False
        self.target_active = False
        elapsed = (perf_counter() - self.session_start) / 60
        end_stress = self._ask_rating(
            "After the session, rate your current stress from 1 (low) to 5 (high)."
        )
        end_fatigue = self._ask_rating(
            "After the session, rate your current fatigue from 1 (low) to 5 (high)."
        )
        self._append_session_rating(elapsed, end_stress, end_fatigue)
        self._draw_instructions()
        self.status_label.configure(
            text=f"Session saved locally. {self.hits}/{self.trial_number} targets hit."
        )

    def _append_session_rating(
        self, elapsed_minutes: float, stress: int | None, fatigue: int | None
    ) -> None:
        path = DATA_DIR / "session_ratings.csv"
        new_file = not path.exists() or path.stat().st_size == 0
        fields = [
            "session_id",
            "duration_minutes",
            "start_stress_1_to_5",
            "end_stress_1_to_5",
            "start_fatigue_1_to_5",
            "end_fatigue_1_to_5",
        ]
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow(
                {
                    "session_id": self.session_id,
                    "duration_minutes": elapsed_minutes,
                    "start_stress_1_to_5": self.start_stress,
                    "end_stress_1_to_5": stress,
                    "start_fatigue_1_to_5": self.start_fatigue,
                    "end_fatigue_1_to_5": fatigue,
                }
            )


def main() -> None:
    root = tk.Tk()
    AimTrainer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
