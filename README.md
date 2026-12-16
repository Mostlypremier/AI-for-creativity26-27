# AI for Creativity 26-27: Esports Aim & Focus Lab

A Python research demonstration about how digital environments may affect motor performance, stress, decision-making, and wellbeing. It pairs a Tkinter aim trainer with scikit-learn Random Forest models and a research paper.

## Run on Windows

Requires Python 3.10 or later.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\fatigue_model.py
python src\aim_trainer.py
```

The GUI needs a desktop session. If the models are missing, the trainer trains them automatically. To regenerate the models and synthetic dataset:

```powershell
python src\fatigue_model.py
```

## Project layout

- `src\aim_trainer.py` — target-click task, local telemetry collection, live predictions, and a gentle visual adaptation/break reminder.
- `src\fatigue_model.py` — Random Forest training and prediction helpers.
- `data\synthetic_training_data.csv` — generated example training records; **not observations from people**.
- `data\sessions.csv` and `data\session_ratings.csv` — created locally by the trainer and excluded from Git.
- `outputs\models\` — included trained demo models and their synthetic holdout metrics.
- `outputs\research_paper.md` — literature review, methods, results, discussion, limitations, and references.

## Important limitations

Models are trained exclusively on simulated examples. Their holdout metrics describe how well they recover patterns deliberately built into that simulation; they are not validated accuracy on esports players and do not establish that the models detect fatigue, stress, cognitive decline, or mental-health conditions. A short aim task cannot measure long-term wellbeing or diagnosis. The visual adaptation is non-punitive and does not change task difficulty.

For research involving people, obtain appropriate ethics approval and informed consent, minimize and securely store data, and validate on independent participants before drawing conclusions.