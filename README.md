# AI Music Generator – Übersicht & Anleitung

Dieses Repository bündelt Trainingsartefakte, Analysen, reproduzierbare Visualisierungen (SVG/PNG) sowie eine kleine Web‑App. Die Notebooks sind so vorbereitet, dass keine erneuten Trainingsläufe nötig sind: Diagramme werden aus vorhandenen Ergebnissen erzeugt.

## Inhalte
- Notebooks: `main.ipynb`, `data_analyse.ipynb`
- Ergebnisse/Modelle: `results/`
- Visualisierungen: `visualizations/` (Trainingskurven, Heatmaps, Pianorolls)
- Web‑App: `web_piano_app/`
- Datensatz (Kontext): `maestro-v3.0.0/`


## Notebooks nutzen
1. `main.ipynb` oder `data_analyse.ipynb` in VS Code öffnen.
2. Oben rechts als Kernel die `.venv`‑Umgebung auswählen.
3. Relevante Zellen ausführen (Analyse/Export). Trainingscode ist vorhanden, wird aber standardmäßig nicht benötigt.

## Web‑App starten
```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe web_piano_app\app.py
# Standard: http://127.0.0.1:5000
```

## Troubleshooting
- Matplotlib lässt sich im Notebook nicht importieren: Notebook‑Kernel auf `.venv` umstellen oder die Export‑Skripte direkt per `.venv` ausführen.

## Daten & Lizenzen
- MAESTRO‑Daten: Lizenz siehe `maestro-v3.0.0/` → `LICENSE`.
- Projektskripte/Visualisierungen: sofern nicht anders angegeben, nur zu Demonstrations‑ und Studienzwecken.

