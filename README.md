# CS-370 Artificial Intelligence: OEL and Semester Project

Group members

| Name | CMS ID |
|---|---|
| Muhammad Ahmad | 0000479502 |
| Kamran Iqbal | 0000486690 |
| Muhammad Sohail Hafeez | 0000486687 |
| Muhammad Ali | 0000455268 |

This repository has two folders. Read the README inside each one for the full details.

| Folder | What it is | Start here |
|---|---|---|
| [`OEL/`](OEL/) | Open Ended Lab: autonomous delivery agent (modelling, six search algorithms written from scratch, our own admissible heuristic, experiments, 5-page IEEE report) | [`OEL/README.md`](OEL/README.md) |
| [`Project/`](Project/) | Semester project: Smart City Delivery Control Tower (rival agent, fleet scheduling CSP, delivery risk network, integrated simulation, Groq LLM dispatcher, Streamlit dashboard, 8-page IEEE report) | [`Project/README.md`](Project/README.md) |

The project builds on the OEL: it reuses the same city, the same twists (one-way streets, wind drift, parcel priority) and the same A* planner.

**About the Groq API key:** we removed it ourselves before uploading. `.env` is never committed. To run the dispatcher, create your own key at
https://console.groq.com and paste it in `Project/.env` (see `Project/README.md`). Everything else runs without a key.

Quick start for the demo (from the `Project` folder): `venv\Scripts\python.exe -m streamlit run frontend/app.py`
(`venv` is not uploaded, create it with the setup steps in `Project/README.md`).

The instructor's handouts (the OEL and project PDFs) are included for reference; they are not our work.
