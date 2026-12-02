## Live demo

[Open SnapClass on Streamlit](https://ai-attendence-hysqsubfytoy5ytemdmxsx.streamlit.app/)

## Deploy on Streamlit Community Cloud
Sign into https://share.streamlit.io/ with GitHub, create an app using Reaper-ftw/ai-attendence, branch main, and main file app.py. No environment secrets are needed. Python 3.12 is a suitable choice if offered.

## Optional local run
pip install -r requirements.txt
streamlit run app.py

The optional .env customizes the app title only. No API key, Supabase, native biometric library, microphone or camera is needed.

## Features
- Dashboard with sample attendance history, check-in counts and charts.
- Fictional student and subject selection, manual check-in, and synthetic dual-model verification with matching/mismatched test scenarios.
- Duplicate prevention, attendance filtering and CSV export.
- In-app architecture and limitations explanation.

## Limitations
This is a simulation, not real face or voice recognition; confidence is not a measured real-world accuracy. Data is kept in Streamlit session state (not permanent), with no authentication or real biometric data. Credit the original project inspiration and AI assistance when describing your own contributions.
