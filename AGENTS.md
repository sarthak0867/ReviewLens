# Rules for this project
- The GitHub repository https://github.com/sarthak0867/ReviewLens.git (branch main) is connected to the
  live Streamlit app. Anything pushed there changes the public app.
- Whenever I ask for a change to the web app or code, make only that change.
- Then test it: run python -m py_compile app.py analysis.py, start the app
  locally, and give me the local URL.
- Show me the changed files. After I confirm it works, commit with a clear
  message and push to GitHub, so the repository stays up to date.
- If a new library is used, add it to requirements.txt.
- If a function in analysis.py changes and the notebook has the same
  function, tell me, so both can be kept the same.
- Never force push. Never commit passwords, keys, venv or __pycache__.
