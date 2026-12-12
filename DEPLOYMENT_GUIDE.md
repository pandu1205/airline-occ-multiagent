# Deploying the Airline OCC Multi-Agent App to GitHub & Streamlit Community Cloud

## Security Note on Secrets
- `.env` and `.streamlit/secrets.toml` are intentionally excluded in `.gitignore` so your Groq API key is never exposed in a public GitHub repository.
- `.streamlit/secrets.toml.example` is committed as a safe template.

## 1. Push Code to GitHub (CLI Commands)
If you need to push future updates:
```bash
git add .
git commit -m "Update airline multi-agent app"
git push origin main
```

## 2. Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account (`pandu1205`).
2. Click **Create app** -> **Yup, I have an app**.
3. Select:
   - **Repository**: your GitHub repository (e.g. `pandu1205/airline-occ-multiagent`)
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Open **Advanced settings...** -> **Secrets** and paste the contents of your local `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "your_actual_groq_key"
   ```
5. Click **Deploy!** Streamlit Cloud will install `requirements.txt` and launch the app at `https://<your-app-name>.streamlit.app`.
