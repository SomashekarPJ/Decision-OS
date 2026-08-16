# DecisionOS v2 — Deployment Guide

This guide covers how to push your codebase to **GitHub** and deploy it live to the internet using **Streamlit Community Cloud** so you can put a live URL on your resume.

---

## Part 1: Initializing GitHub

Before deploying, your code needs to live in a GitHub repository.

### 1. Protect Your API Keys
Your `.env` file contains your private Groq API key. You **must not** push this to GitHub. We have already created a `.gitignore` file for you, but double-check that it includes:
```text
.env
__pycache__/
*.pyc
venv/
.pytest_cache/
```

### 2. Initialize Git
Run these commands in your project root terminal:
```bash
git init
git add .
git commit -m "Initial commit for DecisionOS v2"
```

### 3. Push to GitHub
1. Go to [github.com/new](https://github.com/new) and log in.
2. Create a new repository named `decisionos-v2`. (You can make it Public so recruiters can see it).
3. Do **not** initialize it with a README or `.gitignore` (we already have them locally).
4. Run the code GitHub gives you at the bottom of the page in your terminal. It will look similar to this:

```bash
git branch -M main
git remote add origin https://github.com/yourusername/decisionos-v2.git
git push -u origin main
```

---

## Part 2: Deploying to Streamlit Cloud

Streamlit Community Cloud lets you host your app for free directly from your GitHub repository.

### 1. Account Setup
1. Go to [share.streamlit.io](https://share.streamlit.io/).
2. Log in using your GitHub account.

### 2. Deploy the App
1. Click **"New app"**.
2. Make sure you select the GitHub repository you just created (`yourusername/decisionos-v2`).
3. Set the **Main file path** to: `app_streamlit_fixed.py`
4. Click **Deploy!**

> [!WARNING]
> Your app will fail on the first run because it doesn't have your API key yet!

### 3. Configure Secrets (Adding your Groq API Key)
Since we didn't push your `.env` file, you need to securely give Streamlit your API key.

1. On your deployed Streamlit app, click the **Settings** gear icon in the bottom right corner (or in the top right menu).
2. Go to the **Secrets** section.
3. Paste the contents of your local `.env` file into the text box:
```toml
GROQ_API_KEY="your_actual_api_key_here"
```
4. Click **Save**.

### 4. Wait for Build
Streamlit will automatically reboot your app, install `requirements.txt`, and pull down the data. Once the spinner stops, your app is live!

---

### Best Practices for Your Resume 📄
Now that your project is live:
1. Update `README.md` to add your live link at the very top.
2. Put the link under your "Projects" section on your resume alongside a 3-bullet-point description.
3. Include the link to your GitHub repo so technical interviewers can read your `orchestrator.py` logic.
