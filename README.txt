TRADEMENTOR AI - PART B STARTER PROJECT

Files:
- app.py: complete Streamlit web application
- requirements.txt: Python packages needed by the app

EASIEST BUILD/DEPLOY ROUTE:
1. Create/sign in to GitHub.
2. Create a public repository named tradementor-ai.
3. Upload app.py and requirements.txt from this folder.
4. Open https://share.streamlit.io and sign in with GitHub.
5. Click Create app; choose your repository, branch main, and app.py.
6. Click Deploy.

OPTIONAL GEMINI GENERATIVE AI:
- Go to https://aistudio.google.com/api-keys and check whether your account has free-tier access.
- Create/copy an API key. Never put it directly in app.py or a public GitHub repository.
- In Streamlit Community Cloud, open your app settings / Secrets and add:
  GEMINI_API_KEY = "paste-your-key-here"
- Save and reboot/redeploy the app.
- Free-tier access and quotas are account/model dependent and can change. Do not enable paid billing for this student demo.

IMPORTANT:
- The app uses virtual money only.
- It does not place real trades.
- Historical data and predictions may be wrong or unavailable.
- The app uses a simple TextBlob sentiment demonstration; it is not FinBERT.
- The Gemini explanation is optional. Without a key, a transparent rule-based explanation is shown.
- The virtual account resets when the app session restarts.
