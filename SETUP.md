\# Setup Guide — AI-DocSense



\## Prerequisites

\- Python 3.11 (not 3.12 or higher)

\- Git

\- Free Groq API key (no credit card needed)



\## Step 1 — Get a Free Groq API Key

1\. Go to https://console.groq.com

2\. Sign up with Google

3\. Click API Keys → Create API Key

4\. Copy the key (starts with gsk\_...)



\## Step 2 — Clone the Repo

git clone https://github.com/poojadshende/AI-DocSense.git

cd AI-DocSense/rag-docqa/backend



\## Step 3 — Create Virtual Environment

py -3.11 -m venv venv

venv\\Scripts\\activate



\## Step 4 — Install Dependencies

pip install -r requirements.txt



\## Step 5 — Create .env File

Run in CMD:

echo OPENAI\_API\_KEY=your\_groq\_key\_here> .env

echo OPENAI\_MODEL=llama3-70b-8192>> .env



\## Step 6 — Start the Server

uvicorn app:app --port 8000



\## Step 7 — Open the App

\- API docs: http://localhost:8000/docs

\- Frontend: open frontend/index.html in browser



\## Notes

\- Keep CMD window open while using the app

\- Server stops when you close CMD

\- Groq is free with generous limits

