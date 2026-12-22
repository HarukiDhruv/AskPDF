# AskPDF

Ask questions about PDFs in plain language. The app retrieves relevant passages and uses Google Gemini to generate an answer.

Check answers against the original document. The app uses an external API, so avoid uploading confidential documents.

## Features

-  **Upload PDFs** via drag-and-drop or file picker
-  **Ask Questions** in plain language
- **Gemini-Powered AI** uses retrieved PDF passages as context
- **Multiple PDFs** supported per session
- **Dark & Light Theme** toggle

---

##  Tech Stack

-  Python + Flask (Backend)
- LangChain + Google Gemini (AI/RAG)
- ChromaDB (Vector DB)
- PyPDF2 (PDF Reader)
-  HTML5 + Vanilla JS + CSS3 (Frontend)

---

##  Getting Started

### Clone the Repository

```bash
git clone https://github.com/HarukiDhruv/AskPDF.git
cd AskPDF
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GOOGLE_API_KEY = Read-Host 'Google Gemini API key' -MaskInput
python app.py
```

Open `http://127.0.0.1:5000`. Use a Gemini key from your own account. The current dependency versions and model names may need updates if the provider retires them. This is a local prototype; do not expose the debug server to the internet.
