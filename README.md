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
cd AskPDF```
