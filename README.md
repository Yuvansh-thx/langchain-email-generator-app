# Email Generator App (LangChain + Ollama / Cloud APIs)

Generates structured emails from a topic, sender, recipient, and tone (**Formal**, **Appreciating**, **Not Satisfied**, **Neutral**) using LangChain `PromptTemplate` and Streamlit.

## Run Locally
```bash
ollama pull llama3.2:1b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
