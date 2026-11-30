import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

LOCAL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "suggested_models": [],
    },
}


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    """Query the OpenAI-compatible /models endpoint for accessible models."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


def generate_email(
    email_topic: str,
    email_sender: str,
    email_recipient: str,
    email_style: str,
    provider: str,
    model_name: str,
    temperature: float,
    base_url: str,
    api_key: str = "",
) -> str:
    """Format a structured email prompt and invoke the selected LLM."""
    if provider == "Ollama (Local / Remote)":
        llm = ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    else:
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url or None,
        )

    template = """
Write an email in a {style} style about the following topic:
{email_topic}

Sender: {sender}
Recipient: {recipient}

Email Text:
"""
    prompt = PromptTemplate(
        input_variables=["style", "email_topic", "sender", "recipient"],
        template=template,
    )
    formatted = prompt.format(
        email_topic=email_topic,
        sender=email_sender,
        recipient=email_recipient,
        style=email_style,
    )
    return llm.invoke(formatted).content


st.set_page_config(page_title="Generate Emails", page_icon="📧", layout="centered")
st.header("Generate Emails 📧")
st.caption("Structured email generator built with LangChain PromptTemplate + Streamlit.")

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "llama3.2:1b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)

with st.form("email_form"):
    form_input = st.text_area("Enter the email topic", height=180)
    col1, col2, col3 = st.columns([10, 10, 7])
    with col1:
        email_sender = st.text_input("Sender Name")
    with col2:
        email_recipient = st.text_input("Recipient Name")
    with col3:
        email_style = st.selectbox(
            "Writing Style",
            ("Formal", "Appreciating", "Not Satisfied", "Neutral"),
            index=0,
        )
    submit = st.form_submit_button("Generate")

if submit:
    if not form_input.strip():
        st.warning("Please enter an email topic first.")
    elif provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner(f"Drafting email with {model_name}..."):
                email_text = generate_email(
                    email_topic=form_input.strip(),
                    email_sender=email_sender.strip() or "Sender",
                    email_recipient=email_recipient.strip() or "Recipient",
                    email_style=email_style,
                    provider=provider,
                    model_name=model_name.strip(),
                    temperature=temperature,
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                )
            st.subheader("Generated Email:")
            st.write(email_text)
        except Exception as exc:
            st.error(f"Email generation failed: {exc}")
