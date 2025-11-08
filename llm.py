import streamlit as st
from langchain_openai import ChatOpenAI
import base64
import tempfile
import io
from PIL import Image
import speech_recognition as sr
import pyttsx3

# Page Configuration
st.set_page_config(page_title=" LLM Vision & Voice App", layout="centered")
st.title(" Multi-Modal LLM App (Text + Image + Voice)")


# API KEYS 

OPENROUTER_KEY = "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"
OPENAI_KEY = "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"


st.sidebar.header(" Settings")
provider = st.sidebar.selectbox(" Choose Provider", ["OpenRouter", "OpenAI"])
temperature = st.sidebar.slider(" Creativity (temperature)", 0.0, 1.0, 0.7)
voice_output = st.sidebar.checkbox(" Enable Voice Output", value=False)

if provider == "OpenRouter":
    api_key = OPENROUTER_KEY
    base_url = "https://openrouter.ai/api/v1"
    default_model = "openai/gpt-4o-mini"
elif provider == "OpenAI":
    api_key = OPENAI_KEY
    base_url = "https://api.openai.com/v1"
    default_model = "gpt-4o-mini"


# Initialize LLM

def generate_response(input_text, image_file=None):
    try:
        llm = ChatOpenAI(
            model=default_model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
        )

        if image_file:
            image_bytes = image_file.read()
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            response = llm.invoke([
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": input_text},
                        {"type": "image_url", "image_url": f"data:image/png;base64,{image_b64}"}
                    ]
                }
            ])
        else:
            response = llm.invoke(input_text)

        return response.content

    except Exception as e:
        return f" Error: {str(e)}"


#  Voice Input Function

def recognize_speech():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info(" Speak now... (listening)")
        audio = recognizer.listen(source, phrase_time_limit=6)
        st.info(" Processing your voice...")
        try:
            text = recognizer.recognize_google(audio)
            st.success(f" Recognized Text: {text}")
            return text
        except sr.UnknownValueError:
            st.error("Sorry, I couldn't understand the audio.")
        except sr.RequestError as e:
            st.error(f"Speech recognition error: {e}")
    return None


#  Voice Output Function

def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 180)
    engine.say(text)
    engine.runAndWait()


# Input Section
st.markdown("###  Enter Text, Speak, or Upload an Image")

# Voice Input Button
if st.button(" Use Voice Input"):
    spoken_text = recognize_speech()
else:
    spoken_text = None

text = st.text_area(" Enter your message:", spoken_text if spoken_text else "")
image_file = st.file_uploader(" Upload an image (optional):", type=["png", "jpg", "jpeg"])

# Generate Response
if st.button(" Generate Response"):
    if not text.strip() and not image_file:
        st.warning("Please enter text or upload an image!")
    else:
        with st.spinner("Thinking... "):
            output = generate_response(text, image_file)
        st.success(" Response:")
        st.write(output)

        if voice_output:
            speak_text(output)

# Footer
st.markdown("---")
st.caption(" Built with Streamlit + LangChain + OpenAI/OpenRouter (Voice + Vision Mode)")
