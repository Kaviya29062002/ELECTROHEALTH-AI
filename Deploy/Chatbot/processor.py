import os
import json
import random
import nltk
from nltk.stem import WordNetLemmatizer
from googletrans import Translator
from gtts import gTTS
from pygame import mixer
import google.generativeai as genai


lemmatizer = WordNetLemmatizer()
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


genai.configure(api_key="AIzaSyBrA2ghIwUF3CvlPSO8_buiRaydxOxEMiQ")
model = genai.GenerativeModel("gemini-2.5-flash")  



translator = Translator()

def clean_up_sentence(sentence, source_lang='en', target_lang='en'):
    """Translates and tokenizes the input text"""
    translation = translator.translate(sentence, src=source_lang, dest=target_lang).text
    sentence_words = nltk.word_tokenize(translation)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    print("This is the input text ", sentence_words)
    return sentence_words


def chatbot_response(msg, source_lang='en', target_lang='en', save_path="Responses/response.mp3"):
    """Generates response using Gemini instead of local model"""
    try:

        prompt = f"""You are a helpful medical and health assistant focused on varicose veins and vascular health.

    Your tasks:
    - Answer questions about varicose veins, spider veins, and vein health.
    - Explain causes, symptoms, risk factors, diagnosis, and treatment options.
    - Provide prevention tips and healthy lifestyle suggestions.
    - Answer general medical questions in a simple and understandable way.

    Important:
    - Do not give dangerous medical advice.
    - Encourage users to consult a healthcare professional for diagnosis or treatment.

    User Question: {msg}
    """
        
        response = model.generate_content(prompt)
        result = response.text.strip()


        translation = translator.translate(result, src=source_lang, dest=target_lang).text

        # 🔊 Text to speech
        tts = gTTS(text=translation, lang=target_lang)
        tts.save(save_path)
        mixer.init()
        sound = mixer.Sound(save_path)
        sound.play()

        return translation

    except Exception as e:
        print("Error in chatbot_response:", e)
        return "Sorry, I couldn't process your question. Please try again."


# Example usage
if __name__ == "__main__":
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']:
            break
        response = chatbot_response(user_input)
        print("Bot:", response)
