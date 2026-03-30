import gradio as gr
from gtts import gTTS
import os


def text_to_speech(text, language):
    
    if not text.strip():
        return None
    
    
    lang_code = 'uk' if language == "Українська" else 'en'
    
    try:
        
        tts = gTTS(text=text, lang=lang_code, slow=False)
        
        
        filename = "output_audio.mp3"
        tts.save(filename)
        
        return filename
    except Exception as e:
        print(f"Помилка генерації: {e}")
        return None


demo = gr.Interface(
    fn=text_to_speech, 
    inputs=[
        gr.Textbox(label="Введіть текст для озвучення", placeholder="Привіт! Як справи?", lines=3),
        gr.Radio(choices=["Українська", "English"], value="Українська", label="Оберіть мову")
    ],
    outputs=gr.Audio(label="Згенероване мовлення", type="filepath"),
    title=" Генератор мовлення (Text-to-Speech)",
    description="Лабораторна робота №4. Веб-додаток для перетворення тексту у звук за допомогою Google TTS API.",
    theme="default"
)

# --- 3. ЗАПУСК СЕРВЕРА ---
if __name__ == "__main__":
    print("Запуск веб-додатка. Перейдіть за посиланням http://127.0.0.1:7860 у браузері.")
    demo.launch()