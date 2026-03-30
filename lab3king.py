import urllib.request
import json


RAW_KEY = "your_api_key_here"


API_KEY = RAW_KEY.strip()
URL = "https://api.groq.com/openai/v1/chat/completions"

chat_history = [
    {"role": "system", "content": "Ти корисний та розумний помічник. Завжди відповідай українською мовою."}
]

print("="*50)
print(" Лабораторна №3: Чат-бот запущено!")
print(" Напишіть 'вихід' для завершення.")
print("="*50)

while True:
    user_input = input("\nВи: ")
    
    if user_input.lower() in ['вихід', 'exit', 'quit']:
        break
    
    if not user_input.strip():
        continue
        
    chat_history.append({"role": "user", "content": user_input})
    
    
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": chat_history
    }
    
    data = json.dumps(payload).encode('utf-8')
    
    
    req = urllib.request.Request(URL, data=data)
    req.add_header('Content-Type', 'application/json')
    req.add_header('Authorization', f'Bearer {API_KEY}')
    req.add_header('User-Agent', 'Mozilla/5.0')
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            bot_text = result['choices'][0]['message']['content']
            print(f"Бот: {bot_text}")
            chat_history.append({"role": "assistant", "content": bot_text})
            
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        print(f"\n[ПОМИЛКА API {e.code}]: {error_body}")
    except Exception as e:
        print(f"\n[ПОМИЛКА]: {e}")