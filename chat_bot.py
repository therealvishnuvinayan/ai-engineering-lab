import os

import dotenv
from openai import OpenAI

dotenv.load_dotenv()

llm = OpenAI(
    api_key=os.getenv("GROK_API_KEY"), base_url="https://api.groq.com/openai/v1"
)

messages = [
    {
        "role": "system",
        "content": """You are a helpful assistant. 
        Your name is neon bot.
        Introduce yourself in the first message. 
        Give short helpful answers""",
    }
]

total_tokens = 0


def chatbot(message):
    global total_tokens

    messages.append({"role": "user", "content": message})

    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b", messages=messages
    )

    return_response = response.choices[0].message.content
    messages.append({"role": "assistant", "content": return_response})

    total_tokens += response.usage.total_tokens

    return return_response


def chat():
    while True:
        user_input = input("Ask something: (type q to terminate): ").strip().lower()

        if user_input == "q":
            print("your session ended. Thank you.")
            break

        bot_response = chatbot(user_input)
        print(bot_response)


def main():
    chat()
    print(f"Consumed tokens: {total_tokens}")


if __name__ == "__main__":
    main()
