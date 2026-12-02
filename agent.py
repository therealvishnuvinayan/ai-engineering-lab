import dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.5)

        self.messages = [SystemMessage("Give short answers")]

    def chat_loop(self):
        while True:
            user_input = input("Ask something: (type q to terminate): ").strip().lower()

            if user_input == "q":
                print("your session ended. Thank you.")
                break

            self.messages.append(HumanMessage(user_input))

            response = self.llm.invoke(self.messages)

            self.messages.append(response)

            print(response.content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
