import os

import dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

dotenv.load_dotenv()

class Agent:
    def __init__(self):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.5)

        self.messages = [SystemMessage("Give short answers.")]

        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt='Give short answers',
            checkpointer=InMemorySaver()
        )

    def chat_loop(self):
        while True:
            user_input = input("Ask something: (type q to terminate): ").strip().lower()

            if user_input == "q":
                print("your session ended. Thank you.")
                break

            config = {
                'configurable': {
                    'thread_id': 'session_1'
                }
            }

            response = self.agent.invoke({
                'messages': [HumanMessage(content=user_input)]
            }, config=config)

            print(response['messages'][-1].content)

def main():      
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()