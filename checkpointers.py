import os

import dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

# from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
import uuid
from langchain.agents.middleware import SummarizationMiddleware

dotenv.load_dotenv()


class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.5)

        self.messages = [SystemMessage("Give short answers.")]

        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt="Give short answers",
            checkpointer=checkpointer,
            middleware=[
                SummarizationMiddleware(
                    model=self.llm,
                    trigger=('tokens', 100),
                    keep=('messages', 5)
                )
            ]
        )

    def chat_loop(self):

        active_session = "session_1"

        while True:
            user_input = input(
                f"({active_session}) Ask something: (type q to terminate or ch to change sessions): "
            ).strip()

            if user_input == "q":
                print("your session ended. Thank you.")
                break

            if user_input == "ch":
                active_session = (
                    "session_2" if active_session == "session_1" else "session_1"
                )
                print("session changed")
                continue

            config = {"configurable": {"thread_id": active_session}}

            response = self.agent.invoke(
                {"messages": [HumanMessage(content=user_input)]}, config=config
            )

            print(response["messages"][-1].content)

        config_history = {"configurable": {"thread_id": "session_1"}}

        state = self.agent.get_state(config_history)
        print(state.values['messages'])

def main():
    print(str(uuid.uuid4()))
    db_url = os.environ["DATABASE_URL"]

    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        agent = Agent(checkpointer)
        agent.chat_loop()


if __name__ == "__main__":
    main()
