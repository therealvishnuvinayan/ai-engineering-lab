import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.5)

    def chat(self):

        # template = """Dear {user_name}
        # Apologizing for the bad experience, we will set and appointment to
        # further discuss your problem

        # Sincerly
        # {brand_name}
        # """

        # prompt = PromptTemplate(
        #     input_variables=["user_name", "brand_name"], template=template
        # )
        # formatted_prompt = prompt.format(user_name="Vishnu", brand_name="neon")

        # response = self.llm.invoke(formatted_prompt)
        # print(response.content)

        history = [
            HumanMessage("I am tired"),
            AIMessage(">>>Ich bin müde<<<"),
            HumanMessage("I am angry"),
            AIMessage(">>>Ich bin wütend<<<"),
        ]

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "you are a translator from {original} to {translated}"),
                MessagesPlaceholder(variable_name="conversation_history"),
                ("human", "{input}"),
            ]
        )

        # messages = prompt.format_messages(
        #     original="English", translated="Malayalam", input="I love you"
        # )

        chain = prompt | self.llm

        response = chain.invoke(
            {
                "original": "English",
                "translated": "German",
                "input": "I love you",
                "conversation_history": history,
            }
        )

        print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
