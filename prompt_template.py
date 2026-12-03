import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.5)

    def chat(self):

        template = '''Dear {user_name}
        Apologizing for the bad experience, we will set and appointment to
        further discuss your problem

        Sincerly
        {brand_name}
        '''

        prompt = PromptTemplate(input_variables=['user_name', 'brand_name'], template=template)
        formatted_prompt = prompt.format(user_name='Vishnu', brand_name='neon')

        response = self.llm.invoke(formatted_prompt)
        print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
