import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description="the name of the user")
    age: int = Field(description="the age of the user")
    companies: list[str] = Field(description="the companies associated of the user")
    net_worth: str = Field(description="the networth of the user")


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model=os.getenv("GROQ_OPEN_AI_MODEL"), temperature=0.1)

    def chat(self):
        structured_llm = self.llm.with_structured_output(User, method="json_schema")
        text = """Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion. Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal. Musk also became an American citizen in 2002. In 2002, Musk founded and became CEO and chief engineer of SpaceX, a space technology company. Musk joined Tesla as an angel investor in 2004 and became its CEO and product architect in 2008. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) research, but later left; his growing discontent with the organization's direction and leadership in the 2020s AI boom led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired Twitter, a social networking service, and made significant changes, including rebranding it as X in 2023. His other businesses include Neuralink, a neurotechnology company that he co-founded in 2016, and the Boring Company, a tunneling company that he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if certain milestones are met, such as achieving a market capitalization of $8.5 trillion. Musk became the first US-dollar trillionaire upon the initial public offering of SpaceX in June 2026, though a SpaceX stock collapse brought him under the threshold by the next month. Musk was the largest donor in the 2024 United States presidential election, in which he supported Republican nominee Donald Trump. After Trump's inauguration in January 2025, Musk was a Senior Advisor to President Trump and the de facto head of the Department of Government Efficiency (DOGE). Musk left the Trump administration in May 2025 and returned to managing his companies; shortly thereafter he had a public feud with Trump. Musk also became the largest political donor in American history when he supported Republican nominees in the 2026 midterm elections. Musk is a supporter of global far-right politics, figures, and political parties. His political activities, statements and views have made him a polarizing figure. He has been criticized for making unscientific, false and misleading statements, promoting conspiracy theories, and affirming antisemitic, white nationalist and transphobic comments. His acquisition of Twitter was controversial because, following his pledge to decrease censorship, there was an increase in hate speech and misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE and its cuts to the US Agency for International Development (USAID), which researchers estimate have led to hundreds of thousands of deaths."""
        response = structured_llm.invoke(text)
        print(response)
        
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

        # history = [
        #     HumanMessage("I am tired"),
        #     AIMessage(">>>Ich bin müde<<<"),
        #     HumanMessage("I am angry"),
        #     AIMessage(">>>Ich bin wütend<<<"),
        # ]

        # prompt = ChatPromptTemplate.from_messages(
        #     [
        #         ("system", "you are a translator from {original} to {translated}"),
        #         MessagesPlaceholder(variable_name="conversation_history"),
        #         ("human", "{input}"),
        #     ]
        # )

        # messages = prompt.format_messages(
        #     original="English", translated="Malayalam", input="I love you"
        # )

        # chain = prompt | self.llm

        # response = chain.invoke(
        #     {
        #         "original": "English",
        #         "translated": "German",
        #         "input": "I love you",
        #         "conversation_history": history,
        #     }
        # )

        # print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
