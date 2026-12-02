import dotenv
import os
from langchain_groq import ChatGroq

dotenv.load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_OPEN_AI_MODEL"),
    temperature=0.5
)

def main():
    response = llm.invoke('What is the capital of france')
    print(response.tool_calls)

if __name__ == '__main__': 
    main()