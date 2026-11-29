import os
import dotenv
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):

        # self.llm = OpenAI(
        #     api_key=os.getenv("GROK_API_KEY"), base_url="https://api.groq.com/openai/v1"
        # )

        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                "role": "system",
                "content": """Classify the sentiment of the text as positive. negative or neutral""",
            },
            {"role": "user", "content": "the wait time is way very less"},
            {"role": "assistant", "content": "sentiment: positive"},
            {"role": "user", "content": "the wait time is way too long"},
            {"role": "assistant", "content": "sentiment: negative"},
            {
                "role": "user",
                "content": "it was an average experience. nothing special",
            },
            {"role": "assistant", "content": "sentiment: neutral"},
        ]

    def sentiment_analysis(self, text):
        # response = self.llm.chat.completions.create(
        #     model=os.getenv("GROK_OPEN_AI_MODEL"),
        #     temperature=0.1,
        #     messages=[*self.messages, {"role": "user", "content": text}],
        # )
        # return response.choices[0].message.content
        
        labels = ['finance', 'health', 'sports']
        result = self.classifier(text, candidate_labels = labels)
        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("fitness activity is good for health")
    print(sentiment)


if __name__ == "__main__":
    main()
