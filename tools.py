from langchain_groq import ChatGroq
from langchain.chains import ConversationChain
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from dotenv import load_dotenv
import os 
import random 

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    groq_api_key= groq_key,
    model_name="llama-3.3-70b-versatile",  # Groq model
    temperature=0.7
)

# --- Setup Memory ---
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# --- Wikipedia tool ---
wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
tools = [
    Tool.from_function(
        func=wiki.run,
        name="Wikipedia",
        description="The tool has to be used always. The tool fetches some random educational/scientific fact."
    )
]

# --- Few-shot examples ---
examples = [
    {
        "input": "Tell me a fairy tale about the sun and the moon.",
        "output": "Once upon a time, the Sun and the Moon were siblings who loved each other dearly..."
    },
    {
        "input": "Make a fairy tale about a lonely mountain.",
        "output": "Long ago, there was a mountain that stood tall and proud, but it longed for friendship..."
    }
]

example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template="User request: {input}\nFairy tale: {output}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="User request: {input}\nFairy tale:",
    input_variables=["input"]
)

# --- Initialize agent ---
agent = initialize_agent(
    tools,
    llm,
    agent="conversational-react-description",
    memory=memory,
    verbose=True
)

# --- Function to generate fairy tale ---
def generate_fairy_tale(query: str):
    # Step 1: Try to fetch educational fact
    try:
        topic = query if query.strip() else random.choice(["dolphins", "trees", "stars", "bees"])
        fact = wiki.run(topic)
        if not fact:
            fact = f"{topic.capitalize()} is fascinating in nature."
    except Exception:
        fact = "Nature is full of mysteries and wonders."
    
    # Step 2: Build few-shot prompt with fact included
    enriched_query = f"{query}\nInclude this educational fact in the story: {fact}"
    prompt = few_shot_prompt.format(input=enriched_query)
    
    # Step 3: Run the agent to generate story
    story = agent.run(prompt)
    
    return story, fact

# --- Function to extract short description for images ---
def extract_description(story: str):
    desc_prompt = PromptTemplate(
        input_variables=["story"],
        template="""
        Summarize the following fairy tale into a very short description (one sentence or keywords)
        suitable for generating an illustration:

        {story}

        Return only the short description or keywords.
        """
    )
    return llm.invoke(desc_prompt.format(story=story)).content.strip()

# --- Example run ---
if __name__ == "__main__":
    query = input("Enter your fairy tale request: ")
    story, fact = generate_fairy_tale(query)
    description = extract_description(story)

    print("\n--- Fairy Tale ---\n", story)
    print("\n--- Educational Fact ---\n", fact)
    print("\n--- Image Prompt ---\n", description)