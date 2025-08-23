import os
from dotenv import load_dotenv
import torch
from image_gen import generate_image
from tools import generate_fairy_tale, extract_description
import gradio as gr 



load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")



# --- Combined pipeline ---
def fairy_tale_pipeline(user_query: str):
    # Step 1: Generate fairy tale text
    story, fact = generate_fairy_tale(user_query)
    # Step 2: Extract description for image
    description = extract_description(story)
    # Step 3: Generate image (using description)
    image = generate_image(description)
    return image, story, fact

# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("## 🧚 Fairy Tale Generator (AI-powered)")
    user_query = gr.Textbox(label="Enter your fairy tale request")
    generate_btn = gr.Button("Generate Fairy Tale")
    
    image_out = gr.Image(label="Generated Illustration")
    story_out = gr.Textbox(label="Fairy Tale", interactive=False, lines=12)
    fact_out = gr.Textbox(label="Educational Fact", interactive=False)
    
    generate_btn.click(
        fairy_tale_pipeline,
        inputs=user_query,
        outputs=[image_out, story_out, fact_out]
    )

if __name__ == "__main__":
    demo.launch()