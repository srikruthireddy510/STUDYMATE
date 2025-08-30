# app.py

import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI
from diffusers import StableDiffusionPipeline
import torch
import numpy as np # Faiss requires numpy

# --- Page Configuration ---
# Use st.set_page_config() as the first Streamlit command.
st.set_page_config(page_title="AI Multi-Tool", layout="wide")

st.title("🧠 AI-Powered Multi-Tool App")
st.markdown("A versatile app for PDF Q&A, general chat, and text-to-image generation.")

# --- Model and Client Initialization ---

# This function will be cached, so models are only loaded once.
# This improves performance when switching tabs.
@st.cache_resource
def load_models():
    """Loads and caches all the necessary machine learning models."""
    # SentenceTransformer for creating text embeddings
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Image generation pipeline from Hugging Face
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        st.info(f"Image generation model will run on: {device.upper()}")
        
        # This line reads your Hugging Face Token from the secrets.toml file
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5", # Using a more standard model
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            token=st.secrets.get("HF_TOKEN") # Safely get the token
        ).to(device)
    except Exception as e:
        st.warning(f"⚠️ Could not load the Stable Diffusion model for image generation. Feature will be disabled. Error: {e}")
        pipe = None
        
    return embedder, pipe

embedder, pipe = load_models()

# Initialize OpenAI client
# This line reads your OpenAI API Key from the secrets.toml file
try:
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
except Exception:
    st.error("❌ OpenAI API key not found. Please add it to your secrets file to enable Chat and PDF Q&A.")
    client = None

# --- PDF Q&A Tab ---
def pdf_qa_tab():
    st.header("📄 PDF Question & Answering")
    st.info("Upload a PDF and ask questions about its content.")
    
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf", key="pdf_uploader")
    
    if uploaded_file:
        try:
            reader = PdfReader(uploaded_file)
            # Extract text and handle cases where pages might have no text
            text_parts = [page.extract_text() for page in reader.pages if page.extract_text()]
            text = " ".join(text_parts)
            
            if not text.strip():
                st.error("❌ No extractable text was found in this PDF file.")
                return
                
            # Split text into sentences for better embedding context
            sentences = text.split(". ")
            
            with st.spinner("Processing PDF and creating index... This may take a moment."):
                # Encode sentences into embeddings
                embeddings = embedder.encode(sentences, convert_to_tensor=True).cpu().numpy()
                
                # Build a FAISS index for efficient searching
                index = faiss.IndexFlatL2(embeddings.shape[1])
                index.add(np.array(embeddings, dtype=np.float32))

            query = st.text_input("Ask a question about the PDF's content", key="pdf_query")

            if query and client:
                with st.spinner("Searching for answers..."):
                    # Find the most relevant sentences in the PDF
                    query_embedding = embedder.encode([query], convert_to_tensor=True).cpu().numpy()
                    _, indices = index.search(np.array(query_embedding, dtype=np.float32), k=5)
                    
                    # Combine the relevant sentences to form a context
                    context = " ".join([sentences[i] for i in indices[0]])
                    
                    # Generate an answer using OpenAI based on the context
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": "You are a helpful assistant. Answer the user's question based only on the provided context from the PDF. If the answer is not in the context, say so."},
                            {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
                        ]
                    )
                    st.write("**Answer:**")
                    st.write(response.choices[0].message.content)
            elif query and not client:
                 st.error("Cannot generate an answer because the OpenAI client is not configured.")

        except Exception as e:
            st.error(f"An error occurred while processing the PDF: {e}")

# --- General Chatbot Tab ---
def general_chatbot_tab():
    st.header("💬 General Chatbot")
    st.info("Have a conversation with an AI assistant.")
    
    user_input = st.text_input("Ask me anything", key="chatbot_input")

    if user_input and client:
        try:
            with st.spinner("Thinking..."):
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": user_input}]
                )
                st.write("**Response:**")
                st.write(response.choices[0].message.content)
        except Exception as e:
            st.error(f"An error occurred: {e}")
    elif user_input and not client:
        st.error("Cannot get a response because the OpenAI client is not configured.")

# --- Text-to-Image Tab ---
def text_to_image_tab():
    st.header("🎨 Text-to-Image Generation")
    st.info("Create an image from a text description using a Stable Diffusion model.")
    
    if not pipe:
        st.error("The Image Generation model is not available. Please check the startup logs for errors.")
        return

    prompt = st.text_area("Enter your image prompt", key="image_prompt", placeholder="A majestic lion jumping from a fire hoop")
    negative_prompt = st.text_input("Enter a negative prompt (optional - things to avoid)", key="image_neg_prompt", placeholder="blurry, bad anatomy, ugly")

    if st.button("Generate Image"):
        if not prompt.strip():
            st.warning("Please enter a prompt to generate an image.")
        else:
            with st.spinner("Generating image... this might take a moment."):
                try:
                    image = pipe(prompt, negative_prompt=negative_prompt).images[0]
                    st.image(image, caption="Generated Image", use_column_width=True)
                except Exception as e:
                    st.error(f"An error occurred during image generation: {e}")

# --- Main Application Layout ---
# Create the tabs for each tool
tab1, tab2, tab3 = st.tabs(["📄 PDF Q&A", "💬 General Chatbot", "🎨 Text-to-Image"])

# Populate each tab with its respective function
with tab1:
    pdf_qa_tab()

with tab2:
    general_chatbot_tab()

with tab3:
    text_to_image_tab()

# Load your HTML file (ensure the filename is correct, e.g., "custom.html")
with open("custom.html", "r", encoding="utf-8") as f:
    html_code = f.read()

# Render inside Streamlit
st.markdown(html_code, unsafe_allow_html=True)

    