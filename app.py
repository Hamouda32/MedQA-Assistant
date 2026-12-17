
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_MODEL = "Mouhmed23/PubMedQA-Qwen-GRPO"

SYSTEM_PROMPT = (
    "You are a biomedical question-answering assistant. "
    "Answer the question based on the provided context. "
    "Respond with only one word: yes, no, or maybe."
)

st.set_page_config(
    page_title="MedQA Assistant",
    page_icon="🩺",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = (
        torch.float16 if device == "cuda"
        else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_MODEL
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=dtype
    ).to(device)

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_MODEL,
        is_trainable=False
    )

    model.eval()

    return model, tokenizer, device


# Generate an answer
def predict(context, question):

    model, tokenizer, device = load_model()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question:\n{question}"
            )
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return answer.strip().lower()


# Application interface
st.title("🩺 MedQA Assistant")

st.caption(
    "Biomedical Question Answering using Reinforcement Learning"
)

col1, col2, col3 = st.columns(3)

col1.metric("Model", "Qwen 0.5B")
col2.metric("Algorithm", "GRPO")
col3.metric("Test Accuracy", "55%")

st.divider()

context = st.text_area(
    "Research Context",
    height=200,
    placeholder="Enter the scientific research context..."
)

question = st.text_input(
    "Medical Question",
    placeholder="Enter your question..."
)

if st.button("Generate Answer", use_container_width=True):

    if not context.strip() or not question.strip():

        st.warning("Please enter both context and question.")

    else:

        with st.spinner("Generating answer..."):

            answer = predict(context, question)

        st.subheader("Model Prediction")

        if answer in ["yes", "no", "maybe"]:
            st.info(answer.upper())
        else:
            st.error(f"Invalid model output: {answer}")

st.divider()

st.warning(
    "For educational purposes only. "
    "This model must not be used for medical advice "
    "or clinical decisions."
)

st.caption("GenAI - ING5 - Lab 04")
