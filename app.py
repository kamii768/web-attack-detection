"""
Streamlit application for web-attack detection.

The app loads a fine-tuned model from the Hugging Face Hub and classifies
request-like or log-like text as payload or benign.
"""

import streamlit as st
from transformers import pipeline

PATCH = "Patch v1"
STUDENT_ID = "21317822"
MODEL_ID = "HUKEHU/web-attack-codebert"
MAX_INPUT_CHARS = 5000
MAX_MODEL_TOKENS = 256
DISCLAIMER = "This is a teaching prototype, not a production security control."


def get_hf_token():
    """Return HF_TOKEN from Streamlit secrets if configured, otherwise None."""
    try:
        return st.secrets["HF_TOKEN"]
    except Exception:
        return None


@st.cache_resource
def load_classifier():
    """Load the fine-tuned model from the Hub as a CPU text-classification pipeline."""
    return pipeline(
        "text-classification",
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        device="cpu",
        token=get_hf_token(),
        model_kwargs={"low_cpu_mem_usage": False},
    )


def normalize_label(raw_label: str) -> str:
    """Map a model label to a human-readable class name."""
    label = raw_label.lower()
    if "payload" in label or label in {"label_1", "1"}:
        return "Payload / 疑似攻击"
    return "Benign / 良性请求"


def classify_text(classifier, text: str) -> tuple[str, float]:
    """Return predicted label and confidence percentage for input text."""
    truncated = text[:MAX_INPUT_CHARS]
    result = classifier(
        truncated,
        truncation=True,
        max_length=MAX_MODEL_TOKENS,
    )[0]
    return normalize_label(result["label"]), float(result["score"]) * 100


def main() -> None:
    """Render the Streamlit page and handle user input."""
    print(PATCH)

    st.set_page_config(page_title="Web Attack Detection", page_icon="🛡️")
    st.title("Web Attack Detection")
    st.caption(f"Student ID: {STUDENT_ID} | {PATCH}")
    st.info(DISCLAIMER)

    try:
        classifier = load_classifier()
    except Exception as exc:
        st.error(f"模型加载失败：{exc}")
        st.stop()

    text = st.text_area(
        "Paste an HTTP request line, URL path, query string, or log entry:",
        height=220,
    )

    if st.button("Classify"):
        if not text or not text.strip():
            st.warning("请输入请求或日志文本。")
            return

        if len(text) > MAX_INPUT_CHARS:
            st.caption(f"输入超过 {MAX_INPUT_CHARS} 字符，已截断后分类。")

        try:
            label, confidence = classify_text(classifier, text)
            st.success(f"Prediction: **{label}**")
            st.metric("Confidence", f"{confidence:.2f}%")
        except Exception as exc:
            st.error(f"分类失败：{exc}")


if __name__ == "__main__":
    main()