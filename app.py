# Streamlit interface for Bridge. Tool implementations are registered in
# TOOL_REGISTRY after their modules are provided.
# Run with: streamlit run app.py

from pathlib import Path
import hashlib

import streamlit as st

from BSAN400Project_Prompt import create_chat_history, ask_Bridge, client as openai_client
from document_retrieval import (
    SUPPORTED_EXTENSIONS,
    build_document_index,
    extract_sections,
    retrieve_relevant_chunks,
)
from readability_tool import analyze_uploaded_file as run_readability
from caveats_tool import analyze_uploaded_file as run_caveats
from jargon_tool import analyze_uploaded_file as run_jargon
from audience_profile_tool import analyze_uploaded_file as run_audience_profiles


BASE_DIR = Path(__file__).resolve().parent
COMPANY_LOGO = BASE_DIR / "images" / "the_document_decoder.svg"
BRIDGE_ICON = BASE_DIR / "images" / "bridge_icon.svg"

AVATARS = {"user": "👀", "assistant": str(BRIDGE_ICON)}

# Each tool callable accepts uploaded file bytes and the original filename.
TOOL_REGISTRY = {
    "Readability score": run_readability,
    "Check caveats": run_caveats,
    "Find jargon": run_jargon,
    "Audience profiles": run_audience_profiles,
}


def initialize_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = create_chat_history()
    st.session_state.setdefault("uploaded_file", None)
    st.session_state.setdefault("uploaded_file_key", None)
    st.session_state.setdefault("tool_runs", [])
    st.session_state.setdefault("selected_tool", None)
    st.session_state.setdefault("tool_result", None)
    st.session_state.setdefault("document_index", None)
    st.session_state.setdefault("document_index_error", None)
    st.session_state.setdefault("document_text", "")
    st.session_state.setdefault("retrieved_chunks", [])


def reset_workflow():
    """Start a fresh chat while retaining the document, index, and tool runs."""
    st.session_state.chat_history = create_chat_history()
    st.session_state.retrieved_chunks = []
    sync_analysis_context()


def sync_analysis_context():
    """Keep every completed tool result available to Bridge in a system message."""
    base_history = create_chat_history()
    conversation = [
        message
        for message in st.session_state.chat_history
        if message.get("role") != "system"
    ]
    blocks = []
    if st.session_state.tool_runs:
        for run_number, run in enumerate(st.session_state.tool_runs, start=1):
            blocks.append(
                f"Analysis run {run_number}: {run['tool_name']}\n"
                f"Uploaded file: {run['filename']}\n"
                f"Tool result:\n{run['result']}"
            )
    if st.session_state.retrieved_chunks:
        excerpts = "\n\n".join(
            f"Source: {chunk['source']}\n{chunk['text']}"
            for chunk in st.session_state.retrieved_chunks
        )
        blocks.append(
            "Retrieved document excerpts for the latest question. Use these as "
            "the source of truth and cite the source labels in your answer:\n\n"
            + excerpts
        )
    if blocks:
        base_history.append(
            {
                "role": "system",
                "content": (
                    "Use the completed analyses and retrieved document evidence below "
                    "when answering. Do not claim to have run tools or reviewed material "
                    "beyond the uploaded document and these results.\n\n"
                    + "\n\n---\n\n".join(blocks)
                ),
            }
        )
    st.session_state.chat_history = base_history + conversation


st.set_page_config(page_title="Bridge - The Document Decoder", page_icon=str(BRIDGE_ICON))
initialize_state()

if COMPANY_LOGO.exists():
    st.image(str(COMPANY_LOGO), alt="The Document Decoder")
st.caption("Put Your Documents to Work")

with st.sidebar:
    st.header("Document analysis")
    uploaded = st.file_uploader("Upload a file for analysis", key="document_uploader")
    st.caption(
        "Search supports " + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        + ". Scanned PDFs and images need OCR first."
    )
    st.caption("Document embeddings use the OpenAI API and may incur usage charges.")

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        new_file_key = hashlib.sha256(
            uploaded.name.encode("utf-8") + b"\0" + file_bytes
        ).hexdigest()
        if st.session_state.get("uploaded_file_key") != new_file_key:
            st.session_state.uploaded_file = {
                "name": uploaded.name,
                "bytes": file_bytes,
            }
            st.session_state.uploaded_file_key = new_file_key
            st.session_state.tool_runs = []
            st.session_state.selected_tool = None
            st.session_state.tool_result = None
            st.session_state.document_index = None
            st.session_state.document_index_error = None
            st.session_state.document_text = ""
            st.session_state.retrieved_chunks = []
            st.session_state.chat_history = create_chat_history()
            with st.spinner("Extracting and indexing the document for Bridge..."):
                try:
                    sections = extract_sections(file_bytes, uploaded.name)
                    st.session_state.document_text = "\n\n".join(
                        section["text"] for section in sections
                    )
                    st.session_state.document_index = build_document_index(
                        file_bytes,
                        uploaded.name,
                        openai_client,
                    )
                except Exception as exc:
                    st.session_state.document_index_error = str(exc)
    elif st.session_state.uploaded_file is not None:
        # The uploader was cleared; discard state tied to the old document.
        st.session_state.uploaded_file = None
        st.session_state.uploaded_file_key = None
        st.session_state.tool_runs = []
        st.session_state.selected_tool = None
        st.session_state.tool_result = None
        st.session_state.document_index = None
        st.session_state.document_index_error = None
        st.session_state.document_text = ""
        st.session_state.retrieved_chunks = []
        st.session_state.chat_history = create_chat_history()

    if st.session_state.uploaded_file:
        st.success(f"Ready: {st.session_state.uploaded_file['name']}")
        if st.session_state.document_index:
            st.caption(
                f"Indexed {st.session_state.document_index['word_count']:,} words "
                f"in {st.session_state.document_index['chunk_count']} searchable chunks."
            )
        elif st.session_state.document_index_error:
            st.warning(f"Document search is unavailable: {st.session_state.document_index_error}")
            if st.button("Retry document indexing", key="retry_document_index", width="stretch"):
                with st.spinner("Retrying document indexing..."):
                    try:
                        st.session_state.document_index = build_document_index(
                            st.session_state.uploaded_file["bytes"],
                            st.session_state.uploaded_file["name"],
                            openai_client,
                        )
                        st.session_state.document_index_error = None
                    except Exception as exc:
                        st.session_state.document_index_error = str(exc)
                st.rerun()
        if TOOL_REGISTRY:
            for tool_name, tool_function in TOOL_REGISTRY.items():
                if st.button(tool_name, key=f"run_tool_{tool_name}", width="stretch"):
                    st.session_state.selected_tool = tool_name
                    with st.spinner(f"Running {tool_name}..."):
                        try:
                            result = tool_function(
                                st.session_state.uploaded_file["bytes"],
                                st.session_state.uploaded_file["name"],
                            )
                            st.session_state.tool_runs.append(
                                {
                                    "tool_name": tool_name,
                                    "filename": st.session_state.uploaded_file["name"],
                                    "result": result if isinstance(result, str) else str(result),
                                }
                            )
                            st.session_state.tool_result = result
                            sync_analysis_context()
                        except Exception as exc:
                            st.session_state.tool_result = f"Tool failed: {exc}"
                    st.rerun()
        else:
            st.info("No analysis tools are available. Check that all four tool modules are beside app.py.")

    if st.button("New conversation", width="stretch"):
        reset_workflow()
        st.rerun()

st.title("Bridge")

if not st.session_state.uploaded_file:
    st.info("Upload a file in the sidebar to begin.")
elif not st.session_state.tool_runs:
    st.info("Choose and run a tool from the sidebar to analyze the uploaded file.")
else:
    st.subheader("Document analyses")
    for run_number, run in enumerate(st.session_state.tool_runs, start=1):
        with st.expander(f"{run_number}. {run['tool_name']} — {run['filename']}", expanded=True):
            st.markdown(run["result"])

    if st.session_state.document_index_error:
        st.warning(
            "Bridge can answer from completed tool results, but document search is "
            f"unavailable: {st.session_state.document_index_error}"
        )

    if st.session_state.tool_result and str(st.session_state.tool_result).startswith("Tool failed:"):
        st.error(st.session_state.tool_result)

    for message in st.session_state.chat_history:
        if message["role"] != "system":
            with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
                st.markdown(message["content"])

    user_prompt = st.chat_input("Ask Bridge about the analysis...")
    if user_prompt:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(user_prompt)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            with st.spinner("Bridge is thinking..."):
                try:
                    if st.session_state.document_index:
                        st.session_state.retrieved_chunks = retrieve_relevant_chunks(
                            st.session_state.document_index,
                            user_prompt,
                            openai_client,
                        )
                        sync_analysis_context()
                    answer = ask_Bridge(
                        st.session_state.chat_history,
                        user_prompt,
                        document_text=st.session_state.document_text,
                    )
                except Exception as exc:
                    answer = f"Bridge could not complete that response: {exc}"
                    if (
                        not st.session_state.chat_history
                        or st.session_state.chat_history[-1].get("role") != "user"
                        or st.session_state.chat_history[-1].get("content") != user_prompt
                    ):
                        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
            st.markdown(answer)
