from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = BASE_DIR / "extracted_images"
DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="MaintiDoc — assistant documentaire", page_icon="🛠️", layout="wide")
st.title("MaintiDoc")
st.caption("Assistant documentaire expérimental — les réponses sont fondées sur les documents chargés; aucune commande d’équipement n’est exécutée.")


def get_settings() -> dict[str, str]:
    return {
        "db_uri": os.getenv("PGVECTOR_CONNECTION", "postgresql+psycopg://postgres:postgres@localhost:5432/maintidoc"),
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"),
        "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
    }


def check_connection(uri: str) -> None:
    from sqlalchemy import create_engine, text
    with create_engine(uri, pool_pre_ping=True).connect() as conn:
        conn.execute(text("SELECT 1"))


def extract_pdf(pdf_path: Path) -> tuple[list[Any], list[dict[str, Any]]]:
    """Use LlamaIndex PDF reader for textual nodes; PyMuPDF extracts embedded figures."""
    from llama_index.core import SimpleDirectoryReader
    from llama_index.core.schema import TextNode
    from llama_index.readers.file import PyMuPDFReader
    import fitz

    docs = SimpleDirectoryReader(input_files=[str(pdf_path)], file_extractor={".pdf": PyMuPDFReader()}).load_data()
    nodes = []
    for doc in docs:
        text = (doc.text or "").strip()
        if text:
            meta = dict(doc.metadata or {})
            page = meta.get("page_label", meta.get("page_number", "?"))
            meta.update({"file_name": pdf_path.name, "page": str(page), "content_type": "text"})
            nodes.append(TextNode(text=text, metadata=meta))

    figures: list[dict[str, Any]] = []
    document = fitz.open(pdf_path)
    for page_idx, page in enumerate(document):
        for image_idx, image in enumerate(page.get_images(full=True)):
            xref = image[0]
            try:
                pix = fitz.Pixmap(document, xref)
                if pix.n - pix.alpha > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                image_path = IMAGE_DIR / f"{pdf_path.stem}_p{page_idx+1}_img{image_idx+1}.png"
                pix.save(image_path)
                figures.append({"page": page_idx + 1, "path": str(image_path), "description": "Figure extraite du PDF; description à renseigner/valider."})
            except Exception as exc:
                st.warning(f"Image de la page {page_idx+1} ignorée : {exc}")
    return nodes, figures


def build_index(nodes: list[Any], settings: dict[str, str]) -> Any:
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.vector_stores.postgres import PGVectorStore

    vector_store = PGVectorStore.from_params(
        database=os.getenv("PGDATABASE", "maintidoc"),
        host=os.getenv("PGHOST", "localhost"),
        password=os.getenv("PGPASSWORD", "postgres"),
        port=int(os.getenv("PGPORT", "5432")),
        user=os.getenv("PGUSER", "postgres"),
        table_name=os.getenv("PGVECTOR_TABLE", "maintidoc_documents"),
        embed_dim=384,
        connection_string=settings["db_uri"],
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    embed_model = HuggingFaceEmbedding(model_name=settings["embed_model"])
    return VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)


def answer_question(question: str, settings: dict[str, str], agentic: bool) -> tuple[str, list[dict[str, Any]]]:
    from llama_index.core import VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.vector_stores.postgres import PGVectorStore
    from llama_index.llms.ollama import Ollama

    vector_store = PGVectorStore.from_params(
        database=os.getenv("PGDATABASE", "maintidoc"), host=os.getenv("PGHOST", "localhost"),
        password=os.getenv("PGPASSWORD", "postgres"), port=int(os.getenv("PGPORT", "5432")),
        user=os.getenv("PGUSER", "postgres"), table_name=os.getenv("PGVECTOR_TABLE", "maintidoc_documents"),
        embed_dim=384, connection_string=settings["db_uri"],
    )
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=HuggingFaceEmbedding(model_name=settings["embed_model"]))
    retriever = index.as_retriever(similarity_top_k=5)
    llm = Ollama(model=settings["llm_model"], base_url=settings["ollama_url"], request_timeout=180.0, temperature=0.1)

    if agentic:
        # Tool-selection loop with LangChain's model-agnostic tool-calling interface.
        from langchain_core.tools import tool
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        @tool
        def search_manual(query: str) -> str:
            """Search passages in the indexed maintenance manual. Use before answering document questions."""
            hits = retriever.retrieve(query)
            return "\n\n".join(f"[page {h.node.metadata.get('page','?')}] {h.node.text[:1800]}" for h in hits) or "Aucun passage pertinent trouvé."

        chat = ChatOllama(model=settings["llm_model"], base_url=settings["ollama_url"], temperature=0.1)
        tool_model = chat.bind_tools([search_manual])
        messages = [SystemMessage(content="Tu es MaintiDoc. Recherche les sources avant de répondre. Réponds en français, uniquement à partir des extraits; cite les pages [p. N]. Si l'information manque, dis-le. Ne donne jamais d'instruction de pilotage d'équipement."), HumanMessage(content=question)]
        gathered: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        for _ in range(4):
            response = tool_model.invoke(messages)
            messages.append(response)
            if not getattr(response, "tool_calls", None):
                return str(response.content), evidence or gathered
            for call in response.tool_calls:
                if call["name"] == "search_manual":
                    result = search_manual.invoke(call["args"])
                    query = call["args"].get("query", "")
                    gathered.append({"tool": call["name"], "query": query})
                    evidence.extend({"page": h.node.metadata.get("page", "?"), "text": h.node.text[:700]} for h in retriever.retrieve(query))
                    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        return "Je n’ai pas pu terminer la recherche agentique; réessayez avec une question plus ciblée.", gathered

    hits = retriever.retrieve(question)
    context = "\n\n".join(f"[page {h.node.metadata.get('page','?')}] {h.node.text}" for h in hits)
    prompt = f"""Réponds en français en te fondant exclusivement sur les extraits ci-dessous. Cite les pages avec [p. N]. Si les extraits ne suffisent pas, indique-le explicitement. Ne déduis pas de consignes opérationnelles absentes.\n\nQUESTION: {question}\n\nEXTRAITS:\n{context}\n\nRÉPONSE:"""
    response = llm.complete(prompt)
    refs = [{"page": h.node.metadata.get("page", "?"), "score": h.score, "text": h.node.text[:700]} for h in hits]
    return str(response), refs


settings = get_settings()
with st.sidebar:
    st.header("Configuration")
    st.code(f"Ollama : {settings['llm_model']}\nEmbeddings : {settings['embed_model']}\nPGVector : {os.getenv('PGHOST','localhost')}:{os.getenv('PGPORT','5432')}")
    agentic = st.toggle("Mode agentique (outil de recherche LangChain)", value=True)
    if st.button("Tester PostgreSQL"):
        try:
            check_connection(settings["db_uri"])
            st.success("Connexion PostgreSQL réussie.")
        except Exception as e:
            st.error(f"Connexion impossible : {e}")

uploaded = st.file_uploader("Charger un manuel PDF", type=["pdf"])
if uploaded:
    target = DATA_DIR / Path(uploaded.name).name
    if not target.exists() or target.stat().st_size != uploaded.size:
        target.write_bytes(uploaded.getvalue())
    st.info(f"Document prêt : {target.name}")

if st.button("Indexer le PDF chargé / recommandé"):
    uploaded_path = (DATA_DIR / Path(uploaded.name).name) if uploaded else DATA_DIR / "attentionisallyouneed.pdf"
    if not uploaded_path.exists():
        st.error("PDF absent : chargez un fichier PDF ci-dessus.")
    else:
        with st.spinner("Extraction, embeddings et indexation en cours…"):
            try:
                check_connection(settings["db_uri"])
                nodes, figures = extract_pdf(uploaded_path)
                if not nodes:
                    st.error("Aucun texte exploitable extrait du PDF.")
                else:
                    build_index(nodes, settings)
                    st.session_state["indexed"] = True
                    st.session_state["figures"] = figures
                    st.success(f"Indexation terminée : {len(nodes)} blocs textuels; {len(figures)} images extraites. Les tableaux natifs intégrés sous forme d’images sont conservés comme figures, pas convertis en cellules structurées.")
            except Exception as e:
                st.exception(e)

if st.session_state.get("figures"):
    with st.expander(f"Figures extraites ({len(st.session_state['figures'])})"):
        for figure in st.session_state["figures"]:
            st.image(figure["path"], caption=f"Page {figure['page']}", width=450)

st.divider()
question = st.text_input("Votre question", placeholder="Ex. Explique le mécanisme d’attention multi-têtes et cite les pages.")
if st.button("Poser la question", type="primary", disabled=not question):
    with st.spinner("Recherche des passages et génération de la réponse…"):
        try:
            result, sources = answer_question(question, settings, agentic)
            st.markdown("### Réponse")
            st.write(result)
            st.markdown("### Sources retrouvées")
            if agentic:
                st.json(sources)
            else:
                for source in sources:
                    st.markdown(f"**Page {source['page']}** — score {source['score']:.3f}" if source["score"] is not None else f"**Page {source['page']}**")
                    st.caption(source["text"])
        except Exception as e:
            st.error("La requête a échoué. Vérifiez PostgreSQL, le nom du modèle Ollama et les dépendances.")
            st.exception(e)
