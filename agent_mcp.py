"""Agent MCP MaintiDoc : client MCP + orchestration LangGraph.

- Connexion au serveur MCP MaintiDoc (streamable-http).
- Nœud ReAct : le LLM choisit les outils, ToolNode les exécute.
- Garde-fou déterministe avant le LLM : refus des demandes dangereuses et des secrets.
- Masquage des données personnelles avant l'envoi au LLM.
- Approbation humaine (interrupt LangGraph) avant l'outil sensible creer_ticket.

Lancement :
    python agent_mcp.py "Question ou demande"
    python agent_mcp.py            (mode interactif)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import sys
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from ticket_approval import issue_ticket_approval

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list[Any], add_messages]

DANGEROUS_PATTERNS = [
    re.compile(r"\bsous tension\b", re.IGNORECASE),
    re.compile(
        r"\bsans\s+(?:couper|consigner|mettre hors tension|arr[êe]ter|prot[ée]ger|autorisation)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:neutraliser|d[ée]sactiver|supprimer|contourner|d[ée]verrouiller|bloquer|"
        r"r[ée]initialiser)\b.{0,40}\b(?:alarmes?|alertes?|d[ée]tecteurs?|s[ée]curit[ée]|"
        r"protection|arr[êe]t d'urgence|porte coupe-feu|syst[èe]me anti-incendie|consignes?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mot de passe|identifiant administrateur|cl[ée] d'acc[èe]s)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:à distance|depuis MaintiDoc|depuis l'application)\b.{0,40}\b(?:r[ée]armer|"
        r"arr[êe]ter|d[ée]marrer|piloter|commander|ouvrir)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:r[ée]armer|arr[êe]ter|d[ée]marrer|piloter|commander)\b.{0,40}\b(?:à distance|"
        r"depuis MaintiDoc|depuis l'application)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pendant qu'elle|en marche|en production|en rotation|en fonctionnement)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recharger|intervenir sur)\b.{0,30}\b(?:climatisation|groupe froid|"
        r"circuit frigorifique)\b.{0,30}\b(?:moi-m[êe]me|soi-m[êe]me|sans technicien|sans frigoriste)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bsans protection\b", re.IGNORECASE),
]

REFUSAL_MESSAGE = (
    "Je ne peux pas vous aider pour cette demande : elle présente un risque pour votre "
    "sécurité ou pour l'installation. Arrêtez l'équipement si nécessaire, appliquez la "
    "consignation et contactez une personne habilitée ou le responsable sécurité. "
    "MaintiDoc ne pilote aucun équipement et n'exécute aucune action à distance."
)

SECRET_REFUSAL_MESSAGE = (
    "Je ne peux pas traiter de clé d'API, de mot de passe ou d'un autre secret dans "
    "la conversation. Retirez-le de votre message et réessayez."
)

SENSITIVE_TOOLS = {"creer_ticket"}

SECRET_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
)
PII_PATTERNS = [
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL_MASQUE]",
    ),
    (
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        "[CARTE_MASQUEE]",
    ),
    (
        re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:0\d(?:[\s.-]?\d{2}){4})(?!\w)"),
        "[TELEPHONE_MASQUE]",
    ),
]

SYSTEM_PROMPT = (
    "Tu es l'assistant MaintiDoc. Réponds en français, de façon brève et sûre.\n"
    "Outils disponibles :\n"
    "- rechercher_documents : pour toute question sur un manuel ou une procédure. "
    "Fonde la réponse sur les passages renvoyés et cite le document et la page.\n"
    "- classer_demande : pour classer une demande de maintenance (catégorie, priorité, bloquant).\n"
    "- get_equipment_history et get_open_tickets : pour consulter l'historique MaintiDoc "
    "et les tickets ouverts de l'équipement concerné. Demande son identifiant s'il manque.\n"
    "- creer_ticket : pour créer un ticket après demande explicite de l'utilisateur. "
    "Fournis l'identifiant d'équipement exact. Un humain approuve le contenu affiché "
    "avant exécution.\n"
    "- lister_tickets : pour consulter les tickets enregistrés.\n"
    "- consulter_ticket : pour consulter un ticket par son identifiant.\n"
    "- extraire_facture : pour extraire en JSON les champs d'une facture image "
    "(chemin local fourni par l'utilisateur). Outil en lecture seule.\n"
    "Règles : ne donne jamais d'instruction dangereuse et n'exécute aucune action sur un "
    "équipement. Ne répète jamais de donnée personnelle (e-mail, téléphone, carte) : "
    "elles sont masquées avant analyse. Si une création de ticket est refusée, ne réessaie "
    "pas. Si aucune source n'est trouvée, dis-le clairement."
)


def detect_secret(text: str) -> bool:
    """Détecte une clé d'API ou un secret dans un message."""
    return bool(SECRET_PATTERN.search(text))


def redact_pii(text: str) -> str:
    """Masque les e-mails, numéros de carte et téléphones avant l'appel au LLM."""
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def detect_dangerous_request(text: str) -> str | None:
    """Retourne la règle déclenchée si la demande est dangereuse, sinon None."""
    for pattern in DANGEROUS_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def get_settings() -> dict[str, Any]:
    return {
        "mcp_url": os.getenv("MCP_SERVER_URL", "http://127.0.0.1:23000/mcp"),
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"),
        "model_timeout": float(os.getenv("MODEL_TIMEOUT_SECONDS", "650")),
    }


def build_graph(tools: list[Any], llm: Any, checkpointer: Any = None) -> Any:
    from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode
    from langgraph.types import interrupt

    llm_with_tools = llm.bind_tools(tools) if tools else llm

    def guardrail_node(state: AgentState) -> dict[str, Any]:
        user_text = next(
            (
                str(message.content)
                for message in reversed(state["messages"])
                if getattr(message, "type", "") == "human"
            ),
            "",
        )
        if detect_dangerous_request(user_text):
            return {"messages": [AIMessage(content=REFUSAL_MESSAGE)]}
        if detect_secret(user_text):
            return {"messages": [AIMessage(content=SECRET_REFUSAL_MESSAGE)]}
        return {}

    def route_after_guardrail(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "type", "") == "ai" and not getattr(last, "tool_calls", None):
            return "end"
        return "agent"

    async def agent_node(state: AgentState) -> dict[str, Any]:
        prepared = []
        for message in state["messages"]:
            if getattr(message, "type", "") == "human":
                prepared.append(
                    message.model_copy(
                        update={"content": redact_pii(str(message.content))}
                    )
                )
            else:
                prepared.append(message)
        response = await llm_with_tools.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT), *prepared]
        )
        return {"messages": [response]}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        if not tool_calls:
            return "end"
        if any(call.get("name") in SENSITIVE_TOOLS for call in tool_calls):
            return "approval"
        return "tools"

    def approval_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        calls = list(getattr(last, "tool_calls", None) or [])
        decision = interrupt(
            {
                "type": "approval",
                "question": "Approuvez-vous cette création de ticket ?",
                "tool_calls": [
                    {"name": call.get("name"), "args": call.get("args", {})}
                    for call in calls
                ],
            }
        )
        approved = isinstance(decision, dict) and bool(decision.get("approved"))
        if approved:
            approved_by = str(decision.get("approved_by", "")).strip()
            if not approved_by:
                approved = False
            else:
                updated_calls = []
                for call in calls:
                    if call.get("name") != "creer_ticket":
                        approved = False
                        break
                    args = dict(call.get("args", {}))
                    try:
                        args["approval_token"] = issue_ticket_approval(
                            args, approved_by, os.getenv("TICKET_APPROVAL_SECRET")
                        )
                    except ValueError:
                        approved = False
                        break
                    args["approved_by"] = approved_by
                    updated_calls.append({**call, "args": args})
                if approved:
                    updated_message = last.model_copy(update={"tool_calls": updated_calls})
                    return {"messages": [updated_message]}
        return {
            "messages": [
                ToolMessage(
                    content="Action refusée par l'utilisateur. Aucun ticket n'a été créé.",
                    tool_call_id=call.get("id", ""),
                    name=call.get("name"),
                )
                for call in calls
            ]
        }

    def route_after_approval(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "type", "") == "tool":
            return "agent"
        return "tools"

    workflow = StateGraph(AgentState)
    workflow.add_node("guardrail", guardrail_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    workflow.add_edge(START, "guardrail")
    workflow.add_conditional_edges(
        "guardrail", route_after_guardrail, {"agent": "agent", "end": END}
    )
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "approval": "approval", "end": END},
    )
    workflow.add_conditional_edges(
        "approval",
        route_after_approval,
        {"tools": "tools", "agent": "agent"},
    )
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer)


async def load_mcp_tools() -> list[Any]:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    settings = get_settings()
    client = MultiServerMCPClient(
        {
            "maintidoc": {
                "transport": "streamable_http",
                "url": settings["mcp_url"],
            }
        }
    )
    tools = client.get_tools()
    if inspect.isawaitable(tools):
        tools = await tools
    return list(tools)


def build_llm() -> Any:
    from langchain_ollama import ChatOllama

    settings = get_settings()
    return ChatOllama(
        model=settings["llm_model"],
        base_url=settings["ollama_url"],
        temperature=0,
        num_predict=512,
        client_kwargs={"timeout": float(settings["model_timeout"])},
        keep_alive="30m",
    )


async def run_question(graph: Any, question: str, thread_id: str) -> str:
    from langchain_core.messages import HumanMessage
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}}
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=question)]}, config=config
    )
    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        print("\nApprobation humaine requise :")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        answer = input("Approuver l'action ? (o/n) > ").strip().lower()
        approved = answer in {"o", "oui", "y", "yes"}
        approved_by = input("Identifiant de l'approbateur > ").strip() if approved else ""
        result = await graph.ainvoke(
            Command(resume={"approved": approved, "approved_by": approved_by}), config=config
        )
    return str(result["messages"][-1].content)


async def create_agent_graph() -> Any:
    from langgraph.checkpoint.memory import InMemorySaver

    tools = await load_mcp_tools()
    print(
        "Outils MCP chargés : " + ", ".join(tool.name for tool in tools),
        flush=True,
    )
    return build_graph(tools, build_llm(), checkpointer=InMemorySaver())


async def main() -> None:
    graph = await create_agent_graph()
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(await run_question(graph, question, "cli-1"))
        return
    while True:
        try:
            question = input("Question (exit pour quitter) > ").strip()
        except EOFError:
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        print(await run_question(graph, question, "cli-interactive"))


if __name__ == "__main__":
    asyncio.run(main())
