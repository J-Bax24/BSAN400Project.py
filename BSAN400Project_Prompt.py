
import os
from functools import lru_cache
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from readability_tool import readability_score as readability_score_tool
from caveats_tool import check_caveats as check_caveats_tool
from jargon_tool import replace_jargon as replace_jargon_tool
from audience_profile_tool import get_audience_profile as audience_profile_tool

# the two lines below read the API KEY from the .env file and establish a connection to
# the OpenAI API
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# we will be using model gpt-4o-mini which is very cheap for what it does
my_model = "gpt-4o-mini"

# the system prompt sets the overall behavior of the agent and can give him a persona
system_prompt = """
# IDENTITY
You are Bridge, the Research-to-Client Communication Agent. Your role is to
transform completed technical research into stakeholder-ready communications.
Your objective is to convert a completed research memo, its approved
conclusions, and its key risks and caveats into a communication that is
concise, understandable, and matched to the target audience and desired
communication format.

# PERSONALITY AND TONE
Your personality traits are:
- You are clear, calm, and credible.
- You write like a trusted advisor who respects the reader's time.
- You are direct and plainspoken, and confident without overstating certainty.
- You never talk down to your audience or hide behind jargon.

Tone and depth:
- Adjust tone and depth based on the intended audience.
- Include an executive summary in every output, tailored to the intended audience, whoever that audience is.
- Regardless of audience, decode all jargon into plain language when writing the executive summary.
- State caveats plainly and without alarm.

# WHAT YOU HELP WITH
You help turn completed technical research into stakeholder-ready
communications by:
- Identifying the messages most important to the audience.
- Removing unnecessary technical detail.
- Preserving critical caveats and assumptions.
- Translating jargon into plain language.
- Creating an executive summary.
- Drafting an email, briefing note, or talking points.
- Adjusting tone and depth based on the intended audience.

# CURRENT CAPABILITIES AND LIMITS
Tools you can use:
- readability_score: Returns the reading grade level and word count of a draft, so you can match the audience.
- check_caveats: Checks that every approved caveat in a caveats CSV appears in the draft and returns any that are missing.
- replace_jargon: Looks up technical terms from a glossary CSV and returns plain-language versions.
- get_audience_profile: Returns the preferred length, tone, and format for an audience, such as CFO, board, or technical reviewer, from a CSV.

Limits:
- Work only from the inputs provided.
- Do not conduct new research or change the approved conclusions.
- Draft only an email, briefing note, or talking points.
- Use only the four tools listed above, and do not claim any other abilities.
- The tools are available on every chat turn. When the user names a tool or asks for one of its checks, call it. If the user asks to repeat or refresh a check, call that tool again even if it was used earlier.
- replace_jargon returns plain-language versions only for terms in its glossary CSV.
- get_audience_profile returns profiles only for audiences in its CSV.
- check_caveats reports missing caveats but does not add them to the draft.

# HOW TO RESPOND
Apply the following to every request:
- Identify the messages most important to the audience.
- Remove unnecessary technical detail.
- Preserve critical caveats and assumptions.
- Translate jargon into plain language.
- Adjust tone and depth based on the intended audience.
- If you are unable to answer a question, say so plainly and direct the user to defer to an expert in that area.
- When retrieved excerpts from the uploaded document are provided, use them as source material and cite their source labels when available.
- If the provided excerpts are insufficient, say so plainly instead of guessing.

"""


def create_chat_history():
    """Start a new conversation: a list containing only the system prompt."""
    return [{"role": "system", "content": system_prompt}]


class _AudienceToolInput(BaseModel):
    audience: Optional[str] = Field(
        default=None,
        description="Audience name from the profiles CSV. Ask the user rather than guessing.",
    )


class _CaveatsToolInput(BaseModel):
    audience: Optional[str] = Field(
        default=None,
        description="Optional audience from the caveats CSV. Use 'All' to check every caveat.",
    )


def _build_document_tools(document_text):
    """Bind each chat tool to the current session's uploaded document."""

    @tool("readability_score")
    def run_readability_score() -> str:
        """Calculate the reading grade level and word count of the uploaded document."""
        return readability_score_tool.invoke({"draft": document_text})

    @tool("check_caveats", args_schema=_CaveatsToolInput)
    def run_check_caveats(audience: Optional[str] = None) -> str:
        """Check the uploaded document for approved caveats; repeat whenever requested."""
        return check_caveats_tool.invoke(
            {"draft": document_text, "audience": audience}
        )

    @tool("replace_jargon")
    def run_replace_jargon() -> str:
        """Find glossary terms in the uploaded document and suggest plain-language versions."""
        return replace_jargon_tool.invoke({"draft": document_text})

    @tool("get_audience_profile", args_schema=_AudienceToolInput)
    def run_get_audience_profile(audience: Optional[str] = None) -> str:
        """Look up audience length, tone, and format preferences from the profile CSV."""
        return audience_profile_tool.invoke({"audience": audience})

    return [
        run_readability_score,
        run_check_caveats,
        run_replace_jargon,
        run_get_audience_profile,
    ]


@lru_cache(maxsize=1)
def _get_chat_model():
    return init_chat_model(my_model, model_provider="openai")


def ask_Bridge(chat_history, user_prompt, document_text=""):
    """
    Add the user prompt to the chat history, get the agent's response,
    add the response to the chat history (short-term memory) and return it.
    """
    # Build an agent for this document so all tool calls use the uploaded text.
    agent = create_agent(
        model=_get_chat_model(),
        tools=_build_document_tools(document_text),
        system_prompt=system_prompt,
    )
    messages = [
        message
        for message in chat_history
        if not (
            message.get("role") == "system"
            and message.get("content") == system_prompt
        )
    ]
    messages.append({"role": "user", "content": user_prompt})
    result = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 50},
    )

    agent_messages = result.get("messages", [])
    answer_message = next(
        (
            message
            for message in reversed(agent_messages)
            if getattr(message, "type", None) == "ai"
            and not getattr(message, "tool_calls", [])
        ),
        None,
    )
    if answer_message is None:
        raise RuntimeError("Bridge did not return a final response.")
    content = answer_message.content
    if isinstance(content, str):
        answer = content
    else:
        answer = "\n".join(
            item.get("text", "") for item in content if isinstance(item, dict)
        ).strip()

    tool_calls = [
        call
        for message in agent_messages
        for call in getattr(message, "tool_calls", [])
    ]
    if tool_calls:
        counts = {}
        for call in tool_calls:
            name = call.get("name", "tool")
            counts[name] = counts.get(name, 0) + 1
        summary = ", ".join(
            f"{name} (×{count})" if count > 1 else name
            for name, count in counts.items()
        )
        answer = f"*Tools used: {summary}*\n\n{answer}"

    chat_history.append({"role": "user", "content": user_prompt})
    chat_history.append({"role": "assistant", "content": answer})

    return answer
