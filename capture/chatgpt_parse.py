"""Turn one ChatGPT conversation from the official data export into a Chat.

The official data export (capture/chatgpt_export.py) holds each conversation as a `mapping` tree of
message nodes plus a `current_node`. These helpers walk that tree from `current_node` back to the
root (the branch last seen), drop the hidden nodes (system prompts, tool calls, reasoning), and
turn what's left into turns: a turn opens at each user message, and the visible assistant messages
after it are its answer. Nothing here touches the network.

Borrowed from pavel-voronin/chatgpt-sync (MIT License, Copyright (c) 2026 Pavel Voronin): walking a
conversation from `current_node` back to the root, and which nodes are hidden (is_hidden below is a
port of its isHiddenConversationNode). The note format is ours.
"""
from __future__ import annotations

import re

from capture.chatnote import Chat, Turn
from capture.pull import local_date

SOURCE = "chatgpt"

# ChatGPT marks citations and other inline widgets with private-use characters, which get dropped.
_PRIVATE_USE = re.compile("[\ue000-\uf8ff]")
_CITE = re.compile("\ue200(?:cite|navlist|filecite|image_group|entity)\ue202.*?\ue201", re.S)


def current_path(conv: dict) -> list[dict]:
    """Return the nodes from the root to current_node, the branch last seen.

    A conversation with no current_node follows each node's last child down from the first root.
    """
    mapping = conv.get("mapping") or {}
    node, path, seen = mapping.get(conv.get("current_node") or ""), [], set()
    while isinstance(node, dict) and node.get("id") not in seen:
        seen.add(node.get("id"))
        path.append(node)
        node = mapping.get(node.get("parent") or "")
    if path:
        return path[::-1]
    # With no current_node, the walk starts at the first root and takes each node's last child.
    roots = [entry for entry in mapping.values() if not entry.get("parent")]
    node, path = (roots[0] if roots else None), []
    while isinstance(node, dict) and node.get("id") not in seen:
        seen.add(node.get("id"))
        path.append(node)
        kids = node.get("children") or []
        node = mapping.get(kids[-1]) if kids else None
    return path


def is_hidden(node: dict) -> bool:
    """Say whether ChatGPT's own page hides this node, like a tool call or a system message.

    It's a port of isHiddenConversationNode from pavel-voronin/chatgpt-sync (see the module
    docstring).
    """
    message = node.get("message") or {}
    role = (message.get("author") or {}).get("role") or ""
    name = (message.get("author") or {}).get("name") or ""
    recipient = message.get("recipient") or ""
    ctype = (message.get("content") or {}).get("content_type") or ""
    meta = message.get("metadata") or {}
    if meta.get("is_visually_hidden_from_conversation"):
        return True
    if recipient == "api_tool.call_tool" or recipient in ("canmore.create_textdoc",
                                                          "canmore.update_textdoc"):
        return True
    if role == "tool" and name in ("api_tool.call_tool", "canmore.create_textdoc",
                                   "canmore.update_textdoc"):
        return True
    if role in ("system", "user_editable_context"):
        return True
    if ctype in ("thoughts", "reasoning_recap", "model_editable_context", "code"):
        return True
    return False


def part_text(part) -> str:
    """Return one content part as text, with an image or a file as a placeholder line."""
    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        return ""
    kind = part.get("content_type") or ""
    if kind == "image_asset_pointer":
        return "[image]"
    if kind == "file_asset_pointer" or part.get("file_name"):
        return f"[file: {part.get('file_name') or 'file'}]"
    if isinstance(part.get("text"), str):
        return part["text"]
    return ""


def message_text(message: dict) -> str:
    """Return a message's text without ChatGPT's citation marks, plus a line for each attachment.

    An attachment whose name the text already holds gets no extra line.
    """
    content = message.get("content") or {}
    parts = content.get("parts")
    if isinstance(parts, list):
        text = "\n\n".join(piece for piece in (part_text(part) for part in parts)
                           if piece and piece.strip())
    else:
        text = content.get("text") or ""
    text = _CITE.sub("", text)
    text = _PRIVATE_USE.sub("", text)
    for attachment in (message.get("metadata") or {}).get("attachments") or []:
        if attachment.get("name") and attachment["name"] not in text:
            text = f"{text}\n\n[file: {attachment['name']}]".strip()
    return text.strip()


def message_sources(message: dict) -> list[dict]:
    """Return the web pages a message cites, each once, as {url, title}."""
    sources, seen = [], set()
    for ref in (message.get("metadata") or {}).get("content_references") or []:
        items = (ref.get("items") or []) + ([ref] if ref.get("url") else [])
        for item in items:
            url = item.get("url")
            if url and url.startswith("http") and url not in seen:
                seen.add(url)
                sources.append({"url": url, "title": item.get("title") or ""})
    return sources


def turns_from_conversation(conv: dict) -> tuple[list[Turn], str]:
    """Return the conversation's turns and the model that answered last.

    A turn opens at each user message, and the visible assistant messages after it are its answer.
    """
    turns: list[Turn] = []
    model = "unknown"
    for node in current_path(conv):
        message = node.get("message")
        if not message or is_hidden(node):
            continue
        role = (message.get("author") or {}).get("role")
        text = message_text(message)
        if role == "user":
            turns.append(Turn(prompt=text, answer="", date=local_date(message.get("create_time"))))
        # Tool output, like search results and code output, stays in the raw JSON only.
        elif role == "assistant":
            if not turns:
                turns.append(Turn(prompt="", answer="",
                                  date=local_date(message.get("create_time"))))
            turn = turns[-1]
            turn.answer = f"{turn.answer}\n\n{text}".strip() if text else turn.answer
            turn.sources += [source for source in message_sources(message)
                             if source not in turn.sources]
            model = (message.get("metadata") or {}).get("model_slug") or model
    return turns, model


def chat_from_conversation(chat_id: str, conv: dict, today: str,
                           capture_method: str = "chatgpt-export",
                           archived: bool = False) -> Chat:
    """Return the Chat for one conversation, falling back to today for any date it lacks.

    The title falls back to the first prompt's first line, then to the chat id.
    """
    turns, model = turns_from_conversation(conv)
    first = next((turn.prompt.split("\n")[0] for turn in turns if turn.prompt), "")
    return Chat(source=SOURCE, chat_id=chat_id, url=f"https://chatgpt.com/c/{chat_id}",
                title=(conv.get("title") or first or chat_id).strip()[:200],
                created=local_date(conv.get("create_time")) or today,
                updated=local_date(conv.get("update_time")) or today,
                turns=turns, capture=capture_method, model=model,
                archived=bool(archived or conv.get("is_archived")))
