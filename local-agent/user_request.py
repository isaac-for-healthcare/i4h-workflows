#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user's message of this turn allows the Local Agent to do to work that cannot be brought back.

Three steps need the user's own instruction: saving live edits into the sources (NVBug 7083316), stopping a session
that holds unsaved edits (NVBug 7184853) and writing a scene's sources directly. bridge.sh and the OpenCode plugin both
ask this one reader, so they cannot disagree.

It recognizes instructions and nothing else: a clause that starts with the verb and names the scene, its edits, its
session or its source work. Whatever it does not recognize allows nothing: a question, a remark, a robot told to stop, a
screenshot to save. The agent then reports the live result, and the user can say "Save the scene." or "Stop the
bridge.". Live editing and reading never ask.

    user_request.py < message  {"bake": "<the sentence that asks>", "stop": "stop|reopen|", "source": bool,
                                "stay": whether the user asks to leave the live session running,
                                "only_stop": whether it asks for nothing but the stop, and a save before it}
    user_request.py --words "<words>" < message  adds "words": whether they are the user's own and ask for a bake
"""

from __future__ import annotations

import argparse
import json
import re
import sys

# What may stand before the verb of an instruction.
LEAD = (
    r"^(?:(?:and|then|but|so|please|now|just|also|finally|first|next|instead|ok|okay|yes|great|good|perfect|thanks|"
    r"afterwards|after that|at the end|go ahead|let'?s|you (?:can|may|should)|(?:can|could|would|will) you|"
    r"(?:i want|i'd like|i would like|i need)(?: you)? to|make sure (?:to|you)|be sure to|remember to) )*"
)
ARTIFACT = (
    r"(?:screen ?shots?|shots?|images?|pictures?|pics?|photos?|captures?|videos?|clips?|gifs?|recordings?|logs?|"
    r"outputs?|reports?|frames?|renders?|views?|episodes?|datasets?|demos?|demonstrations?|checkpoints?|trajector(?:y|ies)|"
    r"notes?|summary|summaries|repl(?:y|ies)|answers?|messages?|tables? of results|results?|metrics|measurements?|"
    r"pngs?|jpe?gs?|csvs?|json|usd|usda|files?|folders?|director(?:y|ies)|clipboard|memory|time|space|energy|nothing|"
    r"textures?|light ?maps?|references?|examples?|templates?|backups?|cop(?:y|ies))"
)
SCENE = (
    r"(?:it|this|that|these|those|them|everything|all|both|scenes?|edits?|changes?|layout|arrangement|setup|workflow|"
    r"work|progress|placements?|modifications?|adjustments?|updates?|version)"
)
SOURCE_FILE = r"[\w./-]*\w\.(?:py|ya?ml)\b"
SOURCE_PLACE = r"(?:sources?|scene|workflow|manifest|class|code|repo(?:sitory)?|[\w./-]+\.(?:py|ya?ml))"
PREPOSITION = (
    r"\b(?:in|into|to|onto|as|for|from|of|with|on|at|before|after|when|once|while|so|except|if|only|without|that|which|"
    r"using|under|by|because)\b"
)
FILLER = r"(?: (?:now|please|again|here|too|first|instead|permanently|for good|as well))*"
# "Wait for the bake to finish. Then stop.", "wait for the checks to pass": a wait for the machine is an order of steps,
# not a decision the user keeps.
WAITS_FOR_WORK = re.compile(
    r"\bwait (?:for|until|till) (?:(?!\b(?:i|we|me|us|my|our|you)\b)[^.,;:!?])*?"
    r"\b(?:done|finish\w*|complete\w*|saved|baked|pass(?:es|ed)?|succeeds?|settles?|stabili[sz]es?)\b"
)
NEGATION = re.compile(r"\b(?:not|never|no|dont|cannot|without|avoid|neither|nor|skip|cancel)\b|n't\b")
# An instruction that waits for something the user has yet to say or do.
NOT_NOW = re.compile(
    r"\b(?:unless|until|whether)\b|\b(?:if|when|once|whenever|after|as soon as) (?:i|we)\b|"
    r"(?<!for )\b(?:later|tomorrow|eventually)\b|"
    r"\bmy (?:go[- ]?ahead|ok|okay|approval|permission|confirmation|signal|word)\b|"
    r"\bwait (?:for|until|till)\b|\blet me (?!know\b)|\blet's (?:try|test|check|see|keep|wait|look)\b"
)
# "Tell me how to move the robot and save the scene." asks for words, up to a "then".
EXPLAINS = re.compile(
    r"\bhow (?:to|do|does|can|could|would|should|you|i|we)\b|"
    r"\bsteps (?:to|for)\b|\bwalk (?:me|us) through\b|"
    r"\b(?:explain|describe|teach|(?:show|tell|remind) (?:me|us) (?:how|what|why|where|when|which|whether|about))\b"
)
SEQUENCE = re.compile(
    r"\bhow to\b|\bsteps\b|\bthrough\b"
)  # "... how to save it, then stop": the "then" is explained too
# "Never mind.", "Actually, don't.", "Cancel that.": the user takes back what was asked before, whatever it was.
WITHDRAWS = re.compile(
    r"\b(?:scratch that|never ?mind|on second thoughts?|changed my mind|undo that|hold (?:on|off)|"
    r"(?:leave|keep|stays?|remains?)\b.*\bunsaved|"
    r"keep (?:it|them|these|(?:the |my |all )+(?:changes?|edits?)) (?:live|as is|as (?:it is|they are))|"
    r"(?:forget|cancel|ignore|disregard|skip) (?:it|that|this|about|(?:that |the |my )?(?:last|previous|earlier)\b|"
    r"(?:the |that |my )?(?:stop|bake|save|edit|change|request)$)|"
    r"take (?:it|that) back|leave (?:it|them|everything|the \w+) (?:live|as is|as it is)|"
    r"(?:don't|do not|not) (?:please )?(?:do|\w+) (?:it|that|this|them)(?: yet| now| please)*$)|"
    r"^(?:(?:actually|sorry|hmm|please|but) )*(?:no|wait|don't|do not|not yet)$"
)
FIRST = re.compile(r"\blet me\b|\blet's\b|\bwait\b")  # "Save it. Let me check the camera first."
SECOND_THOUGHTS = re.compile(
    r"(?:actually|wait|hmm|sorry|correction|on reflection)\b|no(?:[,.!;]|$| (?:wait|don't|leave|keep)\b)"
)
POLITE = re.compile(r"^(?:please )?(?:can|could|would|will) you\b(?!.*\bor\b)")
KEEPS_FILES = re.compile(
    r"\blive[- ]only\b|\b(?:only|just) live\b|"
    r"\b(?:not|never|don't|without) (?:chang|edit|modify|touch|writ)\w* (?:any |the |any of the )?"
    r"(?:files?|sources?|source files?|code|anything|to disk)\b|"
    r"\b(?:leave|keep) (?:the |this |that |my |all )*(?:scene |source )?(?:files?|sources?|code) "
    r"(?:unchanged|untouched|alone|as (?:it|they) (?:is|are))\b|"
    r"\bnothing\b[^.!?\n]*\b(?:written|saved|baked|changed on disk)\b"
)


def _plain(text: str) -> str:
    """The text in lower case with plain quotes, without those OpenCode puts around a prompt (WF-AI-023)."""
    for quote, plain in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'")):
        text = text.replace(quote, plain)
    text = text.strip()
    # `opencode run` puts the prompt in quotes, escaping its own
    if re.fullmatch(r'"(?:[^"\\]|\\.)*"', text, re.DOTALL):
        text = text[1:-1]
    text = re.sub(r"\\([\"'`\\])", r"\1", text)
    return re.sub(r"[ \t\r\f\v]+", " ", text.lower().replace("`", "")).strip()


def _split(text: str) -> list[str]:
    text = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "- ", text)  # "1." ends no sentence
    return [part.strip() for part in re.split(r"(?<=[.!?;])\s+|\n+", text) if part.strip()]


QUOTE = r'"([^"\n]+)"'
REFUSES_LIST = re.compile(
    r"\b(?:not|never|avoid|without|skip|ignore|omit|cancel|postpone|hold off|hold back|leave out)\b[^,;]*:$|"
    r"n't\b[^,;]*:$"
)
# The user keeps a decision: "Only if I approve.", "Ask for my approval.", "Check with me first." Which of the message's
# instructions it covers is not guessed: such a message allows none, and the user can say "Save the scene." next.
DECIDES = re.compile(
    r"\b(?:if|when|once|whenever|after|unless|until|till|as soon as) (?:i|we)\b(?:'\w+)?"
    r"(?! (?:press|push|click|type|hold|open|run|start|launch|replay|reopen|re-open|load|drive|teleop\w*)\b)"
    r"(?<!when i(?= \w+ed ))(?<!when we(?= \w+ed ))|"
    r"\bmy (?:go[- ]?ahead|ok|okay|approval|permission|confirmation|consent|signal|sign[- ]?off|word|reply|"
    r"answer|response|feedback|review|decision)\b|"
    r"\b(?:ask|check with|confirm with|consult) (?:me|us)\b|\b(?:wait|hold on|hold off) (?:for|on) (?:me|us)\b"
)
DECIDED = re.compile(  # "Do not wait for my approval.", "You have my ok.", but not "wait until you have my ok"
    r"\b(?:do not|don't|no need to|not) (?:have to |need to )?"
    r"(?:wait for|need|ask for|require|ask|check with|confirm with) (?:my \w+|me|us)\b(?: first)?|"
    r"(?<!not )(?<!until )(?<!till )(?<!if )(?<!once )(?<!when )(?<!after )(?<!unless )"
    r"\b(?:you (?:already )?have|i give you) my \w+(?: \w+)?\b"
)
NEW_LINE = "\x02"  # before a sentence that starts a line


def _by_line(text: str) -> list[str]:
    """The sentences, marked where a line starts; an indented one without a list mark goes on."""
    return [
        part if at or re.match(r"\s+(?![-*]\s|\d+[.)]\s)", line) else NEW_LINE + part
        for line in re.split(r"\n+", text)
        for at, part in enumerate(_split(line))
    ]


def _outside_lists(found: list[str]) -> list[str]:
    """The sentences without their list marks and without the lists that are refused, explained or wait: "Do not:",
    "Explain how to:", "Once the checks pass:"."""
    listing, out = False, []
    for sentence in found:
        starts, sentence = sentence.startswith(NEW_LINE), sentence.lstrip(NEW_LINE)
        item = bool(re.match(r"[-*]\s", sentence))
        sentence = re.sub(r"^[-*]\s+", "", sentence)
        listing = listing and (item or not starts)
        if listing:
            continue
        listing = sentence.endswith(":") and any(rule.search(sentence) for rule in (NOT_NOW, REFUSES_LIST, EXPLAINS))
        out.append(sentence)
    return out


def sentences(message: str) -> list[str]:
    """The message's sentences. A quoted instruction ('..., then "Bake all changes and stop."') is one of its own; any
    other quote ('The guide says: "Save it."') is a mention, kept as "quoted0": it instructs nothing."""
    found, start, text, rest = [], 0, _plain(message), ""
    for at, quote in enumerate(re.finditer(QUOTE, text)):
        before = text[start : quote.start()]
        said = (_split(rest + before) or [""])[-1]
        explained = re.search(r"\bhow\b|\bsteps (?:to|for)\b|\bthrough\b", said)  # 'Tell me how to move it, then "..."'
        if not explained and re.search(
            r"(?:^|[.!?;,\n]\s*(?:[-*]\s*)?|\band )(?:then|finally)[:,]?\s*$", rest + before
        ):
            found += _by_line(rest + before) + _split(quote[1])
            rest = ""
        else:
            rest += f"{before}quoted{at}" + ("." if explained and quote[1].endswith((".", "!")) else "")
        start = quote.end()
    return _outside_lists(found + _by_line(rest + text[start:].replace('"', "")))


def _normal(sentence: str) -> str:
    sentence = re.sub(r"^[\s\-*+.,;:]+", "", sentence)
    sentence = re.sub(r"\b(?:do not|don't) forget to\b", "please", sentence)
    sentence = sentence.replace("go ahead and ", "go ahead ").replace("verify-bake", "verify_bake")
    sentence = re.sub(r"\b(all|both) of (?=the |them|these|those|my )", r"\1 ", sentence)
    sentence = re.sub(r" without (?:asking|checking with) (?:me|us)\b(?: again| first)?", "", sentence)
    sentence = WAITS_FOR_WORK.sub("then", sentence)
    return re.sub(r"\bbefore[ -]and[ -]after\b", "both", sentence)


def _clauses(sentence: str) -> list[tuple[str, bool]]:
    """The clauses of a sentence that instruct, each with whether a refusal covers it ("Do not move or save it.")."""
    clauses, refused, explained, joined, sequence = [], False, False, False, False
    for part in re.split(r"[,;:](?=\s|$)|\s(?=(?:but|then|and|or|nor)\b)|\s-+\s", _normal(sentence)):
        clause = part.strip().rstrip(".!?").strip()
        if not clause:
            continue
        if re.match(r"(?:but|then|just|instead|only)\b", clause):
            refused, explained = False, explained and (joined or sequence)
        joined = clause == "and"
        explained = explained or bool(EXPLAINS.search(clause))
        sequence = sequence or bool(EXPLAINS.search(clause) and SEQUENCE.search(clause))
        if explained:
            continue
        here = bool(NEGATION.search(clause))
        clauses.append((clause, refused or here))
        # "Skip the bake and stop." refuses only what it names
        refused = refused or (here and not re.match(rf"{LEAD}(?:skip|cancel|avoid)\b", clause))
    return clauses


def _instructs(sentence: str) -> bool:
    return not sentence.endswith("?") or bool(POLITE.match(_normal(sentence)))


def _names_scene(verb: str, words: str) -> bool:
    """Whether what follows bake, save or persist is the scene or its edits, and goes into the sources."""
    words = re.sub(r"\s+", " ", f" {words}").rstrip()
    if re.search(r" (?:before|after) (?!(?:\w+ing|the|a|an|any|each|every|i|we|you|it)\b)", words):
        return False  # "this before screenshot"
    split = re.search(PREPOSITION, words)
    target, place = (words[: split.start()], words[split.start() :]) if split else (words, "")
    target = re.sub(rf"{FILLER}$", "", target.rstrip())
    goes_to = re.findall(rf"\b(?:in|into|to|onto|as)\b ((?:(?!{PREPOSITION}|\bcalled\b|\bnamed\b)[\w./'-]+ ?)+)", place)
    into_source = any(re.search(rf"(?:^|\s){SOURCE_PLACE}$", where.strip()) for where in goes_to)
    if re.search(rf"\b{ARTIFACT}$", target) or any(
        re.search(rf"\b(?:{ARTIFACT}|quoted\d+)\b", where) and not re.search(r"\.(?:py|ya?ml)$", where.strip())
        for where in goes_to
    ):
        return False
    if not target.strip():
        return not place or into_source
    into_scene = into_source and not re.search(SOURCE_FILE, place)  # not "joint angles to poses.yaml"
    if verb == "bake" or into_scene or re.fullmatch(r" [a-z0-9]+(?:_[a-z0-9]+)+", target):
        return True
    return bool(re.search(rf" {SCENE}$", target))


def _asks_to_save(clause: str) -> bool:
    if NOT_NOW.search(clause):
        return False
    if match := re.match(rf"{LEAD}(bake|save|persist)\b(?![-_'])(.*)$", clause):
        return _names_scene(match[1], match[2])
    match = re.match(
        r"^(?:\w+ )?(?:i want|i need|i'd like|i would like) (.+?) (?:baked|saved|persisted)\b(.*)$", clause
    )
    return bool(match) and _names_scene("save", f"{match[1]} {match[2]}")


def _takes_back(clause: str, refused: bool) -> bool:
    """Whether a clause withdraws an earlier request to save."""
    if not refused:
        return False
    if re.search(r"(?:n't|\bnot|\bnever) (?:want|need|like)\b.*\b(?:saved|baked|persisted)\b", clause):
        return True
    verb = re.search(r"\b(?:bake|baking|save|saving|persist|persisting)\b(?![-_'])(.*)$", clause)
    return bool(verb) and not re.search(rf"\b{ARTIFACT}\b", verb[1])


def _user_decides(message: str) -> bool:
    return bool(DECIDES.search(DECIDED.sub(" ", _plain(message))))


def _asking(text: str) -> list[str]:
    """The sentences that ask to save the scene and still stand at the end of the text."""
    asking: list[str] = []
    for sentence in sentences(text):
        if not _instructs(sentence):
            continue
        # "Save the scene. No, leave it live.": second thoughts take it back, unless they ask again
        if KEEPS_FILES.search(sentence) or SECOND_THOUGHTS.match(_normal(sentence)):
            asking = []
        if KEEPS_FILES.search(sentence):
            continue
        held, asked = bool(NOT_NOW.search(_normal(sentence))), False
        if held and FIRST.search(sentence):
            asking = []
        for clause, refused in _clauses(sentence):
            if WITHDRAWS.search(clause) or _takes_back(clause, refused):
                asking, asked = [], False
            elif not refused and not held and _asks_to_save(clause):
                asked = True
        if asked:
            asking.append(sentence)
    return asking


def asks_to_save(text: str) -> bool:
    """Whether the text, read to its end, asks to save the scene."""
    return bool(_asking(text))


def _bare(words: str) -> str:
    words = re.sub(r"(?m)^\s*\d+[.)]\s+", "", _plain(words))
    return re.sub(r"\s+", " ", words.replace('"', "")).strip(" .,;:!?-*")


def own_words(words: str, message: str) -> bool:
    """Whether the words are one or more whole sentences of the message, or an instruction it quotes."""
    wanted, parts = _bare(words), sentences(message)
    whole = _split(_plain(message).replace('"', ""))
    return bool(wanted) and any(
        _bare(" ".join(listed[first:last])) == wanted and not (listed[last - 1].endswith("?") and "?" not in words)
        for listed in (parts, whole)
        for first in range(len(listed))
        for last in range(first + 1, len(listed) + 1)
    )


def bake_words(message: str) -> str:
    """The shortest sentence of the message that asks for the bake, or "" when the message does not ask for one."""
    if _user_decides(message):
        return ""
    quotes = re.findall(QUOTE, _plain(message))
    asking = [re.sub(r"\bquoted(\d+)\b", lambda at: quotes[int(at[1])], part) for part in _asking(message)]
    return min((part for part in asking if not re.search(r"[$\\]", part)), key=len, default="")


def allows_words(words: str, message: str) -> bool:
    """Whether the words quoted to bridge.sh are the user's own and hold a request to save that still stands."""
    if _user_decides(message):
        return False
    quotes = re.findall(QUOTE, _plain(message))
    standing = [re.sub(r"\bquoted(\d+)\b", lambda at: quotes[int(at[1])], part) for part in _asking(message)]
    return own_words(words, message) and any(_bare(part) in _bare(words) for part in standing)


SESSION = (
    r"(?:the |this |my |that )?(?:live |isaac |current |managed |running )*"
    r"(?:bridge|session|simulator|simulation|sim|app)(?: session)?"
)
STOP_TAIL = (
    r"(?: (?:now|here|please|again|cleanly))*(?: (?:when|once|after|afterwards|as soon|at the end|without|for)\b.*)?$"
)
STOPS_SESSION = re.compile(
    rf"{LEAD}(?:(?:stop|exit|quit|close|end|finish|kill|reset|restart|shut ?down) {SESSION}|(?:stop|close|quit|exit) "
    rf"(?:the |this |my )?(?:live )?(?:scene|workflow)|shut {SESSION} down|"
    rf"(?:discard|drop|throw away) "
    rf"(?:everything|(?:all |the |my |these |those |this )*(?:live |unsaved )*(?:edits?|changes?)))" + STOP_TAIL
)
# "Stop." names no target: the robot was told to stop just as often ("Walk up to the cart and stop.").
STOPS = re.compile(
    rf"{LEAD}(?:(?:stop|exit|quit)(?: (?:it|all|everything))?|"
    rf"(?:close|end|finish|kill|shut ?down) (?:it|all|everything)|"
    rf"shut it down|start over)(?: (?:now|here|please))*"
    r"(?: without (?:saving|baking)\b.*|"
    r" (?:once|after|when) (?:that's|it's|this is|the (?:bake|save|checks?|export))\b.*)?$"
)
ABOUT_SESSION = re.compile(
    r"\b(?:bake|baking|save|saving|persist|unsaved|discard|"
    r"done|finished|thanks|thank you|that's (?:all|it)|looks|good|"
    r"great|ok|okay|perfect|fine|enough|report|verify)\b"
)
SAVES = re.compile(rf"{LEAD}(?:bake|save|persist|discard|verify|report)\b")
ACTS = re.compile(
    r"\b(?:walk|move|turn|take|go|run|open|close|grip|grasp|pick|place|put|add|lift|raise|lower|reach|bring|rotate|step|"
    r"drive|push|pull|play|start|let|have|make|hold|insert|tilt|shift|scale|remove)\b"
)
TOUCHES_SESSION = re.compile(r"\b(?:stop|stopping|quit|exit|close|closing|shut|kill|end)\b")
KEEPS_OPEN = re.compile(r"\b(?:leave|keep)\b[^.!?\n]*\b(?:running|open|alive|up)\b")
REOPENS = re.compile(
    r"\b(?:re-?open|restart|start (?:it |the \w+ )?again|fresh (?:\w+ )?(?:process|session|simulator))\b"
)


SAVE_VERB = re.compile(rf"{LEAD}(?:bake|save|persist)\b(?![-_'])(?!.*\b{ARTIFACT}\b)")


def _follows_session_work(earlier: list[str]) -> bool:
    """Whether a "stop" without a target comes first, or after words about saving or being done."""
    for clause in reversed(earlier):
        about = bool(ABOUT_SESSION.search(clause)) and not re.search(rf"\b{ARTIFACT}\b", clause)
        if about and SAVES.match(clause):
            return True
        if ACTS.search(clause):
            return False  # "Okay move the robot forward and stop."
        if about:
            return True
    return not earlier


def _save_lost(message: str) -> bool:
    """Whether the message has an instruction to save that does not stand: it waits, or was not understood, or was taken
    back. A stop would lose what it is to save, so it takes a message of its own."""
    return not _asking(message) and any(
        not refused and SAVE_VERB.match(clause)
        for sentence in sentences(message)
        if _instructs(sentence)
        for clause, refused in _clauses(sentence)
    )


def stop_request(message: str) -> str:
    """ "stop" when the user asks to stop the live session, "reopen" when also to open the scene again, or ""."""
    return "" if _user_decides(message) or _save_lost(message) else _stops(message)


def _stops(message: str) -> str:
    asked, reopen, previous = False, False, []
    for sentence in sentences(message):
        if not _instructs(sentence):
            previous = [sentence]
            continue
        held, clauses = bool(NOT_NOW.search(_normal(sentence))), _clauses(sentence)
        if SECOND_THOUGHTS.match(_normal(sentence)):
            asked = reopen = False
        if held and FIRST.search(sentence):
            asked = reopen = False
        for clause, refused in clauses:
            if WITHDRAWS.search(clause):
                asked = reopen = False
                continue
            names = bool(STOPS_SESSION.match(clause))
            stops = names or (bool(STOPS.match(clause)) and _follows_session_work(previous))
            covered = refused and not (
                stops and re.search(r"\bwithout\b", clause) and not re.match(r"(?:or|nor)\b", clause)
            )
            if covered and TOUCHES_SESSION.search(clause) and not re.search(r"\b(?:skip|cancel)\b", clause):
                return ""  # a wish not to stop outweighs the rest of the message
            if not covered and not held:
                asked, reopen = asked or stops, reopen or bool(REOPENS.search(clause))
            previous.append(clause)
        previous = [clause for clause, _ in clauses]
    if asked and reopen:
        return "reopen"
    return "stop" if asked and not KEEPS_OPEN.search(_plain(message)) else ""


def only_stops(message: str) -> bool:
    """Whether the message asks for nothing but the stop, and a save before it: no work that needs the scene open."""
    if stop_request(message) != "stop":
        return False
    clauses = [clause for sentence in sentences(message) if _instructs(sentence) for clause, _ in _clauses(sentence)]
    return all(
        STOPS_SESSION.match(clause)
        or STOPS.match(clause)
        or SAVES.match(clause)
        or (ABOUT_SESSION.search(clause) and not ACTS.search(clause))
        for clause in clauses
    )


STAYS = re.compile(
    rf"{LEAD}(?:leave|keep) (?:{SESSION}|(?:the |this |my )?(?:live )?scene) (?:running|open|alive|up)\b|"
    rf"\b(?:do not|don't|never) (?:stop|close|quit|exit|end|kill|shut ?down) {SESSION}\b"
)


def leaves_running(message: str) -> bool:
    """Whether the user asks to leave the live session running, with nothing in the message that asks for a stop."""
    if stop_request(message):
        return False
    stays = False
    for sentence in sentences(message):
        if not _instructs(sentence):
            continue
        if SECOND_THOUGHTS.match(_normal(sentence)):
            stays = False
        for clause, refused in _clauses(sentence):
            if STAYS.search(clause) and not (refused and re.search(r"\b(?:leave|keep)\b", clause)):
                stays = True
    return stays


CHANGE = (
    r"(?:add|adjust|change|connect|create|define|delete|edit|fix|give(?! (?:me|us)\b)|implement|insert|make|modify|"
    r"move|patch|put|"
    r"refactor|register|remove|rename|replace|rewrite|set|support|update|wire(?: up)?|write|"
    r"(?:continue|keep|start) (?:authoring|writing|implementing|editing))"
)
SOURCE_WORK = (
    r"(?:sources?|source code|code|class|python|manifest|yaml|envcfg|env cfg|tasks?|"
    r"(?:run|rule-based|policy|teleop|replay|demo|control)(?: \w+)? modes?|modes|polic(?:y|ies)|rewards?|observations?|"
    r"objectives?|goals?|terminations?|success (?:conditions?|criteri(?:a|on)|rules?|terms?)|rule-based)"
)
# A file or class that is read, not changed: "like the one in g1_cart.py", "from g1_cart.py", "as a reference".
READS_FILE = re.compile(
    r"\b(?:specified|described|defined|declared|shown|listed|given|found|used|set|stored|written|see|is|are|was) in\b|"
    r"\bas (?:an? |the |your )?(?:reference|example|guide|template|model|basis)\b|"
    r"\b(?:like|as|than|per|following|match(?:ing|es)?|based on|where)\b.* (?:in|of|from) (?:the )?(?:\S+ )?"
    rf"(?:sources?|code|class|manifest|{SOURCE_FILE})|"
    rf"\b(?:like|as|than|per|following|match(?:ing|es)?|based on) (?:\S+ ){{0,4}}?{SOURCE_FILE}|"
    rf"(?<!\bremove )(?<!\bdelete )\bfrom (?:\S+ ){{0,4}}?{SOURCE_FILE}"
)
TAKES_OUT = re.compile(
    rf"{LEAD}(?:remove|delete|drop)\b(?:(?!\b(?:that|which)\b).)*\bfrom (?:\S+ ){{0,4}}?{SOURCE_FILE}"
)
OFFLINE = re.compile(
    r"(?<!is )(?<!are )(?<!was )\boffline\b|"
    r"\b(?:without|no) (?:a |an |the |any )?live (?:session|simulator|bridge|scene|mode)\b|"
    r"\b(?:do not|don't) (?:use|start|open) (?:a |the |any )?live\b"
)


PREVIEW = re.compile(r"\b(?:for|in) (?:this|the|a) preview\b|\btemporar(?:y|ily)\b|\bjust for now\b")
WANTS_SOURCE = re.compile(
    r"^(?!.*\b(?:explained|described|listed|shown|summari[sz]ed|printed)\b)(?:\w+ )?i (?:want|need|would like) "
    rf"(?:an? |the )(?:(?!(?:of|list|summary|for|in|to|with)\b)[\w.-]+ ){{0,5}}?"
    rf"{SOURCE_WORK}(?= (?:for|in|that|with)\b|$)"
)


def _changes_source(clause: str, offline: bool) -> bool:
    """Whether a clause that no refusal covers asks to change the sources."""
    if re.match(rf"{LEAD}(?:undo|revert)\b.*\b(?:bake|save|commit|{SOURCE_WORK}|{SOURCE_FILE})", clause):
        return True
    if WANTS_SOURCE.match(clause) and not re.search(r"\blive\b", clause):
        return True
    if re.match(rf"{LEAD}use \w+task in {SOURCE_FILE}", clause):
        return True  # wiring a Task class: "Use ClinicWalkTask in clinic_walk.py."
    if not re.match(rf"{LEAD}(?:{CHANGE}|work)\b", clause):
        return False
    if offline:
        return True
    if re.match(rf"{LEAD}work\b", clause) or re.search(r"(?<!is )\blive\b", clause):
        return False
    if TAKES_OUT.match(clause):
        return True
    if READS_FILE.search(clause):
        return False
    if re.search(SOURCE_FILE, clause):
        return True
    # What is changed, or what it is changed in, has to be the source work: "move the cart for the reach task" changes
    # the cart.
    changed, *places = re.split(rf"(?={PREPOSITION}|\b(?:where|whose|called|named|to)\b)", clause)
    of_source = re.search(rf"\b{SOURCE_WORK}$", changed.strip()) or any(
        re.match(rf"(?:in|into|to|with|as) .*\b{SOURCE_WORK}$", place.strip()) for place in places
    )
    return bool(of_source) and not re.match(rf"{LEAD}(?:move|put)\b", clause)


def asks_for_source_work(message: str) -> bool:
    """Whether the user asks to change the sources other than by a bake: a Task, a mode, a named file, offline work."""
    if KEEPS_FILES.search(_plain(message)) or _user_decides(message):
        return False
    asked = False
    for sentence in sentences(message):
        if not _instructs(sentence):
            continue
        if SECOND_THOUGHTS.match(_normal(sentence)):
            asked = False
        held = bool(NOT_NOW.search(_normal(sentence)) or PREVIEW.search(sentence))
        if held and FIRST.search(sentence):
            asked = False
        offline = bool(OFFLINE.search(sentence))
        for clause, refused in _clauses(OFFLINE.sub("", sentence)):  # "without a live session" refuses no change
            if WITHDRAWS.search(clause) or (refused and re.search(rf"\b(?:{SOURCE_WORK}|{SOURCE_FILE})", clause)):
                asked = False
            elif not refused and not held and _changes_source(clause, offline):
                asked = True
    return asked


def main() -> int:
    parser = argparse.ArgumentParser(description="What the user's message on standard input allows.")
    parser.add_argument("--words", help="the words quoted to bridge.sh bake")
    args = parser.parse_args()
    message = sys.stdin.read()
    answer = {
        "bake": bake_words(message),
        "stop": stop_request(message),
        "source": asks_for_source_work(message),
        "stay": leaves_running(message),
        "only_stop": only_stops(message),
    }
    if args.words is not None:
        answer["words"] = allows_words(args.words, message)
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
