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

    user_request.py < message                   {"bake": "<the sentence that asks>", "stop": "stop|reopen|", "source": bool}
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
    r"notes?|summar(?:y|ies)|repl(?:y|ies)|answers?|messages?|tables? of results|results?|metrics|measurements?|"
    r"pngs?|jpe?gs?|csvs?|json|usd|usda|files?|folders?|director(?:y|ies)|clipboard|memory|time|space|energy|nothing|"
    r"textures?|light ?maps?)"
)
SCENE = (
    r"(?:it|this|that|these|those|them|everything|all|both|scenes?|edits?|changes?|layout|arrangement|setup|workflow|"
    r"work|progress|placements?|modifications?|adjustments?|updates?|version)"
)
SOURCE_PLACE = r"(?:sources?|scene|workflow|manifest|class|code|repo(?:sitory)?|[\w./-]+\.(?:py|ya?ml))"
PREPOSITION = (
    r"\b(?:in|into|to|onto|as|for|from|of|with|on|at|before|after|when|once|while|so|except|if|only|without|that|which|"
    r"using|under|by|because)\b"
)
FILLER = r"(?: (?:now|please|again|here|too|first|permanently|for good|as well))*"
NEGATION = re.compile(r"\b(?:not|never|no|dont|cannot|without|avoid|neither|nor|skip|cancel)\b|n't\b")
# An instruction that waits for something the user has yet to say or do.
NOT_NOW = re.compile(
    r"\b(?:unless|until|whether)\b|\b(?:if|when|once|whenever|after) (?:i|we)\b|(?<!for )\b(?:later|tomorrow|eventually)\b"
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
    text = text.strip()
    if re.fullmatch(r'"(?:[^"\\]|\\.)*"', text, re.DOTALL):  # `opencode run` puts the prompt in quotes, escaping its own
        text = text[1:-1]
    text = re.sub(r"\\([\"'`\\])", r"\1", text)
    for quote, plain in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'")):
        text = text.replace(quote, plain)
    return re.sub(r"[ \t\r\f\v]+", " ", text.lower().replace("`", "")).strip()


def _split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?;])\s+|\n+", text) if part.strip()]


def sentences(message: str) -> list[str]:
    """The message's sentences. A quoted instruction ('..., then "Bake all changes and stop."') is one of its own; a
    quote that is only mentioned ('If I say "save it" later') instructs nothing."""
    found, start, text = [], 0, _plain(message)
    rest = ""
    for quote in re.finditer(r'"([^"\n]+)"', text):
        before = text[start : quote.start()]
        if re.search(r"(?:^|[.!?:;,\n]|\b(?:then|and|finally|now))\s*(?:[-*]\s*)?$", (rest + before)):
            found += _split(rest + before) + _split(quote[1])
            rest = ""
        else:
            rest += before + "quoted"
        start = quote.end()
    return found + _split(rest + text[start:].replace('"', ""))


def _normal(sentence: str) -> str:
    sentence = re.sub(r"^[\s\-*+.,;:]+", "", sentence)
    sentence = re.sub(r"\b(?:do not|don't) forget to\b", "please", sentence)
    sentence = sentence.replace("go ahead and ", "go ahead ").replace("verify-bake", "verify_bake")
    sentence = re.sub(r"\b(all|both) of (?=the |them|these|those|my )", r"\1 ", sentence)
    return re.sub(r"\bbefore[ -]and[ -]after\b", "both", sentence)


def _clauses(sentence: str) -> list[tuple[str, bool]]:
    """The clauses of a sentence, each with whether a refusal covers it ("Do not move the cube or save it.")."""
    clauses, refused = [], False
    for part in re.split(r"[,;:](?=\s|$)|\s(?=(?:but|then|and|or|nor)\b)|\s-+\s", _normal(sentence)):
        clause = part.strip().rstrip(".!?").strip()
        if not clause:
            continue
        if re.match(r"(?:but|then|just|instead|only)\b", clause):
            refused = False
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
    goes_to = re.findall(
        rf"\b(?:in|into|to|onto|as)\b ((?:(?!{PREPOSITION}|\bcalled\b|\bnamed\b)[\w./'-]+ ?)+)", place
    )
    into_source = any(re.search(rf"(?:^|\s){SOURCE_PLACE}$", where.strip()) for where in goes_to)
    if re.search(rf"\b{ARTIFACT}$", target) or any(
        re.search(rf"\b{ARTIFACT}$", where.strip()) and not re.search(r"\.(?:py|ya?ml)$", where.strip()) for where in goes_to
    ):
        return False
    if not target.strip():
        return not place or into_source
    if verb == "bake" or into_source or re.fullmatch(r" [a-z0-9]+(?:_[a-z0-9]+)+", target):
        return True
    return bool(re.search(rf" {SCENE}$", target))


def _asks_to_save(clause: str) -> bool:
    if NOT_NOW.search(clause):
        return False
    if match := re.match(rf"{LEAD}(bake|save|persist)\b(?![-_'])(.*)$", clause):
        return _names_scene(match[1], match[2])
    match = re.match(r"^(?:\w+ )?(?:i want|i need|i'd like|i would like) (.+?) (?:baked|saved|persisted)\b(.*)$", clause)
    return bool(match) and _names_scene("save", f"{match[1]} {match[2]}")


def _takes_back(clause: str, refused: bool) -> bool:
    """Whether a clause withdraws an earlier request to save."""
    if re.search(
        r"\b(?:scratch that|never ?mind|on second thoughts?|changed my mind|forget (?:it|that|about)|cancel (?:it|that)|"
        r"undo that|unsaved|hold (?:on|off)|take (?:it|that) back)\b|^(?:(?:actually|sorry|hmm|please) )*(?:no|wait|don't|do not)$",
        clause,
    ):
        return True
    if not refused:
        return False
    if re.search(r"(?:n't|\bnot|\bnever) (?:want|need|like)\b.*\b(?:saved|baked|persisted)\b", clause):
        return True
    verb = re.search(r"\b(?:bake|baking|save|saving|persist|persisting)\b(?![-_'])(.*)$", clause)
    return bool(verb) and not re.search(rf"\b{ARTIFACT}\b", verb[1])


def asks_to_save(text: str) -> bool:
    """Whether the text, read to its end, asks to save the scene: a later refusal takes an earlier request back."""
    asked = False
    for sentence in sentences(text):
        if not _instructs(sentence):
            continue
        # "Save the scene. No, leave it live.": second thoughts take it back, unless they ask again
        if KEEPS_FILES.search(sentence) or re.match(r"(?:actually|no|wait|hmm|sorry|correction|on reflection)\b", sentence):
            asked = False
        if KEEPS_FILES.search(sentence):
            continue
        held = bool(NOT_NOW.search(_normal(sentence)))
        for clause, refused in _clauses(sentence):
            if _takes_back(clause, refused):
                asked = False
            elif not refused and not held and _asks_to_save(clause):
                asked = True
    return asked


def _bare(words: str) -> str:
    return re.sub(r"\s+", " ", _plain(words).replace('"', "")).strip(" .,;:!?-*")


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
    if not asks_to_save(message):
        return ""
    asking = [part for part in sentences(message) if asks_to_save(part) and not re.search(r"[$\\]", part)]
    return min(asking, key=len, default="")


SESSION = (
    r"(?:the |this |my |that )?(?:live |isaac |current |managed |running )*"
    r"(?:bridge|session|simulator|simulation|sim|app)(?: session)?"
)
STOP_TAIL = r"(?: (?:now|here|please|again|cleanly))*(?: (?:when|once|after|afterwards|as soon|at the end|without|for)\b.*)?$"
STOPS_SESSION = re.compile(
    rf"{LEAD}(?:(?:stop|exit|quit|close|end|finish|kill|reset|restart|shut ?down) {SESSION}|(?:stop|close|quit|exit) "
    rf"(?:the |this |my )?(?:live )?(?:scene|workflow)|shut {SESSION} down|"
    rf"(?:discard|drop|throw away) (?:everything|(?:all |the |my |these |those |this )*(?:live |unsaved )*(?:edits?|changes?)))"
    + STOP_TAIL
)
# "Stop." names no target: the robot was told to stop just as often ("Walk up to the cart and stop.").
STOPS = re.compile(
    rf"{LEAD}(?:(?:stop|exit|quit)(?: (?:it|all|everything))?|(?:close|end|finish|kill|shut ?down) (?:it|all|everything)|"
    rf"shut it down|start over)" + STOP_TAIL
)
ABOUT_SESSION = re.compile(
    r"\b(?:bak(?:e|ing)|sav(?:e|ing)|persist|unsaved|discard|done|finished|thanks|thank you|that's (?:all|it)|looks|good|"
    r"great|ok|okay|perfect|fine|enough|report|verify)\b"
)
ACTS = re.compile(
    r"\b(?:walk|move|turn|take|go|run|open|close|grip|grasp|pick|place|put|add|lift|raise|lower|reach|bring|rotate|step|"
    r"drive|push|pull|play|start|let|have|make|hold|insert|tilt|shift|scale|remove)\b"
)
TOUCHES_SESSION = re.compile(r"\b(?:stop|stopping|quit|exit|close|closing|shut|kill|end)\b")
KEEPS_OPEN = re.compile(r"\b(?:leave|keep)\b[^.!?\n]*\b(?:running|open|alive|up)\b")
REOPENS = re.compile(
    r"\b(?:re-?open|restart|start (?:it |the \w+ )?again|fresh (?:\w+ )?(?:process|session|simulator))\b"
)


def _follows_session_work(earlier: list[str]) -> bool:
    """Whether a "stop" without a target comes first, or after words about saving or being done."""
    for clause in reversed(earlier):
        if ABOUT_SESSION.search(clause) and not re.search(rf"\b{ARTIFACT}\b", clause):
            return True
        if ACTS.search(clause):
            return False
    return not earlier


def stop_request(message: str) -> str:
    """ "stop" when the user asks to stop the live session, "reopen" when also to open the scene again, or "". """
    asked, reopen, previous = False, False, []
    for sentence in sentences(message):
        if not _instructs(sentence):
            previous = [sentence]
            continue
        held, clauses = bool(NOT_NOW.search(_normal(sentence))), _clauses(sentence)
        if len(clauses) > 1:
            previous = []
        for clause, refused in clauses:
            names = bool(STOPS_SESSION.match(clause))
            stops = names or (bool(STOPS.match(clause)) and _follows_session_work(previous))
            covered = refused and not (stops and re.search(r"\bwithout\b", clause) and not re.match(r"(?:or|nor)\b", clause))
            if covered and TOUCHES_SESSION.search(clause) and not re.search(r"\b(?:skip|cancel)\b", clause):
                return ""  # a wish not to stop outweighs the rest of the message
            if not covered and not held:
                asked, reopen = asked or stops, reopen or bool(REOPENS.search(clause))
            previous.append(clause)
        previous = [clause for clause, _ in clauses]
    if asked and reopen:
        return "reopen"
    return "stop" if asked and not KEEPS_OPEN.search(_plain(message)) else ""


CHANGE = (
    r"(?:add|adjust|change|connect|create|define|delete|edit|fix|give|implement|insert|make|modify|move|patch|put|"
    r"refactor|register|remove|rename|replace|rewrite|set|support|update|use|wire(?: up)?|write|"
    r"(?:continue|keep|start) (?:authoring|writing|implementing|editing))"
)
SOURCE_WORK = (
    r"(?:sources?|source code|code|class|python|manifest|yaml|envcfg|env cfg|tasks?|"
    r"(?:run|rule-based|policy|teleop|replay|demo|control)(?: \w+)? modes?|modes|polic(?:y|ies)|rewards?|observations?|"
    r"objectives?|goals?|terminations?|success (?:conditions?|criteri(?:a|on)|rules?|terms?)|rule-based)"
)
SOURCE_FILE = r"[\w./-]*\w\.(?:py|ya?ml)\b"
# A file or class that is read, not changed: "like the one in g1_cart.py", "from g1_cart.py", "as a reference".
READS_FILE = re.compile(
    r"\bas (?:an? |the |your )?(?:reference|example|guide|template|model|basis)\b|"
    r"\b(?:like|as|than|per|following|match(?:ing|es)?|based on|where)\b.* (?:in|of|from) (?:the )?(?:\S+ )?"
    rf"(?:sources?|code|class|manifest|{SOURCE_FILE})|"
    rf"\b(?:like|as|than|per|following|match(?:ing|es)?|based on) (?:\S+ ){{0,4}}?{SOURCE_FILE}|"
    rf"(?<!\bremove )(?<!\bdelete )\bfrom (?:\S+ ){{0,4}}?{SOURCE_FILE}"
)
TAKES_OUT = re.compile(rf"{LEAD}(?:remove|delete|drop)\b.*\bfrom (?:\S+ ){{0,4}}?{SOURCE_FILE}")
OFFLINE = re.compile(
    r"\boffline\b|\b(?:without|no) (?:a |an |the |any )?live (?:session|simulator|bridge|scene|mode)\b|"
    r"\b(?:do not|don't) (?:use|start|open) (?:a |the |any )?live\b"
)


def asks_for_source_work(message: str) -> bool:
    """Whether the user asks to change the sources other than by a bake: a Task, a run mode, a named file, offline work."""
    if KEEPS_FILES.search(_plain(message)):
        return False
    for sentence in sentences(message):
        if not _instructs(sentence) or NOT_NOW.search(_normal(sentence)):
            continue
        offline = OFFLINE.search(sentence)
        clauses = _clauses(sentence)
        for clause, _ in clauses:
            own_refusal = NEGATION.search(OFFLINE.sub("", clause))
            if own_refusal or re.match(r"(?:or|nor)\b", clause):
                continue
            undo = re.match(rf"{LEAD}(?:undo|revert)\b.*\b(?:bake|save|commit|{SOURCE_WORK}|{SOURCE_FILE})", clause)
            wants = re.match(rf"^(?:\w+ )?i (?:want|need|would like) (?:an? |the ).*\b{SOURCE_WORK}\b", clause)
            if undo or (wants and not re.search(r"\blive\b", clause)):
                return True
            if not re.match(rf"{LEAD}(?:{CHANGE}|work)\b", clause):
                continue
            if offline:
                return True
            if re.match(rf"{LEAD}work\b", clause) or re.search(r"(?<!is )\blive\b", clause):
                continue
            if TAKES_OUT.match(clause):
                return True
            if READS_FILE.search(clause):
                continue
            if re.search(SOURCE_FILE, clause):
                return True
            # What is changed, or what it is changed in, has to be the source work: "move the cart for the reach task" and
            # "use the policy camera" change the cart and the view.
            changed, *places = re.split(rf"(?={PREPOSITION}|\b(?:where|whose|called|named|to)\b)", clause)
            if re.search(rf"\b{SOURCE_WORK}$", changed.strip()) or any(
                re.match(rf"(?:in|into|to|with|as) .*\b{SOURCE_WORK}$", place.strip()) for place in places
            ):
                if not re.match(rf"{LEAD}(?:move|put)\b", clause):
                    return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="What the user's message on standard input allows.")
    parser.add_argument("--words", help="the words quoted to bridge.sh bake")
    args = parser.parse_args()
    message = sys.stdin.read()
    answer = {
        "bake": bake_words(message),
        "stop": stop_request(message),
        "source": asks_for_source_work(message),
    }
    if args.words is not None:
        answer["words"] = bool(answer["bake"]) and asks_to_save(args.words) and own_words(args.words, message)
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
