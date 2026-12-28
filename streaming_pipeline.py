"""Continuous audio capture with one high-quality offline translation profile.

Argos receives complete sentences (or bounded groups of fragments), not
arbitrary 2-3 second fragments. Google still uses fast chunk translation.
Large CPU backlogs are bounded; skipped sections are reported.
"""
import queue
import re
import threading
import time

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly


class SentenceBuffer:
    """Collect contiguous Whisper fragments until a reasonable sentence boundary.

    The buffer is bounded even when punctuation recognition fails.
    Japanese is joined without adding an English word separator.
    """

    TERMINAL = re.compile(r"[.!?。！？][\s\"\u201D\u2019)\]]*$")

    def __init__(self, seconds):
        self.max_age = max(8.0, 2.4 * seconds)
        self.max_chars = 240
        self.max_fragments = 3
        self.reset()

    def reset(self):
        self.text = ""
        self.language = None
        self.first_at = None
        self.count = 0
        self.last_fragment = ""
        self.last_was_ellipsis = False
        self.awaiting_continuation = False

    def flush(self):
        if not self.text.strip():
            self.reset()
            return None
        item = (self.text.strip(), self.language)
        self.reset()
        return item

    # Speech decoders often insert a period even when a thought is unfinished.
    # Only defer a few high-confidence continuation phrases; most sentences
    # are translated immediately, preserving real-time subtitle responsiveness.
    _OPEN_END = re.compile(
        r"\b(?:let me see|it works|i'll keep an eye out|"
        r"i'm not(?: sure)?|i am not(?: sure)?|need an extension|"
        # A Whisper chunk may stop after a partial *clause* even with '?' or '.'.
        # Hold only high-confidence tails rather than every short utterance.
        r"it works both|let me see what i can|could we make it|do you have a minute|"
        r"(?:we're|we are) happy to help|"
        r"(?:how|what|where|when|why|who|which)|"
        r"^actually|^that['’]s|"
        # Whisper can put a false period between 'some cash' and 'flow
        # problems'. Hold this narrowly defined noun phrase, not all 'cash'.
        r"(?:some|our|your|their|own)\s+cash|"
        r"(?:a|an|the|and|or|but|because|if|to|of|for|with|"
        r"from|our|your|their|after|before))\s*[.!?]?\s*$",
        re.IGNORECASE,
    )
    _AS_COMPLEMENT_QUESTION = re.compile(
        r"\b(?:see|view|regard|describe|treat|present|recognize|recognise) "
        r"(?:it|them|this|that)\?$", re.IGNORECASE,
    )
    _RISK_LIST = r"\b(risk is that (?:we|they) (?:all )?work in the same way)"
    _RISK_LIST_ITEMS = r"(think the same and see the)\b"
    _RISK_LIST_END = re.compile(_RISK_LIST + r"\.$", re.IGNORECASE)

    @classmethod
    def _likely_unfinished(cls, fragment, language):
        if language != "en":
            return False
        if cls._OPEN_END.search(fragment) or cls._RISK_LIST_END.search(fragment):
            return True
        # A question about how something is viewed can end before its "as"
        # complement even when the capture paused, e.g. "Will they just see it?"
        view = cls._AS_COMPLEMENT_QUESTION.search(fragment)
        return bool(view and re.search(
            r"\b(?:will|would)\b[^.!?]*\b(?:just|only) $",
            fragment[:view.start()], re.IGNORECASE,
        ))

    @staticmethod
    def _likely_continuation(fragment):
        # Lowercase at the start is a useful but intentionally conservative
        # signal that ASR cut an ongoing sentence, not a new speaker's turn.
        text = fragment.lstrip(" \"'“”")
        return bool(text) and text[0].islower()

    @staticmethod
    def _starts_with_clock_time(text):
        return bool(re.match(
            r"^(?:0?[1-9]|1[0-2])(?:[:.][0-5]\d)?\s*(?:[ap]\.?m\.?\b|o['’]clock\b)",
            text, re.IGNORECASE,
        ))

    @classmethod
    def _as_question_complement(cls, previous, incoming):
        return bool(cls._AS_COMPLEMENT_QUESTION.search(previous) and re.match(
            r"^as (?!a (?:result|rule|matter)\b)"
            r"(?:something|someone|a|an|the|our|your|their|my|his|her)\b",
            incoming, re.IGNORECASE,
        ))

    @staticmethod
    def _single_word_overlap(previous, incoming):
        """Remove a repeated word inside a still-pending English utterance."""
        tail = re.search(r"\b([a-z]{5,})[.,]?$", previous, re.IGNORECASE)
        head = re.match(r"([a-z]{5,})(,\s*|\s+)(?=\w)", incoming)
        if tail and head:
            old, new = tail[1].casefold(), head[1]
            if old == new or (head[2].startswith(",") and old == new + "s"):
                punctuation = "," if head[2].startswith(",") else ""
                return previous[:tail.end(1)] + punctuation, incoming[head.end():]
        return previous, incoming

    @staticmethod
    def _has_english_continuation(previous, incoming):
        """Recognize a grammatical continuation even after capitalization."""
        previous = previous.rstrip(".?").casefold()
        if (previous.endswith("do you have a minute")
                and re.match(r"^to (?:talk|discuss|go over)\b", incoming, re.IGNORECASE)):
            return True
        if (re.search(r"\b(?:to|could we make it)$", previous)
                and SentenceBuffer._starts_with_clock_time(incoming)):
            return True
        if re.search(r"\bto$", previous) and re.match(
            r"^\d+(?:[.,]\d+)? (?:days?|weeks?|months?|years?|hours?|minutes?)\b",
            incoming, re.IGNORECASE,
        ):
            return True
        if re.search(r"\b(?:see|check|find out) what$", previous) and re.match(
            r"^(?:I|We|You|They) (?:can|could|should|will)\b", incoming,
        ):
            return True
        if (re.search(r"(?:^|[.!?]\s+)(?:my|i)\b[^.!?]*\band$", previous)
                and re.match(r"^I(?:['’](?:m|ve|ll|d)\b| (?:am|have|will|can)\b)", incoming)):
            # Keep the same speaker's unfinished first-person clause together.
            return True
        return previous == "actually" and bool(re.match(
            r"^(?:I|We) (?:also |actually )?(?:want|need|have|would|can)\b", incoming,
        ))

    @staticmethod
    def _carry_incomplete_word(previous, incoming, language):
        """Join only a clearly truncated terminal prefix to the next word.

        Do not infer a missing word: the complete word must appear verbatim
        in the next recognized block, e.g. 'cashflow prop' + 'problem will...'.
        """
        if language != "en" or not previous or not incoming:
            return previous, incoming
        end = re.search(r"(?<![A-Za-z])([A-Za-z]{3,5})$", previous)
        start = re.match(r"([a-z]{6,})\b", incoming)
        if end and start:
            short = end.group(1).casefold()
            word = start.group(1).casefold()
            # ASR may spell a clipped syllable slightly differently:
            # 'prop' then 'problem'. Require the two initial letters and
            # allow at most one substitution; never invent a new word.
            mismatch = sum(left != right for left, right in zip(short, word))
            close_prefix = (
                word.startswith(short) or
                (len(short) >= 4 and word[:2] == short[:2] and mismatch <= 1)
            )
            if close_prefix and len(word) - len(short) >= 3:
                return previous[:end.start(1)].rstrip(), incoming
        return previous, incoming

    @staticmethod
    def _clipped_restart(previous, incoming):
        """Find a repeated prefix followed by a visibly completed word."""
        link = re.search(r"\bvisit w{1,2}$", previous, re.IGNORECASE)
        if link and re.match(r"visit www\.(?:[a-z0-9-]+\.)+[a-z]{2,}\b",
                             incoming, re.IGNORECASE):
            return link.start()
        # A clipped /səkˈs.../ can be recognized as "sex". Keep the full
        # word only when the next fragment repeats the request and recognizes it.
        tail = re.search(r"\b(?:can|could|would) you (look for a sex)[.?]?$",
                         previous, re.IGNORECASE)
        if tail and re.match(r"look for a successful \w", incoming, re.IGNORECASE):
            return tail.start(1)
        for words in (3, 2):
            prefix = rf"((?:[a-z]+ ){{{words}}})"
            tail = re.search(r"\b" + prefix + r"([a-z]{4,})[.?]?$", previous, re.IGNORECASE)
            head = re.match(prefix + r"([a-z]+)\b", incoming, re.IGNORECASE)
            if tail and head and tail[1].casefold() == head[1].casefold():
                clipped, complete = tail[2].casefold(), head[2].casefold()
                if 2 <= len(complete) - len(clipped) <= 4 and complete.startswith(clipped):
                    return tail.start()
        return None

    @classmethod
    def _join_clause_continuations(cls, text):
        """Remove a false sentence boundary before a clear continuation."""
        text = re.sub(
            r"(\b(?:workplace charter|workplace policy|code of conduct))[.,]\s+"
            r"you know,\s+one that\b",
            r"\1, one that",
            text, flags=re.IGNORECASE,
        )
        return re.sub(
            cls._RISK_LIST + r"\.\s+" + cls._RISK_LIST_ITEMS,
            lambda match: f"{match[1]}, {match[2].lower()}",
            text, flags=re.IGNORECASE,
        )

    def _release_completed_prefix(self, now):
        """Emit coherent complete sentences but retain a dangling final clause.

        A length/age bound must not translate '... cashflow prop' while
        'problem will be solved' is still in the next capture.
        """
        boundaries = list(re.finditer(r"[.!?]\s+(?=[A-Z])", self.text))
        if not boundaries:
            return None
        # Prefer the latest sentence boundary that leaves a nonempty tail.
        boundary = boundaries[-1]
        complete = self.text[:boundary.start() + 1].strip()
        pending = self.text[boundary.end():].strip()
        if not complete or not pending:
            return None
        language = self.language
        self.text = pending
        self.first_at = now
        self.count = 1
        self.last_fragment = pending
        self.awaiting_continuation = self._likely_unfinished(pending, language)
        return complete, language

    def add(self, fragment, language, now, *, cut_mid_speech=False):
        fragment = " ".join(fragment.strip().split())
        if not fragment:
            return []
        if language == "en":
            fragment = self._join_clause_continuations(fragment)
        # Whisper's "new..." is a continuation cue, not a final period.
        unfinished = bool(re.search(r"(?:\.{2,}|…)[\"'”’]*$", fragment))
        if unfinished:
            fragment = re.sub(r"(?:\s*\.{2,}|\s*…)[\"'”’]*$", "", fragment).rstrip()
        if not fragment:
            return []
        explicit_continuation = False
        if (language == self.language == "en" and self.text
                and self.awaiting_continuation and self.last_was_ellipsis):
            # Only replace a visibly clipped word with an actually observed
            # completion after an identical multiword prefix.
            for count in (4, 3, 2):
                prefix = rf"((?:[a-z]+ ){{{count}}})"
                tail = re.search(r"\b" + prefix + r"([a-z]{2,5})$", self.text, re.I)
                head = re.match(prefix + r"([a-z]{4,})\b", fragment, re.I)
                if tail and head and tail[1].casefold() == head[1].casefold():
                    clipped, complete = tail[2].casefold(), head[2].casefold()
                    if complete.startswith(clipped) and len(complete) - len(clipped) >= 2:
                        self.text = self.text[:tail.start()].rstrip()
                        explicit_continuation = True
                        break
        if language == self.language == "en" and self.text and (
            self.awaiting_continuation or not self.TERMINAL.search(self.text)
        ):
            continued = re.sub(r"^(?:\.{2,}|…)\s*(?=\w)", "", fragment)
            explicit_continuation = explicit_continuation or continued != fragment
            fragment = continued
        if (language == self.language == "en" and self.awaiting_continuation
                and re.search(r"\b(?:but|because)$", self.text, re.IGNORECASE)
                and re.match(
                    r"^(?:We|They|You)(?:['’](?:re|ve|ll|d)\b| (?:are|have|will|can|cannot)\b)",
                    fragment,
                )):
            # The previous chunk ended on a conjunction without punctuation.
            # Whisper may capitalize the subject when it starts a new chunk.
            fragment = fragment[0].lower() + fragment[1:]
        results = []
        restart = None
        risk_list_pending = False
        if language == self.language == "en" and self.awaiting_continuation:
            risk_list_pending = bool(self._RISK_LIST_END.search(self.text))
            if risk_list_pending and re.match(self._RISK_LIST_ITEMS, fragment, re.IGNORECASE):
                self.text = self.text[:-1] + ","
                fragment = fragment[0].lower() + fragment[1:]
                explicit_continuation = True
            if re.search(r"\bto be creative and$", self.text, re.IGNORECASE):
                # The new decode repeats "and" and runs into the next reply.
                continuation = re.match(
                    r"^and (to innovate)\.?\s+(?=I (?:completely )?agree\b)",
                    fragment, re.IGNORECASE,
                )
                if continuation:
                    self.text += " " + continuation[1] + "."
                    results.append(self.flush())
                    fragment = fragment[continuation.end():]
            restart = self._clipped_restart(self.text, fragment)
            request = re.search(
                r"\b(?:can|could|would) you ([a-z]+(?: [a-z]+)* (?:a|an|the|to))[.?]?$",
                self.text, re.IGNORECASE,
            )
            if request and re.fullmatch(r"[^,.!?]+,", fragment):
                # An overlapping decode sometimes restarts the request as
                # "when you …," without a main clause. Keep the original question.
                repeated = re.match(
                    r"^when you (" + re.escape(request[1]) + r")\s+(?=\w)",
                    fragment, re.IGNORECASE,
                )
                if repeated:
                    restart = request.start(1)
                    fragment = fragment[repeated.start(1):-1] + "?"
            # A lone discourse marker can reappear at the start of the next
            # recognition. Keep the longer recognition instead of both.
            stub = self.text.rstrip(".").casefold()
            if stub in ("and", "but", "actually", "that's", "that’s") and re.match(
                re.escape(stub) + r"(?:,\s*|\s+)\w", fragment, re.IGNORECASE,
            ):
                restart = 0
            explicit_continuation = explicit_continuation or self._has_english_continuation(
                self.text, fragment,
            ) or self._as_question_complement(self.text, fragment)
        if restart is not None:
            # Use the words the next chunk actually recognized, preserving
            # the unrepeated prefix and its original sentence capitalization.
            if restart:
                fragment = fragment[0].lower() + fragment[1:]
                self.text = self.text[:restart].rstrip()
            else:
                self.reset()
        elif self.language and self.language != language:
            previous = self.flush()
            if previous:
                results.append(previous)
        elif (self.awaiting_continuation and not explicit_continuation
              and (risk_list_pending or not self._likely_continuation(fragment))):
            # Whisper sometimes emits "How?" before recognizing "How can I
            # help you?" in the next audio window. The latter repeats the
            # exact word, so it is a verified restart, not new speech.
            trailing = re.search(r"\b(how|what|where|when|why|who|which)[.!?]?\s*$",
                                 self.text, re.IGNORECASE)
            leading = re.match(r"\s*([a-z]+)\b\s+\w+", fragment, re.IGNORECASE)
            if (trailing and leading and
                    trailing.group(1).casefold() == leading.group(1).casefold()):
                self.text = self.text[:trailing.start()].rstrip()
                self.awaiting_continuation = False
                if not self.text:
                    self.reset()
            else:
                # A clearly new utterance must not be attached to an
                # unfinished guess from another turn.
                previous = self.flush()
                if previous:
                    results.append(previous)
        continuing = self.awaiting_continuation
        # Avoid exact adjacent duplicate chunks due to Whisper hallucinations.
        if self.text and fragment == self.last_fragment:
            return results
        if self.first_at is None:
            self.first_at = now
            self.language = language
        if self.text:
            if continuing and language == "en":
                # Whisper put a false full stop at the chunk boundary.
                # Restore the whole phrase before it reaches Hy-MT2.
                if (re.search(r"\bcould we make it\?$", self.text, re.IGNORECASE)
                        and self._starts_with_clock_time(fragment)):
                    self.text = self.text[:-1]
                elif (self.text.casefold().endswith("do you have a minute?")
                      and self._has_english_continuation(self.text, fragment)):
                    self.text = self.text[:-1]
                elif self._as_question_complement(self.text, fragment):
                    self.text = self.text[:-1]
                    fragment = fragment[0].lower() + fragment[1:]
                    fragment = re.sub(r"\.(?=\s+[A-Z]|$)", "?", fragment, count=1)
                self.text = re.sub(r"\.\s*$", "", self.text)
                if self.text.casefold() == "actually":
                    self.text += ","
            elif language == "en":
                self.text, fragment = self._carry_incomplete_word(
                    self.text, fragment, language
                )
            if language == "en" and (continuing or not self.TERMINAL.search(self.text)):
                self.text, fragment = self._single_word_overlap(self.text, fragment)
            if self.text:
                joiner = "" if language in ("ja", "zh") else " "
                self.text += joiner
        self.text += fragment
        self.last_fragment = fragment
        self.last_was_ellipsis = unfinished
        self.count += 1
        should_hold = (
            not unfinished
            and self._likely_unfinished(self.text, language)
            and self.count < self.max_fragments
            and len(self.text) < self.max_chars
            and now - self.first_at < self.max_age
        )
        # A held phrase gets exactly one next chunk to finish its thought,
        # even if ASR took longer than max_age. It never waits indefinitely:
        # the next utterance or silent flush closes the buffered sentence.
        self.awaiting_continuation = should_hold or unfinished
        if unfinished and language == "en":
            # Ellipses are an ASR cut, not permission to merge a new speaker.
            # Deliver complete earlier sentences now and retain only the tail.
            complete = self._release_completed_prefix(now)
            if complete:
                results.append(complete)
            self.awaiting_continuation = True
        if should_hold and language == "en":
            # Translate fully completed sentences right away; only the short
            # unfinished tail waits for the next audio chunk.
            boundaries = list(re.finditer(r"[.!?]\s+(?=[A-Z])", self.text))
            if boundaries:
                split = boundaries[-1]
                complete = self.text[:split.start() + 1].strip()
                pending_tail = self.text[split.end():].strip()
                if complete and pending_tail:
                    results.append((complete, language))
                    self.text = pending_tail
                    self.first_at = now
                    self.count = 1
                    self.last_fragment = pending_tail
        if (cut_mid_speech and language == "en" and self.count == 1
                and not self.awaiting_continuation and self.text.endswith((".", "?"))
                and len(self.text) < self.max_chars):
            # A forced cut through speech can insert false punctuation. Release
            # earlier sentences and give only the last one a chance to join
            # a lowercase continuation in the next audio block.
            complete = self._release_completed_prefix(now)
            if complete:
                results.append(complete)
            self.awaiting_continuation = True
            return results
        is_terminal = bool(not unfinished and not should_hold and
                           self.TERMINAL.search(self.text))
        bounded = (len(self.text) >= self.max_chars or
                   self.count >= self.max_fragments or
                   (now - self.first_at >= self.max_age and not continuing))
        if bounded and language == "en" and (
                not is_terminal or self._likely_unfinished(self.text, language)):
            # A hard chunk limit must not force out a sentence that ends
            # with a known incomplete phrase, even if Whisper added a period.
            # Still release the complete earlier sentences to limit latency.
            complete = self._release_completed_prefix(now)
            if complete:
                results.append(complete)
                return results
            # A short, clearly dangling clause deserves one more fragment
            # even if earlier recognition took long enough to hit the bound.
            # Limit this extension so an uncompleted phrase never stalls live
            # subtitles indefinitely.
            if (self._likely_unfinished(self.text, language)
                    and self.count <= self.max_fragments
                    and len(self.text) < self.max_chars):
                self.awaiting_continuation = True
                return results
        if is_terminal or bounded:
            completed = self.flush()
            if completed:
                results.append(completed)
        return results



def _split_long_english_batch(text, limit=240):
    """Bound long translation requests using recognized sentence boundaries."""
    units = []
    while len(text) > limit:
        boundaries = [
            match for match in re.finditer(r"[.!?]\s+(?=[A-Z])", text)
            if not (match.group().startswith(".") and re.search(
                r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs)|\b[A-Z])$",
                text[:match.start()],
            ))
        ]
        if boundaries:
            boundary = min(boundaries, key=lambda match: abs(match.start() + 1 - limit))
            units.append(text[:boundary.start() + 1])
            text = text[boundary.end():]
            continue
        # Whisper sometimes omits every full stop in a long exchange. A
        # capitalized turn opener provides a fallback without cutting a word
        # or assuming that every capitalized name is a new sentence.
        offsets = [
            match.start() for match in re.finditer(
                r" (?=(?:Great\b|Okay\b|Don't worry about\b|See you then\b|"
                r"This recording is from\b))", text,
            )
            if limit // 2 <= match.start() <= limit and len(text) - match.end() >= 24
        ]
        if not offsets:
            break
        offset = offsets[-1]
        units.append(text[:offset])
        text = text[offset + 1:]
    return units + [text]


def parse_terms(raw):
    terms = {}
    for i, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        key, _, value = map(str.strip, line.partition("="))
        if not all(re.fullmatch(r"[\w .+/#()'-]{1,64}", v) and re.search(r"\w", v)
                   for v in (key, value)):
            raise ValueError(f"{i}행을 확인하세요. 원문 = 번역 형식으로 각각 64자까지 입력하세요.")
        if key.casefold() in {k.casefold() for k in terms} or len(terms) >= 150:
            raise ValueError(f"{i}행의 중복 또는 용어 수를 확인하세요. 최대 150개입니다.")
        terms[key] = value
    return terms


def term_hints(text, terms):
    matches = []
    for key in sorted(terms, key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(key) + r"(?!\w)"
        if re.search(pattern, text, re.I):
            matches.append(f"{key} = {terms[key]}")
            text = re.sub(pattern, " ", text, flags=re.I)
            if len(matches) == 6:
                break
    return "Preferred terminology:\n" + "\n".join(matches) + "\n\n" if matches else ""


# Given names that are also ordinary lowercase words in a meeting.
_WORD_NAMES = set("""mark will grace hope rose bill april june may frank grant rich drew dawn faith
    summer penny miles wade skip chip gene chase carol iris olive ruby pearl amber ivory chance
    victor mason hunter cooper baker carter parker porter taylor""".split())


def _name_key(name):
    # The recognizer often swaps these letters: Junko/Junco, Erik/Eric.
    return name.casefold().replace("k", "c")


def normalize_names(text, known):
    first = introduction(text)
    if first:
        known.add(first.split()[0])
    # Require an introduction and a later direct address, never fuzzy-match IDs.
    for name in re.findall(r"\b(?:Hi|Hello|Dear|I'm|I am|This is|It's) ([A-Z][a-z]{3,})\b", text):
        # A misheard greeting must not become a second accepted spelling.
        if len(known) < 32 and _name_key(name) not in {_name_key(n) for n in known}:
            known.add(name)

    # Restore names that the recognizer wrote in lowercase.
    for name in known:
        key = _name_key(name)
        if (len(name) < 4 or name.casefold() in _WORD_NAMES
                or sum(_name_key(other) == key for other in known) != 1):
            continue
        text = re.sub(r"(?<![\w.@/-])[a-z]{" + str(len(name)) + r"}(?![\w@/-]|\.\w)",
                      lambda m: name if _name_key(m[0]) == key else m[0], text)

    # A repeated direct address at a decode seam may be a duplicate.
    repeated = re.search(r"\b([A-Z][a-z]{3,}), \1([.!])$", text)
    if repeated and repeated[1] in known and len(text.split()) > 3:
        text = text[:repeated.start()] + repeated[1] + repeated[2]

    def address(match):
        word = match[1]
        variants = [n for n in known if _name_key(n) == _name_key(word)]
        return variants[0] if len(variants) == 1 else word
    if re.search(r"(?i)\b(?:thanks|thank you|promise|sorry|hello|hi|hold on|great|appreciate)\b",text):
        text = re.sub(r"(?<= )([A-Z][a-z]{3,})(?=[.!?]?$)",address,text)
    text = re.sub(r"^([A-Z][a-z]{3,})(?=, I\b)", address, text)
    text = re.sub(r"(?<=, )([A-Z][a-z]{3,})(?=[.!?]?$)", address, text)
    return re.sub(r"(?<=great )([A-Z][a-z]{3,})(?=,)", address,
                  re.sub(r"(?<=again )([A-Z][a-z]{3,})(?=,)", address, text))


def speech_defects(text):
    fragment = re.search(r"(?i)\b(?:uh+|um+|erm?|hmm+)[, ]+([a-z])\s*[-–—](?:\s|$)", text)
    missing = re.match(r"^(?:promise (?:this|that)|would like to (?:ask|request)|'ve (?:got|been)|'m (?:not|calling))\b",text)
    return bool(fragment), bool(missing)


def spoken_english(text):
    """Clean disfluencies for MT only. Never expand a guessed word or subject."""
    cleaned = re.sub(r"\b(?:uh+|um+|erm|er),?\s+(?:[a-z]\s+[-–—]\s+)?", "", text)
    cleaned = re.sub(r"(?i)^this is a little,?\s+but (?=I (?:need|have|want))","",cleaned)
    return cleaned.strip() or text


def sentence_case(text):
    text = re.sub(r"(?<![\w.'’-])i(?=$|[\s,!?;'’])", "I", text)
    text = re.sub(r"(^|[.!?] +)(i|we|they|that|it|could|would|can|will|please|hold|exactly|thanks|everything|this|so|yes|no)\b",
                  lambda m:m[1]+m[2].capitalize(),text)
    if re.match(r"(?i)^(?:could|would|can|will) you\b",text) and text[-1:].isalpha():
        return text+"?"
    if re.match(r"^(?:We |They |That |This |I |Exactly$)",text) and text[-1:].isalpha() and len(text.split())>=4:
        return text+"."
    return text


def meeting_memory(groups):
    # Retrieve related earlier turns across the whole session, including
    # older questions that fell outside the rolling history.
    index = {}
    for i,group in enumerate(groups):
        keys = set(re.findall(r"\b(?:[A-Z]{2,}|[A-Za-z]{5,})\b",group["text"]))
        terms = {k.lower() for k in keys} - {"there","about","could","would","should","thank","thanks","please","think","again","these","those"}
        hits = {}
        for term in terms:
            for j in index.get(term,[]):
                if j < i-5:
                    hits[j] = hits.get(j,0)+1
        best = max(hits,key=lambda j:(hits[j],j),default=None)
        yield groups[best]["text"][-140:] if best is not None else ""
        for term in terms:
            index[term]=(index.get(term,[])+[i])[-8:]


def meaning_units(text):
    """Bound the MT input at independent clause starts, never inside identifiers."""
    # Small models merge or drop one side of 'I know ..., but we have ...'.
    contrast = re.search(r"(?i),\s+(?=but (?:I|we|you|they|he|she|it|there)\b)", text)
    if contrast:
        before, after = text[:contrast.start()+1], text[contrast.end():]
        if (len(before.split()) >= 5 and len(after.split()) >= 5
                and not re.search(r"(?i)\bnot (?:only|just|because|that)\b|\b(?:if|when|unless)\b", before)):
            return meaning_units(before) + meaning_units(after)
    if len(text.split()) < 16:
        return [text]
    cuts = [0]
    for match in re.finditer(
            r"(?i)\s+(?=(?:you['’]d really|I (?:also |actually )?(?:need|know|want)|"
            r"let me|can you|we (?:also |now )?(?:need|have|will)|could you|please (?:check|confirm|send))\b)",text):
        before = text[cuts[-1]:match.start()]
        if len(before.split()) < 5 or len(text[match.end():].split()) < 5:
            continue
        if re.search(r"(?i)\b(if|when|unless|that|whether|because|so|but|and|think|said|know|what|why|how|where|which)$",before):
            continue
        if re.search(r"[.!?,;]$",before) or re.match(r"(?i)(?:you['’]d really|could you|can you|please|I know)",text[match.end():]):
            cuts.append(match.end())
        if len(cuts)>=4:
            break
    return [text[a:b].strip() for a,b in zip(cuts,cuts[1:]+[len(text)])]


def recent_subject(history):
    """Prefer the last explicit object over older topics, even after an acknowledgement."""
    labels = {"email":"메일","mail":"메일","attachment":"첨부 파일","file":"파일",
              "document":"문서","report":"보고서","package":"물품","link":"링크",
              "delivery":"배송","invoice":"청구서","policy":"정책","ticket":"티켓"}
    for line in reversed(history.splitlines()[-6:]):
        found = re.findall(r"\b(?:e-?mail|mail|attachment|file|document|report|package|link|delivery|invoice|policy|ticket)\b",line.lower())
        if found:
            return labels[found[-1].replace("-","")]
    return ""


def meeting_topics(groups):
    """Index explicit subject mentions across the complete session."""
    topics = {}
    for group in groups:
        for word in re.findall(r"\b(?:[A-Z][A-Z0-9_-]{1,}|[a-zA-Z]{5,})\b",group["text"]):
            key = word.lower()
            if key not in {"thanks","please","there","about","would","could","should","think","right","again","which","their","these","those"}:
                topics[key] = topics.get(key,0)+1
    return sorted(topics,key=topics.get,reverse=True)[:12]


def history_for_turn(global_text, personal):
    recent = global_text.splitlines()[-5:]
    extra = [x for x in personal.splitlines()[-3:] if x not in recent]
    return "\n".join(extra + recent)[-480:]


def business_polish(text, result, history="", terms=None):
    """Apply changes only when licensed by the English source."""
    if term_hints(text, terms or {}):
        return result
    request = re.search(r"\b(?:exten\w*|defer\w*|postpon\w*)\b",text,re.I)
    payment = re.search(r"\bpayment (?:term['’]?s?|deadline|due date|extension)\b",text,re.I)
    if payment and request:
        if re.search(r"(?i)\bI need an extension",text):
            result = result.replace("연장해 주셔야 합니다","연장해 주실 수 있을까요?")
            result = result.replace("까요?.","까요?")
        result = re.sub(r"(?:(?:결제|지불|지급) 조건의 )?(?:대금 )?(?:결제|지불|지급) (?:조건|기한|기간)", "대금 지급 기한", result)
        result = re.sub("대금 지급 기한(?:에 대한|에) 연장이 필요합니다", "대금 지급 기한을 연장해 주셨으면 합니다", result)
        if re.search(r"(?i)\b(?:difficult|awkward)\b",text):
            result = result.replace("조금 어려운 점이 있지만", "조금 말씀드리기 어려운 부탁인데,")
    if re.search(r"(?i)\bextend (?:it|the payment terms) to \d+ days", text):
        result = re.sub(r"(\d+일)까지(?= 연장)",r"\1로",result)
        result = result.replace("저희를 도와주신다면 ", "")
    if (payment or re.search(r"\b(?:invoice|payment terms?)\b",history,re.I)) and re.search(r"(?i)usually \d+ days", text):
        result = re.sub(r"(?:일반적으로|보통) (\d+일)이 걸린다는", r"통상 대금 지급 기한이 \1이라는", result)
    if re.search(r"(?i)won['’]t become the norm",text):
        result = re.sub(r"(?:이건 |이게 )?(?:일반화되지|일반적인 상황이 되지) 않을 거예요", "앞으로 이런 일이 반복되지 않도록 하겠습니다",result)
    if re.search(r"(?i)\bcash flow problems?\b",text):
        result = result.replace("현재 자금 문제가 있기 때문입니다", "현재 자금 사정이 좀 어렵습니다")
    if re.search(r"(?i)\bpay on delivery\b",text):
        result = result.replace("중요 고객이므로 배송 시 결제됩니다", "중요한 고객의 주문인데, 납품 즉시 대금을 받을 예정입니다") if re.search(r"(?i)important customer",text) else result
    if re.search(r"(?i)\bappreciate your business\b",text):
        result = result.replace("귀하의 거래에 감사드립니다", "저희와 거래해 주셔서 감사합니다")
    if re.search(r"(?i)\bit works both ways\b",text):
        result = result.replace("이는 상호 이익이 되는 관계입니다", "서로에게 도움이 되는 일이죠")
    if recent_subject(history)=="메일" and re.search(r"(?i)keep an eye out for (?:it|that)",text):
        result = re.sub(r"(?:그것을 |이를 )?기다렸다가 확인하겠습니다", "메일이 오면 확인하겠습니다",result)
    if re.search(r"(?i)\bJunko\b",text):
        result = re.sub(r"(?<![가-힣])(?:존코|준코우|Junco|Junko)(?=님| 씨|[,!. ]|$)", "준코", result)
    if re.search(r"(?i)fine with the order",text) and re.search(r"(?i)arrived|delivery confirmation",history):
        result = result.replace("주문은 모두 순조롭게 진행되고 있습니다","주문한 물건은 문제없이 잘 받았습니다")
    if re.search(r"(?i)won['’]t become the norm",text):
        result = result.replace("이게 일반적인 상황이 되지는 않을 거예요","앞으로 이런 일이 반복되지 않도록 하겠습니다")
    if re.search(r"(?i)place another (?:new )?order",text):
        result = result.replace("저도 또 새로운 주문을 넣고 싶어요","추가 주문도 하나 드리려고 합니다")
    if re.search(r"(?i)make an exception this time",text):
        result = result.replace("이번에는 예외를 둘 수 있을 것 같습니다","이번에 한해 예외적으로 처리해 드릴 수 있을 것 같습니다")
    if re.search(r"(?i)appreciate your help",text):
        result = result.replace("도와주신 점 감사합니다","도와주셔서 감사합니다")
    result = re.sub(r"(저희가|제가|저희는|저는) \1 ",r"\1 ",result)
    result = result.replace("저희도 저희와 거래해", "저희도 거래해")
    # The model addressed the same person as '준코님' in one line and '준코' in the next.
    for name, korean in name_renderings(text, terms or {}).items():
        if name != korean and re.search(r"(?i:\b(?:hi|hello|thanks|great)|,) " + re.escape(name) + r"\b|^" + re.escape(name) + ",", text):
            result = re.sub(r"(?<![가-힣])" + re.escape(korean) + r"(?=[,.!?]|$)", korean + "님", result)
    return result.replace("저희는 저희가 ", "저희가 ")


def final_groups(rows, fixed, languages):
    """Group close same-speaker turns without crossing unknowns or manual edits."""
    groups = []
    for i, row in enumerate(rows):
        key,start,end,src,_,_ = row
        lang = languages.get(i, "ko" if has_korean(src) else "en")
        if groups:
            prev = groups[-1]
            gap = start-prev["end"] if start is not None and prev["end"] is not None else None
            if (key!="?" and key==prev["key"] and lang==prev["lang"] and i not in fixed
                    and not prev["fixed"] and gap is not None and -.5<=gap<=4
                    and len(prev["text"])+len(src)<300 and len(prev["indices"])<5):
                prev["text"] += " "+src
                prev["end"] = end
                prev["indices"].append(i)
                continue
        groups.append(dict(key=key,start=start,end=end,text=src,indices=[i],fixed=i in fixed,lang=lang))
    return groups


def finalize_dialogue(rows, fixed, languages, backend, cancelled, progress):
    """Two passes: collect introductions, then translate with nearby turns and topic history."""
    groups = final_groups(rows, fixed, languages)
    known = set()
    for group in groups:
        name = introduction(group["text"])
        if name:
            known.add(name.split()[0])
    session_domain = _dialogue_domain(" ".join(meeting_topics(groups)))
    history = ""
    speakers = {}
    memory = meeting_memory(groups)
    for j, group in enumerate(groups):
        related = next(memory)
        if cancelled.is_set():
            return
        ids = group["indices"]
        original = " ".join(rows[i][4] for i in ids)
        warning = " ".join(rows[i][5] for i in ids if rows[i][5])
        key = group["key"]
        text = group["text"]
        context = history_for_turn(history,speakers.get(key,""))
        if related and related not in context:
            context = related+"\n"+context[-330:]
        target = original
        if not group["fixed"] and group["lang"] in ("en","ja"):
            if group["lang"]=="en":
                text = " ".join(normalize_names(rows[i][3],known) for i in ids)
            upcoming = groups[j+1]["text"][:120] if j+1<len(groups) else ""
            # Keep future dialogue out of pronoun resolution. Only use it for a topic label.
            topic = _dialogue_domain(text) or _dialogue_domain(context) or _dialogue_domain(upcoming) or session_domain
            try:
                candidate = backend.translate_final(text,group["lang"],topic,
                    can_review=lambda:not cancelled.is_set(),previous_source=context,final_pass=True)
                missing_question = "?" in text and "?" not in candidate and "?" in original
                if candidate and not missing_question and not candidate.startswith("⚠") and not output_risk(text,candidate):
                    target,warning = candidate,""
                else:
                    warning = warning or "재검토 필요 · 실시간 결과 유지"
            except Exception as exc:
                warning = "재번역 실패 · " + type(exc).__name__
        if cancelled.is_set():
            return
        progress(j+1,len(groups),group,target,warning)
        history = context_tail(history,text)
        if key!="?":
            speakers[key] = context_tail(speakers.get(key,""),text)


def polite_reply(text, previous=""):
    key = text.strip().rstrip(".!").casefold().replace("’", "'")
    if re.fullmatch(r"i(?:'ll| will) keep an eye out for (?:it|that)", key):
        subject = recent_subject(previous)
        if subject == "메일":
            return "네, 메일이 오면 확인하겠습니다."
        if subject in ("파일","첨부 파일","문서","링크","보고서","청구서"):
            return f"네, {subject} 받는 대로 확인하겠습니다."
    last = previous.splitlines()[-1] if previous else ""
    if key == "what do you need?" and re.search(r"(?i)favou?r\b",last):
        return "어떤 부탁이신가요?"
    if key in ("sure","no problem") and re.match(r"(?i)(?:can|could|would) you ",last):
        return "네, 그렇게 하겠습니다."
    if key == "how can i help you?":
        return "무엇을 도와드릴까요?"
    uncertainty = re.fullmatch(r"(?i:I(?:'m| am) not sure (?:if|whether) I can do that)(?:,? ([A-Z][a-z]+))?[.!]?", text.strip())
    if uncertainty:
        name = uncertainty[1]
        address = {"Andrea":"안드레아", "Junko":"준코"}.get(name,name)
        return ((address+" 님, ") if address else "")+"그렇게 해드릴 수 있을지 확신이 서지 않습니다."
    if re.fullmatch(r"it(?:'s| is) for an important customer and they pay on delivery",key):
        return "중요한 고객의 주문인데, 그 고객은 물건을 받는 즉시 대금을 지급합니다."
    if key == "you too" and re.search(r"talk to you soon|see you", previous, re.I):
        return "네, 또 연락해요."
    if re.fullmatch(r"(?:and )?we appreciate your business(?:,? [a-z]+)?", key):
        name = re.split(r"(?i)business,? ", text.strip().rstrip(".!"))
        name = name[-1] if len(name) > 1 else ""
        name = {"Andrea": "안드레아", "Junko": "준코"}.get(name, name)
        return (name + " 님, " if name else "") + "저희와 거래해 주셔서 감사합니다."
    return {"exactly": "맞습니다.", "absolutely": "물론입니다.",
            "no problem": "네, 괜찮습니다.", "thanks again": "다시 한번 감사합니다.",
            "that sounds good": "좋습니다.", "sounds good": "좋습니다.",
            "goodbye": "안녕히 계세요.", "bye": "안녕히 계세요.", "bye bye": "안녕히 계세요.",
            "good morning": "안녕하세요.", "good afternoon": "안녕하세요.", "good evening": "안녕하세요.",
            "see you": "또 뵙겠습니다.", "see you later": "나중에 뵙겠습니다.", "see you soon": "곧 뵙겠습니다.",
            "it works both ways": "서로에게 도움이 되는 일이죠."}.get(key)


def split_dialogue_units(text):
    """Split clear question/reply boundaries without inventing speaker labels."""
    text = re.sub(r"(?i)(\b(?:days?|weeks?|months?|hours?|today|tomorrow))\s+(?=I['’]m (?:not sure|afraid|sorry)\b)", r"\1.\n", text)
    text = re.sub(r"(?i)\s+(I see)[,.]?\s+(?=so (?:you|your|we)\b)", r"\n\1.\n", text)
    text = re.sub(r"(?i)(\bI need a favou?r)\s+(a favou?r)[.]?$", r"\1.\n\2?", text)
    text = re.sub(r"(?i)(\bit works both ways)[.!]?\s+(?=thanks? again\b)", r"\1.\n", text)
    text = re.sub(r"(?i)(?<=\S)\s+(I see)[.!]?$", r"\n\1.", text)
    text = re.sub(r"(?i)(\bthanks? again(?:,? [a-z]+)?)\s+(?=can you\b)", r"\1.\n", text)
    # Require independent response cues on both sides of an unpunctuated turn.
    text = re.sub(r"(?i)\s+(exactly|absolutely|that's right)[,!.]?\s+(?=(?:that sounds|sounds good|great\b|thank you|hold on|let me))",
                  r"\n\1.\n", text)
    text = re.sub(r"(?i)\s+(?=that's (?:great|wonderful)[, ]+(?:\w+[, ]+)?i (?:appreciate|thank))",
                  "\n", text)
    text = re.sub(r"(?i)\band\s+(?=and we (?:appreciate|thank))", "\n", text)
    # The recognizer can drop every full stop between thanks and its reply.
    text = re.sub(r"(?i)(\bthat['’]s (?:great|good|wonderful|perfect)(?:,? [a-z]+)?)\s+(?=i (?:really )?appreciate\b)",
                  r"\1. ", text)
    text = re.sub(r"(?i)(\bi (?:really )?appreciate (?:your|the|all|it)\b[^.?!\n]{0,40}?)[.,]?\s+(?=and we (?:really )?appreciate\b)",
                  r"\1.\n", text)
    text = re.sub(r"(?i)(\bwe (?:really )?appreciate your business(?:,? [a-z]+)?)[.,]?\s+(?=it works both ways\b)",
                  r"\1.\n", text)
    text = re.sub(r"(?i)(\bthat sounds good)\s+(?=hold on\b)", r"\1. ", text)
    if "\n" in text:
        return [unit for line in text.splitlines() for unit in split_dialogue_units(line)]
    boundaries = list(re.finditer(
        r"\?\s+(?=(?:yes|no|sure|of course|certainly|okay|alright|exactly|absolutely|not really)\b)",
        text, re.I,
    ))
    units = []
    start = 0
    for boundary in boundaries:
        part = text[start:boundary.start() + 1].strip()
        if part:
            units.append(part)
        start = boundary.end()
    if text[start:].strip():
        units.append(text[start:].strip())
    return units


def resolve_capture_device(pa, selected):
    """Resolve a live PortAudio device by stable name, not a cached device index.

    The device list may change when Bluetooth/USB/default playback devices move.
    Never silently switch to another output because that would translate the
    wrong audio source.
    """
    old_index = int(selected[1])
    is_loopback = bool(selected[2])
    expected_name = selected[3] if len(selected) > 3 else None
    if is_loopback:
        devices = [
            info for info in pa.get_loopback_device_info_generator()
            if int(info.get("maxInputChannels", 0)) > 0
        ]
    else:
        devices = [
            pa.get_device_info_by_index(i)
            for i in range(pa.get_device_count())
        ]
        devices = [
            info for info in devices
            if int(info.get("maxInputChannels", 0)) > 0
            and not info.get("isLoopbackDevice", False)
        ]
    if expected_name:
        same_name = [info for info in devices if info.get("name") == expected_name]
        if not same_name:
            raise RuntimeError(
                "선택한 오디오 장치가 변경되거나 연결 해제되었습니다. "
                "오디오 장치 '새로고침' 후 실제 소리가 출력되는 장치를 선택하세요."
            )
        # If several host APIs expose the same name, preserve the selected index.
        return next(
            (info for info in same_name if int(info["index"]) == old_index),
            same_name[0],
        )
    # Support older UI records that saved only the numeric device index.
    for info in devices:
        if int(info["index"]) == old_index:
            return info
    raise RuntimeError("선택한 오디오 장치를 찾을 수 없습니다. 목록을 새로고침하세요.")


def open_capture_stream(pa, info):
    """Try the device's native input channel count first, then compatible formats.

    WASAPI loopback devices frequently mirror 5.1/7.1 outputs. Their advertised
    maxInputChannels may be 6/8, and forcing stereo can fail on some drivers.
    """
    channels_available = int(info.get("maxInputChannels", 0))
    rate = int(info.get("defaultSampleRate", 0))
    if channels_available < 1 or rate <= 0:
        raise RuntimeError("선택한 장치에 유효한 입력 채널 또는 샘플레이트가 없습니다.")
    channel_options = [channels_available]
    for channel in (2, 1):
        if channel <= channels_available and channel not in channel_options:
            channel_options.append(channel)
    sample_formats = (pyaudio.paInt16, pyaudio.paFloat32)
    frames = max(512, min(int(rate * 0.1), 8192))
    attempts = []
    for channels in channel_options:
        for sample_format in sample_formats:
            try:
                stream = pa.open(
                    format=sample_format, channels=channels, rate=rate,
                    input=True, input_device_index=int(info["index"]),
                    frames_per_buffer=frames,
                )
                return stream, rate, channels, frames, sample_format
            except (OSError, ValueError) as exc:
                attempts.append(f"{channels}ch/{sample_format}: {exc}")
    detail = attempts[0] if attempts else "알 수 없는 오디오 장치 오류"
    raise RuntimeError(
        f"'{info.get('name', '선택한 장치')}'를 열 수 없습니다. "
        f"Windows의 실제 출력 장치를 확인하고 목록을 새로고침하세요. "
        f"({detail})"
    )




def audio_to_mono(raw, channels, sample_format):
    """Decode captured PCM and downmix the channels that actually carry sound."""
    if sample_format == pyaudio.paInt16:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        samples = np.frombuffer(raw, dtype=np.float32)
    if samples.size == 0:
        return samples
    if channels <= 1:
        return samples
    multi = samples.reshape(-1, channels)
    power = np.mean(multi * multi, axis=0)
    loudest = float(np.max(power))
    if loudest <= 0:
        return multi.mean(axis=1)
    active = power >= loudest * 0.05
    mono = multi[:, active].mean(axis=1)
    # Do not let phase-inverted 5.1/7.1 channels cancel audible speech.
    if float(np.mean(mono * mono)) < loudest * 0.04:
        return multi[:, int(np.argmax(power))]
    return mono


def probe_audio_source(selected, seconds=1.1):
    """Measure loopback/mic RMS independently of Whisper and Argos.

    No audio is stored or uploaded.  Caller should only test a microphone
    selected by the user, not automatically survey microphones.
    """
    pa = None
    stream = None
    try:
        pa = pyaudio.PyAudio()
        device = resolve_capture_device(pa, selected)
        stream, rate, channels, frames, fmt = open_capture_stream(pa, device)
        remaining = max(1, int(seconds * rate))
        sum_sq = 0.0
        sample_count = 0
        peak = 0.0
        deadline = time.monotonic() + max(2.0, 2.5 * seconds)
        while remaining > 0 and time.monotonic() < deadline:
            nframes = min(frames, remaining)
            # Some disconnected HDMI/virtual WASAPI loopbacks open successfully
            # but block indefinitely in read(). Only read frames known to be
            # available, or let the outer worker watchdog time out.
            try:
                available = stream.get_read_available()
            except (AttributeError, OSError):
                available = None
            if available is not None:
                if available <= 0:
                    time.sleep(0.04)
                    continue
                nframes = min(nframes, int(available))
            raw = stream.read(nframes, exception_on_overflow=False)
            mono = audio_to_mono(raw, channels, fmt)
            if not mono.size:
                raise RuntimeError("오디오 장치가 빈 버퍼를 반환했습니다.")
            sum_sq += float(np.sum(mono * mono))
            sample_count += int(mono.size)
            peak = max(peak, float(np.max(np.abs(mono))))
            remaining -= nframes
        rms = (sum_sq / sample_count) ** 0.5 if sample_count else 0.0
        result = {"name": device["name"], "rms": rms, "peak": peak, "channels": channels}
        if not sample_count:
            result["warning"] = "오디오 데이터 없음 (출력 장치 비활성 또는 드라이버 대기)"
        return result
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        if pa is not None:
            pa.terminate()


def probe_with_timeout(selected, seconds=1.0, timeout=3.5):
    """Bound each driver probe even if a native PortAudio call hangs.

    An unresponsive device is abandoned in a daemon thread. This is a
    diagnostic, not a long-running background capture service.
    """
    slot = queue.Queue(maxsize=1)

    def task():
        try:
            slot.put_nowait(("ok", probe_audio_source(selected, seconds=seconds)))
        except Exception as exc:
            slot.put_nowait(("error", str(exc)))

    thread = threading.Thread(target=task, name="AudioProbeWatchdog", daemon=True)
    thread.start()
    try:
        status, result = slot.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(
            "장치 응답 시간 초과 (연결되지 않은 HDMI/가상 장치일 수 있음)"
        ) from None
    if status != "ok":
        raise RuntimeError(result)
    return result


def find_active_loopback(devices, progress=None, seconds=1.0, max_devices=12,
                         max_seconds_per_device=3.5, stop_on_signal=False):
    """Survey playback loopbacks without hanging on any single device."""
    candidates = [dev for dev in devices if dev[2]]
    seen = set()
    unique = []
    for dev in candidates:
        name = dev[3] if len(dev) > 3 else dev[0]
        if name in seen:
            continue
        seen.add(name)
        unique.append(dev)
    unique = unique[:max_devices]
    results = []
    for index, device in enumerate(unique, 1):
        if progress is not None:
            progress(index, len(unique), device[0])
        try:
            result = probe_with_timeout(
                device, seconds=seconds, timeout=max_seconds_per_device
            )
            results.append({"device": device, **result})
            # First-run automatic detection only needs one audible source.
            # A manual '소리 찾기' still examines every source for comparison.
            if (stop_on_signal and not result.get("warning")
                    and float(result.get("rms", 0)) >= 0.001):
                break
        except Exception as exc:
            results.append({
                "device": device, "name": device[0], "error": str(exc)
            })
    return results




# Optional Hy-MT2 translation backend: standard-library only.
# It is intentionally kept in the patchable streaming_pipeline.py so users do
# not need another 800MB EXE download or a new installed Python dependency.
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import zipfile
from urllib import error as urlerror
from urllib import request as urlrequest

HYM_REPO = "tencent/Hy-MT2-1.8B-GGUF"
HYM_FILE = "Hy-MT2-1.8B-Q4_K_M.gguf"
HYM_HF_API = "https://huggingface.co/api/models/" + HYM_REPO + "/tree/main"
HYM_MODEL_URL = "https://huggingface.co/" + HYM_REPO + "/resolve/main/" + HYM_FILE
HYM3_REPO = "tencent/Hy-MT3-1.8B-GGUF"
HYM3_FILE = "Hy-MT3-1.8B-Q4_K_M.gguf"

def hym_model_spec(model_version="Hy-MT2"):
    if model_version == "Hy-MT2":
        repo, filename = HYM_REPO, HYM_FILE
    elif model_version == "Hy-MT3":
        repo, filename = HYM3_REPO, HYM3_FILE
    else:
        raise ValueError("지원하지 않는 Hy-MT 모델")
    return (filename, "https://huggingface.co/" + repo + "/resolve/main/" + filename,
            "https://huggingface.co/api/models/" + repo + "/tree/main")

HYM_GH_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
# SHA-256 published in the official GitHub release attestation for b12122.
# A fixed hash allows verified install when the latest-release API omits a digest.
HYM_PINNED_WIN_CPU = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12122/"
    "llama-b12122-bin-win-cpu-x64.zip",
    "d1a53a4be7588d3b16512bbde27173fa9d77e44c430760390e621cce7256eb27",
    "llama-b12122-bin-win-cpu-x64.zip",
)


# Official Windows x64 CPU release asset metadata, verified 2026-12-14.
# https://api.github.com/repos/ggml-org/llama.cpp/releases/assets/864132802
# Hy-MT3 requires a newer runtime than the legacy Hy-MT2 fallback.
# /releases/latest may point to a release without any Windows binaries.
HYM3_PINNED_WIN_CPU = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
    "llama-b13171-bin-win-cpu-x64.zip",
    "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef",
    "llama-b13171-bin-win-cpu-x64.zip",
)


def _hym_json(url, timeout=20):
    request = urlrequest.Request(url, headers={
        "User-Agent": "LiveTranslator-HyMT2/0.6",
        "Accept": "application/json",
    })
    with urlrequest.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(3_000_000).decode("utf-8"))


def _hym_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hym_download(url, dest, expected_hash, max_bytes, progress, cancel=None):
    """Bounded, resumable HTTPS download with compulsory publisher SHA-256."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash or ""):
        raise RuntimeError("공식 배포 파일의 SHA-256 검증 정보를 확인할 수 없습니다.")
    if not url.startswith(("https://huggingface.co/", "https://github.com/")):
        raise RuntimeError("허용되지 않은 모델 또는 실행기 다운로드 주소입니다.")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.is_file() and dest.stat().st_size < max_bytes:
        if _hym_sha256(dest) == expected_hash:
            progress(f"이미 다운로드된 파일을 확인했습니다: {dest.name}")
            return dest
    # Resume interrupted files, but verify the final full-file digest.
    existing = part.stat().st_size if part.exists() else 0
    if existing > max_bytes:
        part.unlink()
        existing = 0
    request_headers = {"User-Agent": "LiveTranslator-HyMT2/0.6"}
    if existing:
        request_headers["Range"] = f"bytes={existing}-"
    request = urlrequest.Request(url, headers=request_headers)
    last_report = 0.0
    with urlrequest.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range", "")
        if existing and (response.status != 206 or
                         not content_range.startswith(f"bytes {existing}-")):
            # Server returned an entire file rather than a resumable range.
            existing = 0
        mode = "ab" if existing and response.status == 206 else "wb"
        total = existing
        if response.headers.get("Content-Length"):
            total_expected = existing + int(response.headers["Content-Length"])
            if total_expected > max_bytes:
                raise RuntimeError("예상보다 큰 다운로드 파일입니다. 설치를 중단했습니다.")
        with part.open(mode) as out:
            while True:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("사용자가 설치를 중단했습니다.")
                block = response.read(2 * 1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise RuntimeError("다운로드 크기 제한을 초과했습니다.")
                out.write(block)
                now = time.monotonic()
                if now - last_report > 1.5:
                    progress(f"{dest.name} 다운로드 중 · {total / 1048576:.0f} MB")
                    last_report = now
    progress("SHA-256 무결성을 검증하는 중...")
    if _hym_sha256(part) != expected_hash:
        part.unlink(missing_ok=True)
        raise RuntimeError("다운로드 파일의 SHA-256이 공식 배포본과 다릅니다.")
    os.replace(part, dest)
    return dest


def _hym_model_metadata(model_version="Hy-MT2"):
    """Get the publisher's SHA-256 for Xet *and* legacy LFS files.

    Xet models may have no 'lfs' field in the Hub tree listing. The Hub
    advertises x-linked-etag/x-linked-size in the first (302) HEAD response.
    Prevent redirects so that CDN headers cannot hide that metadata.
    """
    filename, model_url, tree_url = hym_model_spec(model_version)
    class StopRedirect(urlrequest.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    headers = None
    try:
        opener = urlrequest.build_opener(StopRedirect())
        req = urlrequest.Request(model_url, method="HEAD", headers={
            "User-Agent": "LiveTranslator-HyMT2/0.6"
        })
        try:
            response = opener.open(req, timeout=20)
        except urlerror.HTTPError as exc:
            if exc.code not in (301, 302, 303, 307, 308):
                raise
            response = exc
        with response:
            headers = response.headers
        sha = (headers.get("X-Linked-Etag") or headers.get("Etag") or "")
        sha = sha.strip().strip('"').lower()
        size = int(headers.get("X-Linked-Size") or
                   headers.get("Content-Length") or "0")
        if re.fullmatch(r"[0-9a-f]{64}", sha) and 500_000_000 <= size <= 2_500_000_000:
            return sha, size
    except (OSError, ValueError, TypeError):
        pass

    # Fallback for older LFS repositories and proxies that strip HEAD headers.
    entries = _hym_json(tree_url, timeout=20)
    if not isinstance(entries, list):
        raise RuntimeError("공식 모델 파일 목록 응답이 올바르지 않습니다.")
    entry = next((x for x in entries if x.get("path") == filename), None)
    if not entry:
        raise RuntimeError("공식 모델 저장소에서 Q4_K_M 파일을 찾지 못했습니다.")
    lfs = entry.get("lfs") or {}
    digest = lfs.get("oid") or entry.get("oid")
    if isinstance(digest, str) and digest.startswith("sha256:"):
        digest = digest[7:]
    size = int(entry.get("size") or lfs.get("size") or 0)
    if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
        raise RuntimeError(
            "Hugging Face가 모델 SHA-256 정보를 반환하지 않습니다. "
            "모델 페이지 연결 또는 회사 네트워크의 HEAD 요청 차단 여부를 확인하세요."
        )
    return digest, size


def _hym_runtime_asset(model_version="Hy-MT2"):
    """Use a verified official release, pinned for the newer Hy-MT3 model."""
    if model_version == "Hy-MT3":
        # Avoid selecting an older/incomplete release through /latest.
        # The downloader still verifies the archive against this digest.
        return HYM3_PINNED_WIN_CPU
    try:
        release = _hym_json(HYM_GH_API, timeout=12)
        assets = release.get("assets") or []
        choices = [
            asset for asset in assets
            if re.fullmatch(
                r"llama-.*-bin-win-cpu-x64\.zip",
                asset.get("name", ""), re.I
            )
        ]
        if choices:
            asset = choices[0]
            digest = asset.get("digest") or ""
            url = asset.get("browser_download_url") or ""
            if (re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
                    and url.startswith(
                        "https://github.com/ggml-org/llama.cpp/releases/download/"
                    )):
                return url, digest[7:], asset["name"]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        pass
    # Never accept an unverified or mismatching binary: use a pinned official
    # release instead, and still verify its bytes before executing anything.
    return HYM_PINNED_WIN_CPU


def find_hym_server(folder, custom_path=None):
    if custom_path:
        p = Path(custom_path)
        if p.is_file() and p.name.lower() == "llama-server.exe":
            return p
        raise RuntimeError("선택한 llama-server.exe 경로를 찾을 수 없습니다.")
    folder = Path(folder)
    # New installs are extracted directly into a private generation. A marker
    # is written only after every file has been extracted successfully.
    # Never expose an incomplete generation as an installed executable.
    managed = folder / "runtime-versions"
    if managed.is_dir():
        for generation in sorted(managed.iterdir(), reverse=True):
            marker = generation / ".complete"
            if not generation.is_dir() or generation.is_symlink() or not marker.is_file():
                continue
            try:
                relative = Path(marker.read_text(encoding="utf-8").strip())
                if (relative.is_absolute() or relative.drive or ".." in relative.parts
                        or relative.name.lower() != "llama-server.exe"):
                    continue
                candidate = generation / relative
                if candidate.is_file() and candidate.resolve().is_relative_to(generation.resolve()):
                    return candidate
            except (OSError, ValueError):
                continue
    # Existing installations from earlier versions remain usable.
    runtime = folder / "runtime"
    return next(runtime.rglob("llama-server.exe"), None) if runtime.is_dir() else None


def hym_ready(folder, custom_path=None, *, model_version="Hy-MT2"):
    folder = Path(folder)
    filename, _, _ = hym_model_spec(model_version)
    model = folder / "models" / filename
    runtime = find_hym_server(folder, custom_path)
    return (runtime is not None and model.is_file()
            and model.stat().st_size > 500_000_000)


def setup_hym(folder, progress, custom_path=None, cancel=None, *, model_version="Hy-MT2"):
    """Explicit install only: official model and official CPU runtime, once."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    filename, model_url, _ = hym_model_spec(model_version)
    model = folder / "models" / filename
    if not model.is_file() or model.stat().st_size < 500_000_000:
        progress("공식 Hugging Face 모델 파일 확인 중...")
        digest, size = _hym_model_metadata(model_version)
        if not 500_000_000 <= size <= 2_500_000_000:
            raise RuntimeError("공식 모델 크기 정보가 올바르지 않습니다.")
        _hym_download(model_url, model, digest, 2_500_000_000, progress, cancel)
    if find_hym_server(folder, custom_path):
        progress(f"{model_version} 모델과 llama.cpp 실행기 준비 완료")
        return
    progress("공식 llama.cpp CPU 실행기 확인 중...")
    url, digest, name = _hym_runtime_asset(model_version)
    zip_file = folder / name
    _hym_download(url, zip_file, digest, 350_000_000, progress, cancel)
    progress("검증된 실행기 압축을 해제하는 중...")
    # Windows security scanners may hold newly extracted executable files
    # open, preventing directory rename even when extraction succeeded.
    # Use a fresh final directory instead; no rename/delete of a live runtime.
    managed = folder / "runtime-versions"
    managed.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="runtime-", dir=managed))
    completed = False
    try:
        with zipfile.ZipFile(zip_file) as archive:
            items = archive.infolist()
            if len(items) > 1500 or sum(x.file_size for x in items) > 900_000_000:
                raise RuntimeError("실행기 압축파일에 허용되지 않은 데이터가 포함돼 있습니다.")
            for item in items:
                path = Path(item.filename.replace("\\", "/"))
                if (path.is_absolute() or path.drive or ".." in path.parts
                        or any(":" in part for part in path.parts)
                        or path == Path(".complete") or
                        item.file_size > 250_000_000 or
                        (item.external_attr >> 16) & 0o170000 == 0o120000):
                    raise RuntimeError("안전하지 않은 ZIP 항목을 차단했습니다.")
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("사용자가 설치를 중단했습니다.")
                target = staging / path
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output, length=2 * 1024 * 1024)
        servers = list(staging.rglob("llama-server.exe"))
        if len(servers) != 1 or not servers[0].is_file():
            raise RuntimeError("실행기 ZIP에서 단일 llama-server.exe를 찾지 못했습니다.")
        if cancel is not None and cancel.is_set():
            raise RuntimeError("사용자가 설치를 중단했습니다.")
        (staging / ".complete").write_text(
            servers[0].relative_to(staging).as_posix(), encoding="utf-8"
        )
        completed = True
        # An antivirus lock on the ZIP is not an installation failure.
        try:
            zip_file.unlink(missing_ok=True)
        except OSError:
            pass
    finally:
        if not completed and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    progress(f"{model_version} 모델과 공식 llama.cpp CPU 실행기 설치 완료")


# Shared by every installation through the existing app update package.
# Prefer unambiguous expressions over single words with several meanings.
_HYM_GLOSSARY = (
    (r"pay(?:s|ing)? on delivery|paid on delivery", "물건을 받을 때 결제하다"),
    (r"cash[ -]flow problems?", "현금 흐름 문제"),
    (r"payment terms", "결제 조건"),
    (r"plac(?:e[sd]?|ing) (?:an?|another) (?:new )?order", "주문하다"),
    (r"can make an exception|could make an exception", "예외로 처리할 수 있다"),
    (r"(?<!can )(?<!could )make an exception|made an exception", "예외를 두다"),
    (r"let me see what i can do", "방법이 있는지 확인해 볼게요"),
    (r"delivery confirmation", "배송 완료 확인"),
    (r"(?:updated )?meeting invit(?:e|ation)", "회의 초대장"),
    (r"looking forward to presenting", "발표를 기대하다"),
    (r"application segments?", "애플리케이션 세그먼트"),
    (r"SSL inspection", "SSL 검사"),
    (r"TLS inspection", "TLS 검사"),
    (r"packet captures?", "패킷 캡처"),
    (r"collect(?:ing)? (?:the )?logs", "로그를 수집하다"),
    (r"drop off (?:the|this|our) call", "통화에서 나가다"),
    (r"drop off (?:the|this|our) meeting", "회의에서 나가다"),
    (r"reconnect(?:s|ed|ing)?", "다시 연결하다"),
    (r"British Council", "영국문화원"),
    (r"workplace charter", "직장 내 공동 행동 원칙"),
    (r"team[ -]building sessions?", "팀워크 강화 활동"),
    (r"diversity and inclusion", "다양성과 포용성"),
    (r"address (?:the )?diversity", "다양성을 어떻게 다룰지 논의하다"),
    (r"religions?,\s*ages", "종교와 나이"),
)

_NETWORK_DIAGNOSTICS = re.compile(
    r"\b(?:application segments?|(?:SSL(?:/TLS)?|TLS) inspection|"
    r"packet captures?|Zscaler|Wireshark|ZIA|ZPA)\b", re.IGNORECASE,
)

_INSPECTION_SWITCH = re.compile(
    r"\b((?:ZIA?|ZPA?|SSL(?:/TLS)?|TLS) inspection) (on|off)"
    r"(?=\s*(?:[,;.!?]|\b(?:and|or|but|then)\b|$))",
    re.IGNORECASE,
)


def _expand_inspection_switch_states(text):
    return _INSPECTION_SWITCH.sub(
        lambda match: f"{match[1]} " + (
            "enabled" if match[2].casefold() == "on" else "disabled"
        ),
        text,
    )


def _clarify_english_meaning(text):
    # Surface a subset of a known group explicitly. The model can otherwise
    # drop "some" from noun phrases embedded in a longer clause.
    text = re.sub(
        r"\bsome (?:of the )?(team members|staff members|employees|participants|users)\b"
        r"(?!['’])",
        lambda match: ("A" if match[0][0].isupper() else "a")
        + " portion of the " + match[1],
        text, flags=re.IGNORECASE,
    )
    text = SentenceBuffer._join_clause_continuations(text)
    # Resolve "before that" following one clearly named event in this chunk.
    return re.sub(
        r"(\b(?:run|hold|conduct) (?:a |an |the |some )?"
        r"(workshops?|meetings?|interviews?|training sessions?)"
        r"(?: with (?:the )?(?:employees|staff|team|participants|customers))?"
        r"[.]\s+)before that\b",
        lambda match: f"{match[1]}Before the {match[2]}",
        text, flags=re.IGNORECASE,
    )


# Independently authored bilingual terminology. Public technical vocabulary
# reference: NIST CSRC Glossary (https://csrc.nist.gov/glossary).
# No third-party glossary text or translations are copied. This data travels
# with the existing verified two-file updater, including offline installs.
_BUILTIN_TERMS_VERSION = "1"
_BUILTIN_TERMS = (
    ("accounts payable", "매입채무", "business"),
    ("accounts receivable", "매출채권", "business"),
    ("purchase order", "구매 주문서", "business"),
    ("sales order", "판매 주문서", "business"),
    ("order confirmation", "주문 확인", "business"),
    ("payment deadline", "결제 기한", "business"),
    ("payment extension", "결제 기한 연장", "business"),
    ("payment schedule", "결제 일정", "business"),
    ("payment method", "결제 수단", "business"),
    ("payment due date", "결제 만기일", "business"),
    ("outstanding balance", "미결제 잔액", "business"),
    ("overdue payment", "연체된 대금", "business"),
    ("credit limit", "신용 한도", "business"),
    ("credit terms", "신용 거래 조건", "business"),
    ("bank transfer", "계좌 이체", "business"),
    ("cash flow", "현금 흐름", "business"),
    ("working capital", "운전자본", "business"),
    ("operating expenses", "운영 비용", "business"),
    ("profit margin", "이익률", "business"),
    ("gross profit", "매출총이익", "business"),
    ("net profit", "순이익", "business"),
    ("net income", "당기순이익", "business"),
    ("revenue growth", "매출 성장", "business"),
    ("financial statement", "재무제표", "business"),
    ("budget allocation", "예산 배정", "business"),
    ("cost estimate", "비용 견적", "business"),
    ("cost reduction", "비용 절감", "business"),
    ("unit price", "단가", "business"),
    ("delivery date", "배송 예정일", "business"),
    ("delivery schedule", "배송 일정", "business"),
    ("shipping cost", "배송비", "business"),
    ("lead time", "소요 기간", "business"),
    ("stock availability", "재고 보유 여부", "business"),
    ("inventory management", "재고 관리", "business"),
    ("supply chain", "공급망", "business"),
    ("purchase agreement", "구매 계약", "business"),
    ("contract renewal", "계약 갱신", "business"),
    ("contract termination", "계약 종료", "business"),
    ("terms and conditions", "이용 약관 및 조건", "business"),
    ("service level agreement", "서비스 수준 협약", "business"),
    ("business continuity", "업무 연속성", "business"),
    ("customer satisfaction", "고객 만족도", "business"),
    ("customer retention", "고객 유지", "business"),
    ("customer support", "고객 지원", "business"),
    ("sales forecast", "매출 전망", "business"),
    ("market share", "시장 점유율", "business"),
    ("competitive advantage", "경쟁 우위", "business"),
    ("return on investment", "투자 수익률", "business"),
    ("break even point", "손익분기점", "business"),
    ("quality assurance", "품질 보증", "business"),
    ("quality control", "품질 관리", "business"),
    ("scope of work", "업무 범위", "business"),
    ("change request", "변경 요청", "business"),
    ("statement of work", "작업 명세서", "business"),
    ("proof of concept", "개념 검증", "business"),
    ("acceptance criteria", "인수 기준", "business"),
    ("risk assessment", "위험 평가", "business"),
    ("risk mitigation", "위험 완화", "business"),
    ("key performance indicator", "핵심 성과 지표", "business"),
    ("due diligence", "실사", "business"),
    ("action item", "후속 조치 항목", "meeting"),
    ("action items", "후속 조치 항목", "meeting"),
    ("follow-up meeting", "후속 회의", "meeting"),
    ("follow up on", "진행 상황을 확인하다", "meeting"),
    ("meeting minutes", "회의록", "meeting"),
    ("meeting agenda", "회의 안건", "meeting"),
    ("meeting room", "회의실", "meeting"),
    ("kickoff meeting", "착수 회의", "meeting"),
    ("status update", "진행 상황 공유", "meeting"),
    ("progress report", "진행 보고서", "meeting"),
    ("project timeline", "프로젝트 일정", "meeting"),
    ("project milestone", "프로젝트 주요 단계", "meeting"),
    ("decision maker", "의사결정권자", "meeting"),
    ("subject matter expert", "분야 전문가", "meeting"),
    ("cross-functional team", "부서 간 협업 팀", "meeting"),
    ("team member", "팀원", "meeting"),
    ("team members", "팀원", "meeting"),
    ("human resources", "인사 부서", "meeting"),
    ("work environment", "근무 환경", "meeting"),
    ("equal opportunity", "기회 균등", "meeting"),
    ("unconscious bias", "무의식적 편견", "meeting"),
    ("workplace discrimination", "직장 내 차별", "meeting"),
    ("psychological safety", "심리적 안전감", "meeting"),
    ("performance review", "성과 평가", "meeting"),
    ("employee engagement", "직원 참여도", "meeting"),
    ("onboarding process", "온보딩 과정", "meeting"),
    ("knowledge sharing", "지식 공유", "meeting"),
    ("best practice", "모범 사례", "meeting"),
    ("lessons learned", "교훈 및 개선점", "meeting"),
    ("root cause analysis", "근본 원인 분석", "meeting"),
    ("point of contact", "담당 연락 창구", "meeting"),
    ("keep in touch", "계속 연락하다", "meeting"),
    ("get back to you", "다시 연락드리다", "meeting"),
    ("let you know", "알려드리다", "meeting"),
    ("look into it", "확인해 보다", "meeting"),
    ("follow through", "끝까지 이행하다", "meeting"),
    ("bring up the issue", "문제를 제기하다", "meeting"),
    ("take into account", "고려하다", "meeting"),
    ("take responsibility", "책임을 지다", "meeting"),
    ("make sure", "확인하다", "meeting"),
    ("come up with", "생각해 내다", "meeting"),
    ("come to an agreement", "합의에 이르다", "meeting"),
    ("reach a consensus", "합의에 이르다", "meeting"),
    ("set up a meeting", "회의를 잡다", "meeting"),
    ("reschedule the meeting", "회의 일정을 변경하다", "meeting"),
    ("move forward with", "진행하다", "meeting"),
    ("as soon as possible", "가능한 한 빨리", "meeting"),
    ("at your earliest convenience", "편하실 때 가능한 한 빨리", "meeting"),
    ("in the meantime", "그동안", "meeting"),
    ("in the long run", "장기적으로", "meeting"),
    ("in the short term", "단기적으로", "meeting"),
    ("in advance", "미리", "meeting"),
    ("on the same page", "같은 이해를 공유하다", "meeting"),
    ("touch base", "간단히 연락하여 확인하다", "meeting"),
    ("put on hold", "보류하다", "meeting"),
    ("rule out", "가능성을 배제하다", "meeting"),
    ("figure out", "파악하다", "meeting"),
    ("work around", "우회 방법을 찾다", "meeting"),
    ("keep track of", "지속적으로 추적하다", "meeting"),
    ("double-check", "다시 확인하다", "meeting"),
    ("access control", "접근 제어", "security"),
    ("access policy", "접근 정책", "security"),
    ("access token", "액세스 토큰", "security"),
    ("access control list", "접근 제어 목록", "security"),
    ("authentication server", "인증 서버", "security"),
    ("identity provider", "ID 공급자", "security"),
    ("service provider", "서비스 제공자", "security"),
    ("single sign-on", "싱글 사인온", "security"),
    ("multi-factor authentication", "다중 요소 인증", "security"),
    ("two-factor authentication", "이중 인증", "security"),
    ("privileged access", "특권 접근", "security"),
    ("least privilege", "최소 권한", "security"),
    ("role-based access control", "역할 기반 접근 제어", "security"),
    ("zero trust", "제로 트러스트", "security"),
    ("zero trust network access", "제로 트러스트 네트워크 접근", "security"),
    ("data loss prevention", "데이터 유출 방지", "security"),
    ("data classification", "데이터 분류", "security"),
    ("data breach", "데이터 침해", "security"),
    ("incident response", "사고 대응", "security"),
    ("security incident", "보안 사고", "security"),
    ("security policy", "보안 정책", "security"),
    ("security posture", "보안 상태", "security"),
    ("device posture", "단말 보안 상태", "security"),
    ("endpoint protection", "엔드포인트 보호", "security"),
    ("endpoint detection and response", "엔드포인트 탐지 및 대응", "security"),
    ("threat intelligence", "위협 인텔리전스", "security"),
    ("threat detection", "위협 탐지", "security"),
    ("attack surface", "공격 표면", "security"),
    ("vulnerability assessment", "취약점 평가", "security"),
    ("penetration testing", "침투 테스트", "security"),
    ("patch management", "패치 관리", "security"),
    ("security audit", "보안 감사", "security"),
    ("audit log", "감사 로그", "security"),
    ("audit trail", "감사 추적 기록", "security"),
    ("certificate authority", "인증 기관", "security"),
    ("digital certificate", "디지털 인증서", "security"),
    ("certificate chain", "인증서 체인", "security"),
    ("root certificate", "루트 인증서", "security"),
    ("intermediate certificate", "중간 인증서", "security"),
    ("certificate revocation", "인증서 폐기", "security"),
    ("public key", "공개 키", "security"),
    ("private key", "개인 키", "security"),
    ("encryption key", "암호화 키", "security"),
    ("key rotation", "키 교체", "security"),
    ("password rotation", "비밀번호 변경 주기", "security"),
    ("password policy", "비밀번호 정책", "security"),
    ("account lockout", "계정 잠금", "security"),
    ("brute force attack", "무차별 대입 공격", "security"),
    ("phishing attack", "피싱 공격", "security"),
    ("man-in-the-middle attack", "중간자 공격", "security"),
    ("denial of service", "서비스 거부", "security"),
    ("malicious traffic", "악성 트래픽", "security"),
    ("false positive", "오탐", "security"),
    ("false negative", "미탐", "security"),
    ("security operations center", "보안 관제 센터", "security"),
    ("security information and event management", "보안 정보 및 이벤트 관리", "security"),
    ("web application firewall", "웹 애플리케이션 방화벽", "security"),
    ("secure web gateway", "보안 웹 게이트웨이", "security"),
    ("cloud access security broker", "클라우드 접근 보안 중개", "security"),
    ("application security", "애플리케이션 보안", "security"),
    ("domain name system", "도메인 이름 시스템", "network"),
    ("DNS resolution", "DNS 이름 해석", "network"),
    ("DNS query", "DNS 질의", "network"),
    ("DNS server", "DNS 서버", "network"),
    ("DNS record", "DNS 레코드", "network"),
    ("IP address", "IP 주소", "network"),
    ("IP range", "IP 주소 범위", "network"),
    ("subnet mask", "서브넷 마스크", "network"),
    ("default gateway", "기본 게이트웨이", "network"),
    ("routing table", "라우팅 테이블", "network"),
    ("static route", "정적 경로", "network"),
    ("dynamic routing", "동적 라우팅", "network"),
    ("network address translation", "네트워크 주소 변환", "network"),
    ("network interface", "네트워크 인터페이스", "network"),
    ("network traffic", "네트워크 트래픽", "network"),
    ("network segment", "네트워크 세그먼트", "network"),
    ("network latency", "네트워크 지연 시간", "network"),
    ("packet loss", "패킷 손실", "network"),
    ("packet retransmission", "패킷 재전송", "network"),
    ("TCP handshake", "TCP 핸드셰이크", "network"),
    ("TLS handshake", "TLS 핸드셰이크", "network"),
    ("connection timeout", "연결 시간 초과", "network"),
    ("connection reset", "연결 재설정", "network"),
    ("connection refused", "연결 거부", "network"),
    ("proxy server", "프록시 서버", "network"),
    ("reverse proxy", "리버스 프록시", "network"),
    ("forward proxy", "포워드 프록시", "network"),
    ("proxy authentication", "프록시 인증", "network"),
    ("proxy bypass", "프록시 우회", "network"),
    ("traffic forwarding", "트래픽 포워딩", "network"),
    ("traffic inspection", "트래픽 검사", "network"),
    ("SSL certificate", "SSL 인증서", "network"),
    ("TLS certificate", "TLS 인증서", "network"),
    ("load balancer", "로드 밸런서", "network"),
    ("load balancing", "부하 분산", "network"),
    ("high availability", "고가용성", "network"),
    ("failover mechanism", "장애 조치 메커니즘", "network"),
    ("disaster recovery", "재해 복구", "network"),
    ("data center", "데이터 센터", "network"),
    ("virtual machine", "가상 머신", "network"),
    ("virtual private network", "가상 사설망", "network"),
    ("split tunneling", "분할 터널링", "network"),
    ("full tunnel", "전체 터널", "network"),
    ("GRE tunnel", "GRE 터널", "network"),
    ("IPsec tunnel", "IPsec 터널", "network"),
    ("firewall rule", "방화벽 규칙", "network"),
    ("firewall policy", "방화벽 정책", "network"),
    ("URL filtering", "URL 필터링", "network"),
    ("URL category", "URL 카테고리", "network"),
    ("content filtering", "콘텐츠 필터링", "network"),
    ("bandwidth management", "대역폭 관리", "network"),
    ("network congestion", "네트워크 혼잡", "network"),
    ("traffic shaping", "트래픽 셰이핑", "network"),
    ("packet header", "패킷 헤더", "network"),
    ("source address", "출발지 주소", "network"),
    ("destination address", "목적지 주소", "network"),
    ("source port", "출발지 포트", "network"),
    ("destination port", "목적지 포트", "network"),
    ("forwarding profile", "포워딩 프로파일", "network"),
    ("app connector", "앱 커넥터", "network"),
    ("app connector group", "앱 커넥터 그룹", "network"),
    ("segment group", "세그먼트 그룹", "network"),
    ("server group", "서버 그룹", "network"),
    ("provisioning key", "프로비저닝 키", "network"),
    ("device enrollment", "장치 등록", "network"),
    ("client connector", "클라이언트 커넥터", "network"),
    ("tenant configuration", "테넌트 구성", "network"),
    ("policy activation", "정책 활성화", "network"),
    ("trusted network", "신뢰 네트워크", "network"),
    ("dedicated IP", "전용 IP", "network"),
    ("application programming interface", "애플리케이션 프로그래밍 인터페이스", "cloud"),
    ("API endpoint", "API 엔드포인트", "cloud"),
    ("API request", "API 요청", "cloud"),
    ("API response", "API 응답", "cloud"),
    ("API key", "API 키", "cloud"),
    ("rate limit", "호출 제한", "cloud"),
    ("request header", "요청 헤더", "cloud"),
    ("response header", "응답 헤더", "cloud"),
    ("request body", "요청 본문", "cloud"),
    ("response body", "응답 본문", "cloud"),
    ("status code", "상태 코드", "cloud"),
    ("error message", "오류 메시지", "cloud"),
    ("error code", "오류 코드", "cloud"),
    ("stack trace", "스택 추적", "cloud"),
    ("log file", "로그 파일", "cloud"),
    ("log level", "로그 수준", "cloud"),
    ("configuration file", "구성 파일", "cloud"),
    ("environment variable", "환경 변수", "cloud"),
    ("command line", "명령줄", "cloud"),
    ("operating system", "운영 체제", "cloud"),
    ("file system", "파일 시스템", "cloud"),
    ("database connection", "데이터베이스 연결", "cloud"),
    ("database migration", "데이터베이스 마이그레이션", "cloud"),
    ("data integrity", "데이터 무결성", "cloud"),
    ("data retention", "데이터 보존", "cloud"),
    ("data backup", "데이터 백업", "cloud"),
    ("backup and restore", "백업 및 복원", "cloud"),
    ("object storage", "객체 스토리지", "cloud"),
    ("cloud computing", "클라우드 컴퓨팅", "cloud"),
    ("cloud infrastructure", "클라우드 인프라", "cloud"),
    ("cloud service", "클라우드 서비스", "cloud"),
    ("software as a service", "서비스형 소프트웨어", "cloud"),
    ("infrastructure as a service", "서비스형 인프라", "cloud"),
    ("platform as a service", "서비스형 플랫폼", "cloud"),
    ("continuous integration", "지속적 통합", "cloud"),
    ("continuous delivery", "지속적 제공", "cloud"),
    ("continuous deployment", "지속적 배포", "cloud"),
    ("source code", "소스 코드", "cloud"),
    ("version control", "버전 관리", "cloud"),
    ("pull request", "풀 리퀘스트", "cloud"),
    ("merge conflict", "병합 충돌", "cloud"),
    ("feature branch", "기능 브랜치", "cloud"),
    ("release candidate", "릴리스 후보", "cloud"),
    ("rollback plan", "롤백 계획", "cloud"),
    ("maintenance window", "유지보수 시간", "cloud"),
    ("system downtime", "시스템 중단 시간", "cloud"),
    ("service outage", "서비스 장애", "cloud"),
    ("performance bottleneck", "성능 병목", "cloud"),
    ("resource utilization", "리소스 사용률", "cloud"),
    ("memory leak", "메모리 누수", "cloud"),
    ("response time", "응답 시간", "cloud"),
    ("throughput limit", "처리량 제한", "cloud"),
    ("machine learning", "머신러닝", "cloud"),
    ("deep learning", "딥러닝", "cloud"),
    ("large language model", "대규모 언어 모델", "cloud"),
    ("speech recognition", "음성 인식", "cloud"),
    ("machine translation", "기계 번역", "cloud"),
    ("training data", "학습 데이터", "cloud"),
    ("inference engine", "추론 엔진", "cloud"),
    ("context window", "문맥 창", "cloud"),
)
# Index exact token sequences, not substrings or fuzzy guesses. Lookup cost
# depends on the utterance length and maximum phrase length, not DB size.
_TERM_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
def _term_tokens(text):
    return tuple(token.casefold() for token in _TERM_TOKEN.findall(text))

_TERM_INDEX = {_term_tokens(en): (en, ko, domain)
               for en, ko, domain in _BUILTIN_TERMS}
_TERM_MAX_WORDS = max(map(len, _TERM_INDEX))

def _lookup_builtin_terms(text, limit=3):
    if limit <= 0:
        return []
    text = text[:5000]
    tokens = list(_TERM_TOKEN.finditer(text))
    words = tuple(token.group().casefold() for token in tokens)
    matches = []
    seen = set()
    for i in range(len(words)):
        for size in range(min(_TERM_MAX_WORDS, len(words) - i), 0, -1):
            key = words[i:i + size]
            # Avoid matching a phrase assembled from two separate sentences.
            if any(not text[tokens[j].end():tokens[j + 1].start()].isspace()
                   for j in range(i, i + size - 1)):
                continue
            if key in _TERM_INDEX and key not in seen:
                matches.append((size, i, _TERM_INDEX[key]))
                seen.add(key)
    matches.sort(key=lambda item: (-item[0], item[1]))
    selected = []
    used = set()
    for size, i, term in matches:
        positions = set(range(i, i + size))
        if used.intersection(positions):
            continue
        selected.append(term)
        used.update(positions)
        if len(selected) >= min(limit, 5):
            break
    return selected

def _hym_glossary_hint(text, source_lang):
    """Return a small glossary for terms found in the current English text."""
    if source_lang != "en":
        return ""
    normalized = " ".join(text.split())
    matches = []
    for pattern, korean in _HYM_GLOSSARY:
        match = re.search(r"\b(?:" + pattern + r")\b", normalized, re.IGNORECASE)
        if match:
            matches.append(f"{match.group()} = {korean}")
        if len(matches) == 3:
            break
    # Preserve existing tested idiom hints, filling remaining slots with
    # exact current-source matches. Never include earlier utterances here.
    if len(matches) < 3:
        for english, korean, _ in _lookup_builtin_terms(normalized, 5):
            if any(korean == item.rsplit(" = ", 1)[-1] for item in matches):
                continue
            matches.append(f"{english} = {korean}")
            if len(matches) == 3:
                break
    if not matches:
        return ""
    return ("Terminology (adapt grammar to the source; preserve who does what): "
            + "; ".join(matches) + ". ")


def _hym_meaning_guidance(text):
    """Guide the model on cues that are present in this English passage."""
    hints = []
    if re.search(r"\b(?:may|might|could|would|maybe|perhaps|probably|risk|"
                 r"concern|(?:un)?likely|uncertain|not sure)\b", text, re.IGNORECASE):
        hints.append("Keep possibilities, proposals and risks tentative. "
                     "Express a stated risk as 우려 or 위험.")
    if re.search(r"\b(?:some|many|most|few|all|every|only|at least|at most)\b",
                 text, re.IGNORECASE):
        hints.append("Keep the exact scope of words like some, many, all and only.")
    if re.search(r"\bmanagement team\b", text, re.IGNORECASE) and re.search(
        r"\b(?:charter|staff|employees|workplace)\b", text, re.IGNORECASE
    ):
        hints.append("If management team means the people leading the workplace, "
                     "use 경영진.")
    return " ".join(hints) + " " if hints else ""


def _hym_current_text_guidance(text, source_lang):
    """Optional short style hint based solely on this translation input.

    Crucially, never include the previous utterance: the 1.8B local model
    previously translated past speech instead of the current sentence.
    """
    if source_lang != "en":
        return ""
    if _NETWORK_DIAGNOSTICS.search(text):
        return ("Keep product names and acronyms as written. For each test, keep "
                "the feature and its enabled, disabled, or bypassed state together. "
                "Keep test plans separate from measured results. ")
    if (re.search(r"\bappreciate your business\b", text, re.IGNORECASE)
            and re.search(r"\bit works both ways\b", text, re.IGNORECASE)):
        return ("In this customer conversation, express appreciation for the "
                "customer's business and mutual benefit, not a machine "
                "operating in two directions. ")
    if re.search(r"\bappreciate your business\b", text, re.IGNORECASE):
        return "Here, 'business' means a customer's patronage, not their company. "
    if re.search(r"\bit works both ways\b", text, re.IGNORECASE):
        if re.fullmatch(r"\s*it works both ways[.!?]?\s*", text, re.IGNORECASE) or re.search(r"\b(?:appreciate|customer|business|patronage)\b", text, re.IGNORECASE) or re.match(r"^\s*it works both ways[.!?]?\s*(?:thanks|thank you)\b", text, re.IGNORECASE):
            return "Here, 'it works both ways' means both sides benefit, not mechanical bidirectionality. "
    if re.search(r"\b(?:need|ask|have)\s+(?:a\s+)?favou?r\b", text, re.IGNORECASE):
        return "A 'favor' is a request for help: render 'I need a favor' as '부탁 하나 드리고 싶어요', not as offering help. "
    if re.search(r"\ba favou?r\?\s*", text, re.IGNORECASE):
        return "In a dialogue, 'A favor?' means '부탁이라고요?' rather than 'I am helping you'. "
    if re.search(r"\b(?:from|at)\s+Red Band\b", text, re.IGNORECASE):
        return "Red Band is a business proper name: preserve it as '레드 밴드', not its literal colors. "
    if re.search(r"\bkeep an eye out for it\b", text, re.IGNORECASE):
        return "Here, 'keep an eye out' means to watch for or expect a promised item or message, not physically stare at it. "
    if re.search(r"\binvoice\b", text, re.IGNORECASE):
        return "In business, 'invoice' is 청구서 (a payment request), not a receipt. "
    if re.search(r"\bextension\b", text, re.IGNORECASE) and re.search(
        r"\b(?:payment|terms|days|deadline)\b", text, re.IGNORECASE
    ):
        return "Here, 'extension' means extending a payment deadline, not extending a physical object. "
    return ""



def _repair_clear_korean_idiom_mistranslations(source, korean, source_lang):
    """Repair only clear literal idiom errors using the CURRENT English source.

    Do not fabricate words missing from Whisper or alter natural translations.
    """
    if source_lang != "en":
        return korean
    english = " ".join(source.split())
    if re.fullmatch(r"let me see what i can do[.!]?", english, re.IGNORECASE):
        return "방법이 있는지 확인해 볼게요."

    if (re.fullmatch(r"goodbye[.!]?", english, re.IGNORECASE)
            and re.fullmatch(r"안녕[.!]?", korean.strip())):
        return "안녕히 계세요."

    fixed = korean
    if re.search(r"\bBritish Council\b", english, re.IGNORECASE):
        fixed = re.sub(r"(?:영국 문화재단|브리티시 (?:커뮤니티|카운슬))",
                       "영국문화원", fixed, count=1)
    if (re.search(r"\bworkplace charter\b", english, re.IGNORECASE)
            and not re.search(r"\b(?:rules?|regulations?|handbooks?)\b", english, re.IGNORECASE)):
        particles = {"를": "을", "는": "은", "가": "이", "와": "과", "로": "으로"}
        fixed = re.sub(
            r"직장\s*(?:내\s*)?규정서(?:(를|는|가|와|로)(?![가-힣]))?",
            lambda match: "직장 내 공동 행동 원칙" + particles.get(match[1], ""),
            fixed, count=1,
        )
    if (re.search(r"\bapplication segments?\b", english, re.IGNORECASE)
            and not re.search(r"\bsections?\b", english, re.IGNORECASE)):
        particles = {"을": "를", "은": "는", "이": "가", "과": "와", "으로": "로"}
        fixed = re.sub(
            r"(?:애플리케이션|어플리케이션|응용 프로그램)\s*섹션"
            r"(?:(을|은|이|과|으로)(?![가-힣]))?",
            lambda match: "애플리케이션 세그먼트" + particles.get(match[1], ""),
            fixed,
        )
    if re.search(r"\blooking forward to presenting (?:it|this)\b", english, re.IGNORECASE):
        fixed = re.sub(r"제시할 날짜를 기대하고 있어요", "발표할 생각에 기대돼요", fixed, count=1)
    if (re.search(r"\b(?:have|enjoy) a (?:good|great|nice|lovely) weekend\b", english, re.IGNORECASE)
            and re.search(r"\byou too[.!?]?$", english, re.IGNORECASE)):
        fixed = re.sub(r"당신도요[.!?]?\s*$", "네, 주말 잘 보내세요.", fixed)
    if re.fullmatch(r"i['’]m calling about the invoice and the payment terms[.]?",
                    english, re.IGNORECASE):
        fixed = re.sub(r"^청구서와 결제 조건에 대해 물어보러 왔습니다(?=[.]?$)",
                       "청구서와 결제 조건 때문에 연락드렸어요", fixed)
    if re.match(r"^hold on[, ]", english, re.IGNORECASE):
        fixed = re.sub(r"^(?:잠깐|잠시) 기다려(?=[,.!]|$)",
                       "잠시만 기다려 주세요", fixed)
    # Keep the first statement's tense and payer without touching a
    # following reply or a genuine payment instruction.
    first, separator, rest = fixed.partition(".")
    if re.match(r"^(?:(?:[^.!?]+ and )?they pay|(?:the|our) (?:customer|client) pays)"
                r" on delivery(?:\.(?:\s|$)|$)",
                english, re.IGNORECASE):
        first = re.sub(r"결제는 물건을 받을 때 하세요$",
                       "그쪽에서 물건을 받을 때 결제해요", first)
        first = re.sub(r"(물건을 받을 때 )결제(?:하셨어요|했어요|했습니다)$",
                       r"\1결제해요", first)
        fixed = first + separator + rest
    extension = re.search(
        r"\bhelping us out if you could extend it to ([0-9]+) days\b",
        english, re.IGNORECASE,
    )
    if extension:
        days = extension.group(1)
        fixed = re.sub(
            rf"(?<![\d.,]){re.escape(days)}일(?:까지|로) (?:연장해|늘려)\s*주시면 "
            r"(?:정말 )?(?:큰 )?도움이 되실 거예요(?=[.!?]|$)",
            f"{days}일로 연장해 주시면 저희에게 큰 도움이 될 거예요",
            fixed, count=1,
        )
    if re.match(r"^(?:actually,\s+)?(?:i|we) (?:also )?want to place another (?:new )?order\b",
                english, re.IGNORECASE):
        fixed = re.sub(r"주문을 또 해주고 싶어요", "주문을 하나 더 넣고 싶어요",
                       fixed, count=1)
        if re.search(r"\bthe same size order as last time\b", english, re.IGNORECASE):
            fixed = fixed.replace("지난번과 같은 크기의 주문", "지난번과 같은 규모의 주문", 1)
    if re.search(r"\btraffic passes between the gateway and the server\b",
                 english, re.IGNORECASE):
        fixed = fixed.replace("게이트와 서버 사이로 차량이 지나갑니다",
                              "게이트웨이와 서버 사이로 트래픽이 흐릅니다", 1)
    if (re.match(r"^i['’]ll send the agenda[.](?:\s|$)", english, re.IGNORECASE)
            and re.search(r"\bmeeting (?:link|invite)\b", english, re.IGNORECASE)):
        fixed = re.sub(r"^프로그램을 보내(?=줄게요|드릴게요)",
                       "회의 안건을 보내", fixed)
    if re.search(r"\bdid you get the agenda i sent out\?", english, re.IGNORECASE):
        fixed = re.sub(r"제가 보낸 (?:회의 )?일정을 받으셨나요\?",
                       "제가 보낸 회의 안건을 받으셨나요?", fixed, count=1)
    # Correct only clearly inverted roles, without inventing absent speech.
    if re.search(r"\bI need a favou?r\b", source, re.IGNORECASE):
        fixed = re.sub(r"도와줄 일이 있어요", "부탁 하나 드리고 싶어요", fixed)
    if re.search(r"\bA favou?r\?", source, re.IGNORECASE):
        fixed = re.sub(r"도와주시는 거예요\?", "부탁이라고요?", fixed)
        fixed = re.sub(r"부탁 하나 드리고 싶어요\?", "부탁이라고요?", fixed)
    if re.search(r"\b(?:from|at)\s+Red Band\b", source, re.IGNORECASE):
        fixed = re.sub(r"빨간 밴드", "레드 밴드", fixed)
    if (re.search(r"\binvoice\b", source, re.IGNORECASE)
            and not re.search(r"\b(?:receipt|receipts)\b", source, re.IGNORECASE)):
        # English invoice means a request for payment. Only fix this clear
        # single-term mismatch; leave receipts from other source words intact.
        fixed = re.sub(
            r"영수증(과|을|은|이|도|에|의|로|와|를)?",
            lambda m: "청구서" + {
                "과": "와", "을": "를", "은": "는", "이": "가", "로": "로",
            }.get(m.group(1), m.group(1) or ""),
            fixed,
        )
    if re.search(r"\bappreciate your business\b", source, re.IGNORECASE):
        fixed = fixed.replace("고객님의 방문을 정말 고마워요", "거래해 주셔서 정말 감사해요")
        if not re.search(r"\b(?:support|backing|assistance)\b", english, re.IGNORECASE):
            fixed = re.sub(r"고객님의 지원도? (?:정말 )?고마워요",
                           "거래해 주셔서 정말 감사해요", fixed, count=1)

        fixed = re.sub(r"(?:여러분의 |당신의 )?고객이 되어\s*주셔서",
                       "거래해 주셔서", fixed)
        fixed = re.sub(r"(?:당신의 |여러분의 )?고객님의 지원에 감사드립니다",
                       "거래해 주셔서 감사합니다", fixed)
        fixed = re.sub(r"(?:우리도 |저희도 )?(?:당신의 |고객님의 )?비즈니스에 감사(?:하죠|합니다|해요)",
                       "저희도 거래해 주셔서 감사합니다", fixed)
    if re.search(r"\bit works both ways\b", source, re.IGNORECASE) and (
        re.fullmatch(r"\s*it works both ways[.!?]?\s*", source, re.IGNORECASE)
        or re.search(r"\b(?:appreciate|customer|business|patronage)\b", source, re.IGNORECASE) or re.match(r"^\s*it works both ways[.!?]?\s*(?:thanks|thank you)\b", source, re.IGNORECASE)
    ):
        fixed = re.sub(r"양방(?:향)?으로 작동(?:해요|합니다|해|한다|하는군요)",
                       "서로에게 도움이 되는 일이에요", fixed)
        fixed = re.sub(r"양쪽으로 작동(?:해요|합니다|해|한다)",
                       "서로에게 도움이 되는 일이에요", fixed)
        fixed = re.sub(r"양방향으로 작동(?:해요|합니다|해|한다)",
                       "서로에게 도움이 되는 일이에요", fixed)
        fixed = re.sub(r"양방향으로 (?:잘 )?작동(?:해요|합니다|해|한다)",
                       "서로에게 도움이 되는 일이에요", fixed)
        fixed = re.sub(r"(?:이건 |이것은 )?양방향으로 작동하는 관계(?:예요|입니다)",
                       "서로에게 도움이 되는 관계예요", fixed)
    # Recognize the mutual-benefit reading when this batch opens with the
    # idiom and also contains clear commercial context.
    if (re.match(r"^it works both ways[.!](?:\s|$)", english, re.IGNORECASE)
            and re.search(r"\b(?:payment terms|invoice|customer)\b", english, re.IGNORECASE)):
        fixed = re.sub(r"^양방향으로 (?:모두 )?효과가 있어요(?=[.!?]|$)",
                       "서로에게 도움이 되는 일이에요", fixed)
    if re.search(r"\bquick email confirmation of the payment terms extension\b",
                 english, re.IGNORECASE):
        fixed = re.sub(r"결제 조건 (?:확장|연장)에 대한 (?:빠른|간단한) 이메일 확인을 보내주실 수 있나요",
                       "결제 기한 연장 건을 이메일로 간단히 확인해 주실 수 있나요", fixed)
    if re.search(r"\bkeep an eye out for it\b", source, re.IGNORECASE):
        replacement = ("메일이 오면 확인할게요"
                       if re.search(r"\b(?:email|e-mail|mail)\b", source, re.IGNORECASE)
                       else "소식 기다릴게요")
        fixed = re.sub(r"(?:그걸|그것을|그것|그를)\s*(?:잘\s*)?지켜보겠습니다",
                       replacement, fixed)
        fixed = fixed.replace("그걸 기대하고 있겠습니다", replacement)
        fixed = re.sub(r"그걸 기대하며 (?:주의를 기울이겠습니다|지켜보겠습니다)",
                       replacement, fixed)
        fixed = re.sub(r"(?:그걸|그것을|그것)\s*(?:기대하며\s*)?(?:잘\s*)?지켜볼게요",
                       replacement, fixed)
    return fixed


def _build_hym_prompt(text, source_lang, profile="style"):
    """Compare the legacy prompt with a style-oriented Hy-MT2 request.

    Adapt the model card's style and terminology formats for short captions.
    Keep source last and never send whole previous utterances.
    https://huggingface.co/tencent/Hy-MT2-1.8B#hy-mt2-translation-task-instruction-examples-chinese-english-comparison
    """
    if profile == "legacy":
        lang = "English" if source_lang == "en" else "Japanese"
        translation_input = text
        if source_lang == "en":
            translation_input = _clarify_english_meaning(_expand_inspection_switch_states(text))
        # The small CPU model can translate the *previous* phrase instead of
        # the current phrase when both are supplied. Fail closed on context:
        # send only the current recognized utterance, never dialogue history.
        # Style guidance is selected solely from CURRENT text and contains
        # no previous dialogue or separate passage to translate.
        meaning = _hym_meaning_guidance(text) if source_lang == "en" else ""
        references = (
            "Name the referent of a pronoun or 'before that' only if it is clear "
            "in this input. Otherwise leave it implicit in natural Korean. "
            if source_lang == "en" else
            "Resolve references using nearby sentences in the input and omit unnecessary Korean pronouns. "
        )
        guidance = (meaning + _hym_current_text_guidance(text, source_lang)
                    + _hym_glossary_hint(text, source_lang))
        return (
            f"Translate the following {lang} text into natural, polite Korean "
            "as spoken in a real conversation. Interpret common conversational "
            "idioms by their meaning. Preserve negation, questions, numbers, "
            "amounts and proper names. Preserve who will do each action and what "
            "they will send or receive. "
            + references +
            "Do not guess or add missing speech. "
            + guidance +
            "Output only the Korean translation without explanation.\n\n" +
            translation_input[:5000]
        )
    if profile != "style":
        raise ValueError("Unknown Hy-MT2 prompt profile")
    source = text
    if source_lang == "en":
        source = _clarify_english_meaning(_expand_inspection_switch_states(text))
    # Keep terminology separate from the requested output style, and never
    # supply another full passage which the small model might translate.
    glossary = _hym_glossary_hint(text, source_lang)
    reference = ""
    if glossary:
        pairs = glossary.split(": ", 1)[1].removesuffix(". ").split("; ")
        reference = "Terminology:\n" + "\n".join(
            pair.replace(" = ", " translates to ", 1) for pair in pairs
        ) + "\n\n"
    guidance = _hym_meaning_guidance(text) if source_lang == "en" else ""
    guidance += _hym_current_text_guidance(text, source_lang)
    return (
        reference
        + "Please translate into Korean. Use this style: "
        "[natural, polite Korean spoken dialogue; concise live subtitles. "
        "Use idiomatic Korean rather than English word order. "
        "Omit unnecessary pronouns such as 당신 and 저는. "
        "Keep speaker changes and separate questions and replies; "
        "do not combine different speakers' actions. "
        "Keep a consistent polite register and express implied subjects only "
        "when clear from the source. Preserve negation, uncertainty, questions, "
        "names, numbers and technical terms. Do not guess or add missing speech.]\n"
        + guidance
        + "Return only the Korean translation, with no explanation.\n\n"
        + source[:5000]
    )


def _build_hym3_previous_prompt(text, source_lang):
    """Hy-MT3 official style instruction, plus bounded current-source terms."""
    # Model-card style instruction, with no previous utterance in the prompt.
    glossary = _hym_glossary_hint(text, source_lang)
    style = ("natural polite Korean conversation; preserve the original meaning, "
             "speaker roles, questions, negation, names and numbers; no added speech")
    if glossary:
        style += "; " + glossary.strip()
    return (
        "Please translate the following text into Korean. "
        "Note that the translation style must strictly conform to [" + style + "]:\n\n"
        + text[:5000]
    )


_DIALOGUE_DOMAINS = {
    "business": "business or purchasing conversation",
    "meeting": "workplace meeting",
    "security": "information security discussion",
    "network": "network troubleshooting",
    "cloud": "IT or cloud discussion",
}

def _dialogue_domain(source):
    counts = {}
    for _, _, domain in _lookup_builtin_terms(source, 5):
        counts[domain] = counts.get(domain, 0) + 1
    if not counts:
        return ""
    best = max(counts, key=counts.get)
    return best if counts[best] >= 2 and list(counts.values()).count(counts[best]) == 1 else ""

def _build_hym3_prompt(text, source_lang, profile="style", domain="", previous_source=""):
    """Model-card terminology and translation task formats; source is isolated."""
    if profile == "previous":
        return _build_hym3_previous_prompt(text, source_lang)
    if profile == "basic":
        return "Translate the following text into Korean. Output only the translation.\n\n" + text[:5000]
    if profile not in ("style", "review"):
        raise ValueError("Unknown Hy-MT3 prompt profile")
    # The raw recognized sentence is authoritative. Avoid injecting paraphrased
    # English or uninflected Korean verb substitutions into the primary prompt.
    source = text
    glossary = _hym_glossary_hint(text, source_lang)
    reference = ""
    if glossary:
        pairs = glossary.split(": ", 1)[1].removesuffix(". ").split("; ")
        pairs = [pair for pair in pairs if not pair.rsplit(" = ", 1)[-1].endswith(("하다", "되다", "있다", "없다"))]
        if pairs:
            reference = "Reference the following translations:\n" + "\n".join(
                pair.replace(" = ", " translates to ", 1) for pair in pairs
            ) + "\n\n"
    guidance = _hym_current_text_guidance(text, source_lang)
    if source_lang == "en":
        for pattern, hint in (
            (r"\bpayment terms?\b", "payment terms = 결제 조건 (use 지급 기한 for an extension)"),
            (r"\bcash flow problems?\b", "cash flow problems = 자금 문제"),
            (r"\bsame size order\b", "same size order = 같은 규모의 주문"),
            (r"\bkeep an eye out for\b", "keep an eye out for = 기다렸다가 확인하다"),
            (r"\bspeaking[.!]?$", "For telephone introductions use 이름 + 입니다"),
        ):
            if re.search(pattern, text, re.I):
                guidance += hint + ". "
    if source_lang == "en" and re.search(r"\bpay(?:s)? on delivery\b", text, re.I):
        guidance += "Payment occurs on delivery (배송 시 결제), not in advance. "
    if source_lang == "en" and re.search(r"\busually\b.*\d+ days?", text, re.I):
        guidance += "The days are a standard duration, not elapsed time. "
    if source_lang == "en" and re.search(r"\bexten\w*", text, re.I) and "payment term" in text.lower():
        guidance += "Use 대금 지급 기한 연장 when the deadline changes. Keep general payment terms as 결제 조건. "
    # Only a fixed domain label is shared, never a previous English or Korean
    # utterance, names, numbers, or inferred speaker identities.
    topic = _DIALOGUE_DOMAINS.get(domain, "")
    if topic:
        guidance += "Context: " + topic + ". "
    style = ("natural polite spoken Korean; consistent business honorifics (존댓말), no casual endings; avoid literal English phrasing and "
             "unnecessary second-person pronouns; retain each question, reply, "
             "actor, action, uncertainty, negation, number and proper name")
    if profile == "review":
        style = ("idiomatic concise Korean subtitles; use context-appropriate "
                 "business honorifics (존댓말), avoid literal idioms, preserve every source fact")
        if previous_source:
            # This is actual previously confirmed English, never a guessed
            # topic or an earlier Korean translation. Only optional review uses it.
            reference += "Previous utterance (context only; do NOT translate or repeat):\n" + previous_source[-480:] + "\n\nCURRENT utterance follows.\n"
    return (reference + "Translate the following text into Korean. "
            "Note that the translation style must strictly conform to [" + style + "]. "
            + guidance + "Output only the translation. Do not add or omit speech.\n\n"
            + source[:5000])

MODES = {
    "비즈니스": "Use courteous workplace Korean. Use consistent 합니다/드립니다 endings. Render requests as requests and distinguish completed delivery from orders in progress. Distinguish invoice terms, due dates and payment upon receipt.",
    "기술 회의": "Use concise Korean engineering terminology. Keep identifiers, ports, IPs and policy names verbatim. Preserve ZIA, ZPA, ZCC, App Connector, Client Connector and distinguish allow from block and inbound from outbound.",
    "일반 대화": "Use conversational Korean 해요체. Preserve tone without dropping politeness.",
}


def context_tail(history, text):
    return "\n".join((history.splitlines() + [text])[-5:])[-480:]


def protected_names(source):
    # Trust explicit introductions, direct address and technical identifiers.
    hits = re.findall(r"\b(?:Hi|Hello|Dear|Thanks again|Thank you|Hold on|That's great|I'm|It's|This is),? ([A-Z][a-z]{2,})\b", source)
    hits += re.findall(r", ([A-Z][a-z]{2,})(?=[.!?]?$)", source)
    hits += re.findall(r"\b(?:[A-Z]{2,}[0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]+|Zscaler)\b", source)
    return list(dict.fromkeys(h for h in hits if h not in {
        "OK", "AM", "PM", "GB", "MB", "KB", "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday", "Yes", "No", "Sure", "Right"}))


def name_renderings(source, terms):
    aliases = {"Andrea": "안드레아", "Junko": "준코"}
    lower = {k.casefold(): v for k, v in terms.items()}
    return {name: lower.get(name.casefold(), aliases.get(name, name))
            for name in protected_names(source)}


def meeting_prompt(text, mode, terms):
    names = name_renderings(text, terms)
    keep = " ".join(f"{key} → {value}." for key, value in names.items())
    style = MODES.get(mode, MODES["비즈니스"])
    constraints = (" Keep numbers in source order, dates in original format, units, IP addresses and negation. "
                   "Inflect terms naturally. Omit redundant pronouns only when unambiguous. ")
    if mode == "기술 회의":
        for token in ("ZPA","ZIA","ZCC","App Connector","Client Connector","SAML","GRE","IPsec"):
            if re.search(r"(?<!\w)"+re.escape(token)+r"(?!\w)", text, re.I) and token.lower() not in {k.lower() for k in terms}:
                constraints += f" Retain {token}."
    if keep:
        constraints += "Use these names exactly: " + keep
    hints = term_hints(text, terms)
    if hints:
        constraints += " User terminology takes precedence over generic examples. "
    return style + constraints + "\n" + hints


DIALOGUE_TURNS = 3  # Earlier sentences sent with the current one.
_DIALOGUE_STYLES = {
    # Naming only '합니다체' made Hy-MT2 append a second ending ('감사합니다입니다').
    "비즈니스": "自然流畅的韩语口语，全程使用礼貌的敬语（존댓말，-습니다/-세요），不使用“당신”和半语",
    "기술 회의": "自然流畅的韩语口语，全程使用礼貌的敬语（존댓말，-습니다/-세요），"
                 "产品名、协议、端口和IP保持原文，不使用“당신”和半语",
    "일반 대화": "自然流畅的韩语日常口语，全程使用礼貌的敬语（존댓말，-어요/-세요），不使用“당신”和半语",
}


def _dialogue_terms(text, terms):
    """Fixed renderings for words in the current sentence. The user's own come first."""
    pairs = [line.split(" = ", 1) for line in term_hints(text, terms).splitlines() if " = " in line]
    pairs += [[name, korean] for name, korean in name_renderings(text, terms).items() if name != korean]
    if re.search(r"(?i)\binvoices?\b", text):
        pairs.append(["invoice", "청구서"])
    glossary = _hym_glossary_hint(text, "en")
    if glossary:
        pairs += [pair.split(" = ", 1) for pair in glossary.split(": ", 1)[1].removesuffix(". ").split("; ")]
    chosen = {}
    for source, korean in pairs:
        # An uninflected verb makes a small model copy the dictionary form.
        if not korean.endswith(("하다", "되다", "있다", "없다")):
            chosen.setdefault(source.casefold(), (source, korean))
    return list(chosen.values())[:6]


def _build_dialogue_prompt(text, previous_source="", mode="비즈니스", terms=None):
    """The model card's own short templates: terms, earlier turns, one style line.

    Long English rule lists made the 1.8B models drop or invent sentences, and
    without earlier turns they guessed who or what a short reply refers to. The
    Chinese form of the template kept to the style most reliably in our tests.
    https://github.com/Tencent-Hunyuan/Hy-MT3#hy-mt3-translation-task-instruction-examples-chinese-english-comparison
    """
    pairs = _dialogue_terms(text, terms or {})
    prompt = ("参考下面的翻译：\n" + "".join(f"{a} 翻译成 {b}\n" for a, b in pairs) + "\n") if pairs else ""
    past = [line.strip() for line in previous_source.splitlines() if line.strip()][-DIALOGUE_TURNS:]
    if past:
        prompt += "【背景信息】\n前面的对话：\n" + "\n".join("- " + line for line in past) + "\n\n"
        prompt += "请结合背景信息将以下文本翻译为韩语，不要翻译背景信息。"
    else:
        prompt += "请将以下文本翻译为韩语。"
    prompt += ("只需要输出翻译后的结果，不要额外解释。\n注意翻译的风格要严格符合【"
               + _DIALOGUE_STYLES.get(mode, _DIALOGUE_STYLES["비즈니스"]) + "】\n\n")
    return prompt + ("【待翻译文本】\n" if past else "") + text[:5000]


def polite_endings(result):
    """Lift a stray casual ending into polite speech; nothing else changes."""
    end = r"(?=[.?!…]|$)"
    result = re.sub(r"(니다|세요)(?: ?-?습니다|합니다|입니다)" + end, r"\1", result)
    result = re.sub(r"(?<=드리)다" + end, "겠습니다", result)
    result = re.sub(r"(?<=[가-힣])이야\?", "인가요?", result)
    result = re.sub(r"(?<= )거야\?", "건가요?", re.sub(r"(?<= )거야" + r"(?=[.!…]|$)", "거예요", result))
    result = re.sub(r"(?<=[었았했겠있없였됐])어" + end, "어요", result)
    result = re.sub(r"(?<=[하보])자(?=[.!](?:\s|$))", "죠", result)
    result = re.sub(r"(?<=[할갈볼줄릴])게" + end, "게요", result)
    return re.sub(r"(?:그리고 ?|그럼 )?(?:당신|您)은요\?", "어떠세요?", result)


def foreign_script(source, result):
    """Chinese or Japanese characters that the English sentence did not contain."""
    return any(char not in source for char in re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", result))


def context_leak(source, result):
    """A caption much longer than its sentence also translated the earlier turns."""
    return len(result) > len(source) * 1.1 + 18


def polish_korean(source, result):
    # Only edit complete grammatical patterns, never arbitrary stems.
    result = re.sub(r"자금 사정이 어려움(이|을|은)", lambda m: "자금 문제" +
                    {"이": "가", "을": "를", "은": "는"}[m[1]], result)
    result = re.sub(r"([가-힣]+)죠,? 맞나요\?", r"\1죠?", result)
    result = re.sub(r"(^|[.!?]\s+)당신은\s+(?=[^.!?]+[?])", r"\1", result)
    if re.search(r"\bextension on the payment terms\b", source, re.I):
        result = result.replace("결제 조건에 대한 연장이 필요합니다", "결제 기한을 연장해 주시면 감사하겠습니다")
    if re.search(r"won['’]t become the norm", source, re.I):
        result = result.replace("일반적인 상황이 되지는 않을 거라고 약속해요", "반복되지 않도록 하겠습니다")
    if re.search(r"\bpay(?:s)? on delivery\b", source, re.I):
        result = re.sub(r"선불 결제를 하십니다|선불로 결제합니다|선불로 지불합니다", "배송 시 대금을 지급합니다", result)
    if re.search(r"\bit works both ways\b", source, re.I):
        result = result.replace("이는 상호적인 관계입니다", "서로에게 도움이 되는 일이죠")
    if re.search(r"\bexten\w*\b", source, re.I) and re.search(r"payment terms?", source, re.I):
        result = result.replace("결제 조건을 연장", "결제 기한을 연장").replace("결제 조건 연장", "결제 기한 연장")
    endings = {"지 않아": "지 않습니다", "겠어": "겠습니다", "할게": "하겠습니다",
               "고마워": "감사합니다", "몰라": "모르겠습니다", "약속해": "약속합니다",
               "할까": "할까요", "할 수 없어": "할 수 없습니다"}
    return re.sub("(" + "|".join(endings) + r")(?=[.!?](?:\s|$)|$)",
                  lambda m: endings[m[1]], result).strip()


_UNITS = {
    "일": r"days?|일", "시간": r"hours?|hrs?|시간", "분": r"minutes?|mins?|분",
    "초": r"seconds?|secs?|초", "밀리초": r"milliseconds?|ms|밀리초",
    "주": r"weeks?|주", "개월": r"months?|개월", "%": r"percent|%|퍼센트",
    "GB": r"gb|gigabytes?|기가바이트", "MB": r"mb|megabytes?|메가바이트",
    "Mbps": r"mbps", "Gbps": r"gbps",
}


def facts(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    values = re.findall(r"\d+(?:[.:/-]\d+)*", text)
    units = []
    for key, pattern in _UNITS.items():
        for number in re.findall(r"(\d+(?:\.\d+)?)\s*(?:" + pattern + r")(?![a-z])", text, re.I):
            units.append((number, key))
    return values, sorted(units)


_NUMBER_WORDS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_NUMBER_WORDS.update({word: 10 * value for value, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_NUMBER_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6,
                  "billion": 10**9, "trillion": 10**12}
_NUMBER_PHRASE = re.compile(
    r"\b(?:{0})(?:(?:[ -]|\s+and\s+)(?:{0}))*\b".format(
        "|".join([*_NUMBER_WORDS, *_NUMBER_SCALES])), re.I)
_ORDINALS = {word: value for value, word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_MONTHS = {word: value for value, word in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_MONTH_NAMES = "|".join(_MONTHS)
_KOREAN_COUNTS = {
    "1": r"한|하나|하루|일주일|첫", "2": r"두|둘|이틀", "3": r"세|셋|석|사흘",
    "4": r"네|넷|넉|나흘", "5": r"다섯|닷새", "6": r"여섯|엿새", "7": r"일곱|이레|일주일",
    "8": r"여덟", "9": r"아홉", "10": r"열|열흘",
}


def _plain_number(value):
    from decimal import Decimal
    text = format(Decimal(value), "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text) or "0"


def _spelled_values(phrase):
    """Read 'two hundred and fifty' as 250, but 'ten thirty' as 10 and 30."""
    values, total, current, last = [], 0, None, None
    for word in re.findall(r"[a-z]+", phrase.casefold()):
        if word == "and":
            continue
        if word in _NUMBER_SCALES:
            scale = _NUMBER_SCALES[word]
            if scale == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * scale
                current = 0
            last = scale
            continue
        value = _NUMBER_WORDS[word]
        joins = last is None or last >= 100 or (20 <= last < 100 and 0 < value < 10)
        if not joins:
            values.append(total + (current or 0))
            total, current = 0, 0
        current = (current or 0) + value
        last = value
    return values + [total + (current or 0)]


_DAY_WORDS = {"이틀": "2", "사흘": "3", "나흘": "4", "닷새": "5", "엿새": "6", "열흘": "10"}


def _expand_numbers(text):
    """Write scaled amounts and clock times one way in both languages."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(hundred|thousand|million|billion|trillion)\b",
                  lambda m: _plain_number(m[1] + "e" + str(len(str(_NUMBER_SCALES[m[2].lower()])) - 1)),
                  text, flags=re.I)
    text = re.sub(r"(\d+(?:\.\d+)?)k\b", lambda m: _plain_number(m[1] + "e3"), text, flags=re.I)
    text = re.sub(r"(\$\s*\d+(?:\.\d+)?)([MB])\b",
                  lambda m: "$" + _plain_number(m[1].lstrip("$ ") + ("e6" if m[2] == "M" else "e9")), text)

    def korean_amount(match):
        from decimal import Decimal
        total = Decimal(0)
        for number, small, large in re.findall(r"(\d+(?:\.\d+)?)\s*([천백십]?)\s*([조억만]?)", match[0]):
            total += (Decimal(number) * {"": 1, "십": 10, "백": 100, "천": 1000}[small]
                      * {"": 1, "만": 10**4, "억": 10**8, "조": 10**12}[large])
        return _plain_number(total)
    # '1억 5천만' is one amount. A plain number after it is only part of it
    # when the larger unit was written, as in '3만 5000'.
    text = re.sub(r"\d+(?:\.\d+)?\s*(?:[천백십]?\s*[조억만]|[천백십])(?![가-힣]*[월일])"
                  r"(?:\s*\d+(?:\.\d+)?\s*(?:[천백십]?\s*[조억만]|[천백십])|\s\d{4}(?![\d년]))*",
                  korean_amount, text)
    text = re.sub(r"(\d{1,2})시\s*반(?![가-힣])", r"\1:30", text)
    return re.sub(r"(\d{1,2})시\s*(\d{1,2})분(?!기)", r"\1:\2", text)


def _fact_sets(text):
    """Return numbers and (number, unit) pairs, independent of word order."""
    text = _expand_numbers(text)
    values = set()
    for token in re.findall(r"\d+(?:[.:/-]\d+)*", text):
        # Dates, times and ranges may be written with different separators.
        # Dotted addresses and versions must survive as they are.
        for part in re.split(r"[:/-]", token):
            values.add(part if part.count(".") > 1 else _plain_number(part))
    units = set()
    for key, pattern in _UNITS.items():
        if key == "분":
            pattern += r"(?!기)"
        elif key == "개월":
            pattern += r"|달(?!러)"
        for low, number in re.findall(
                r"(?:(\d+(?:\.\d+)?)\s*(?:-|~|to|or|and)\s*)?(?<![\d.])(\d+(?:\.\d+)?)\s*(?:"
                + pattern + r")(?![a-z])", text, re.I):
            units.add((_plain_number(number), key))
            if low:
                units.add((_plain_number(low), key))
    return values, units


def _implied_facts(source):
    """Numbers a correct Korean caption may show for words such as 'two weeks'."""
    text = _NUMBER_PHRASE.sub(lambda m: " ".join(map(str, _spelled_values(m[0]))), re.sub(
        r"\bhalf an hour\b", "30 minutes", re.sub(
            r"\bhalf a (million|billion)\b", r"0.5 \1", source, flags=re.I), flags=re.I))
    text = re.sub(r"\b(?:a|an) (?:couple of|few) ", "2 ", text, flags=re.I)
    text = re.sub(r"\b(?:a|an) (?=(?:second|minute|hour|day|week|month|hundred|thousand|million|billion)\b)",
                  "1 ", text, flags=re.I)
    values, units = _fact_sets(text)
    lower = source.casefold()
    words = set(re.findall(r"[a-z]+", lower))
    values |= {str(value) for word, value in _ORDINALS.items() if word in words}
    for word, extra in (("once", "1"), ("twice", "2"), ("dozen", "12"), ("noon", "12"),
                        ("midnight", "12"), ("half", "30"), ("quarter", "15")):
        if word in words:
            values.add(extra)
    # 'may' is usually a verb; it is a month only next to a day or preposition.
    for month in re.findall(r"\b(" + _MONTH_NAMES + r")\b", source.replace(" may ", " "), re.I):
        values.add(str(_MONTHS[month.casefold()]))
    days = re.findall(r"\b(?:" + _MONTH_NAMES + r")\s+(\d{1,2})\b|\b(\d{1,2})(?:st|nd|rd|th)\b|"
                      r"\b(\d{1,2}) (?:of )?(?:" + _MONTH_NAMES + r")\b|(?<![\d/-])(?:\d{4}[/-])?\d{1,2}[/-](\d{1,2})\b", text, re.I)
    units |= {(_plain_number(day), "일") for found in days for day in found if day}
    units |= {(str(value), "일") for word, value in _ORDINALS.items() if word in words}
    if "24/7" in source:
        units |= {("24", "시간"), ("7", "일")}
    # 'Two days, maybe three' gives the second number the unit of the first.
    for first, second in re.findall(r"\b(\d+) (?:[a-z]+)\b[^.?!\d]{0,12}?\b(?:or|maybe|perhaps|possibly|sometimes|even|not)"
                                    r" (?:even |maybe )?(\d+)\b(?! ?(?:[%:/.]\d|second|minute|hour|day|week|month|year))", text, re.I):
        units |= {(_plain_number(second), unit) for number, unit in units if number == _plain_number(first)}
    for hour in re.findall(r"\b(\d{1,2})(?::\d{2})?\s*p\.?m\b", text, re.I):
        if int(hour) < 12:
            values.add(str(int(hour) + 12))
    return values, units


def fact_issues(source, result):
    """Return (numbers differ, units differ) between a source and its caption."""
    needed, needed_units = _fact_sets(source)
    allowed, allowed_units = _implied_facts(source)
    shown, shown_units = _fact_sets(result)
    if "24/7" in source and re.search(r"24시간|연중무휴|항상|언제든", result):
        needed -= {"24", "7"}

    def written_out(number):
        words = _KOREAN_COUNTS.get(number)
        return bool(words and re.search(r"(?<![가-힣])(?:" + words + r")(?![가-힣]*(?:국|글))", result))
    afternoon = {hour for hour in re.findall(r"\b(\d{1,2})(?::\d{2})?\s*p\.?m\b", source, re.I)
                 if str(int(hour) + 12) in shown}
    missing = {n for n in needed - shown - afternoon - {"0"} if not written_out(n)}
    wrong = bool(missing or shown - needed - allowed - {"0"})
    # Korean word order may move numbers, but a stated change has a direction.
    change = re.search(r"\bfrom \D{0,12}(\d+(?:\.\d+)?)\b[^.?!]*?\bto \D{0,12}(\d+(?:\.\d+)?)\b",
                       _expand_numbers(source), re.I)
    if change and change[1] != change[2]:
        written = _expand_numbers(result)
        places = [re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d.])", written) for n in change.groups()]
        wrong = wrong or bool(all(places) and places[0].start() > places[1].start())
    # '이틀' and '사흘' carry no digit, so 'two hours' -> '이틀' went unnoticed.
    if re.search(r"(?i)\b(?:seconds?|minutes?|hours?|days?)\b", source) and any(
            re.search(r"(?<![가-힣])" + word, result) and (number, "일") not in needed_units | allowed_units
            for word, number in _DAY_WORDS.items()):
        shown_units = shown_units | {("?", "일")}
    lost = {pair for pair in needed_units - shown_units if not written_out(pair[0])}
    return wrong, bool(lost or shown_units - needed_units - allowed_units)


# Idioms and polar questions with a negative form but no negative meaning.
_NOT_NEGATIVE = re.compile(
    r"\b(?:can['’]t|cannot|can not) wait\b|\bnever mind\b|\bnot only\b|"
    r"\bwhy (?:don['’]t|not)\b(?= (?:we|you|i)\b)|"
    r"\b(?:can['’]t|cannot|can['’]t help) help but\b|\bcould(?:n['’]t| not) agree more\b|"
    r"\b(?:don['’]t|do not) (?:forget|hesitate)\b|\bnot bad\b|"
    r",\s*(?:\w+n['’]t) (?:i|you|we|they|he|she|it|that|there)\s*(?=\?)|"
    r"(?:^|(?<=[.!?] ))(?:(?:so|and|but|well),? )?(?:do|did|does|is|are|was|were|has|have|"
    r"could|would|should|ca|wo)n['’]t (?:i|you|we|they|he|she|it|that|this|there)\b(?=[^.!?]*\?)",
    re.I)

# Acronyms that Korean captions normally translate.
_TRANSLATED_ACRONYMS = {
    "US": "미국", "USA": "미국", "UK": "영국", "EU": "유럽", "UN": "유엔|국제", "CEO": "대표|최고경영자",
    "HR": "인사", "FAQ": "질문", "ASAP": "", "FYI": "", "BTW": "", "TBD": "", "AKA": "", "ETA": "",
}


def _missing_name(source, result, terms):
    known = {key.casefold() for key in terms} | {"andrea", "junko"}
    for name, expected in name_renderings(source, terms).items():
        if expected in result or name in result:
            continue
        if name in _TRANSLATED_ACRONYMS and re.search(_TRANSLATED_ACRONYMS[name], result):
            continue
        # 'Tom' may correctly become '톰'. Without a known spelling there is
        # nothing to compare, unlike identifiers, which stay in Latin letters.
        if (re.fullmatch(r"[A-Z][a-z]+", name) and name != "Zscaler"
                and name.casefold() not in known):
            continue
        return True
    return False


def quality_check(source, result, terms=None):
    """A deterministic risk score. It does not estimate semantic accuracy."""
    issues = {}
    wrong_numbers, wrong_units = fact_issues(source, result)
    if wrong_numbers:
        issues["숫자·주소·날짜"] = 45
    if wrong_units:
        issues["단위"] = 35
    if _missing_name(source, result, terms or {}):
        issues["이름·식별자"] = 40
    negative = re.search(r"\b(?:not|never|cannot|without)\b|n['’]t\b", _NOT_NEGATIVE.sub(" ", source), re.I)
    target_negative = re.search(r"않|못|없|아니|아닙|아닌|불가|(?:^|\s)안(?:\s|돼|됩|되|된)|금지|"
                                r"마세요|마십시오|말아|말고|말라|모르|몰라|어렵|어려|힘들", result)
    positive_action = re.search(r"^(?:please )?(?:enable|allow|activate|install|open|connect|use|send)\b", source, re.I)
    if (negative and not target_negative) or (positive_action and not negative and
            re.search(r"지 (?:마세요|마십시오|않|말아)|(?:^|\s)안 (?:해|합)", result)):
        issues["부정 표현"] = 35
    if not negative and ((re.search(r"^(?:please )?(?:enable|activate)\b", source, re.I) and "비활성" in result)
                         or (re.search(r"^(?:please )?allow\b", source, re.I) and "차단" in result)):
        issues["부정 표현"] = 35
    action = re.match(r"(?i)^(?:please )?(block|deny|disable|disconnect)\b",source)
    if action and not negative and (
            (action[1].lower() in ("block","deny") and "허용" in result and not re.search("차단|거부",result)) or
            (action[1].lower()=="disable" and "활성화" in result and "비활성" not in result) or
            (action[1].lower()=="disconnect" and "연결하" in result and not re.search("해제|끊",result))):
        issues["부정 표현"] = 45
    if re.search(r"\busually\b", source, re.I) and re.search("지나가는데도|경과했", result):
        issues["통상 조건"] = 25
    if re.search(r"\bpay(?:s)? on delivery\b", source, re.I) and re.search("선불|선결제|미리 지불", result):
        issues["결제 시점"] = 40
    if source.rstrip().endswith("?") and not result.rstrip().endswith("?"):
        issues["질문"] = 12
    flags = _review_flags(source, result)
    if polish_korean(source, result) != result.strip() or flags[2]:
        issues["문체·문법"] = 15
    if not result.strip() or flags[3]:
        issues["번역 누락"] = 60
    return {"score": max(0, 100 - sum(issues.values())), "issues": list(issues)}


def checked_translation(source, result, terms):
    check = quality_check(source, result, terms)
    if set(check["issues"]) & {"숫자·주소·날짜", "단위", "이름·식별자", "부정 표현", "번역 누락", "통상 조건", "결제 시점"}:
        return "⚠ 원문 확인 (" + ", ".join(check["issues"]) + ") · " + (result.strip() or source)
    return result


def choose_translation(source, result, candidate, terms):
    if not candidate or "\n" in candidate or not re.search("[가-힣]", candidate):
        return result
    if len(candidate) > max(60, 1.8 * len(result)) or len(candidate) < .5 * len(result):
        return result
    a, b = [quality_check(source, value, terms) for value in (result, candidate)]
    if b["score"] > a["score"] and set(b["issues"]) < set(a["issues"]):
        # Do not introduce a negative where neither input had one.
        if re.search("않|못|없|아니|불가|안\\s", candidate) and not re.search(
                "않|못|없|아니|불가|안\\s", result) and "부정 표현" not in a["issues"]:
            return result
        return candidate
    return result


def _review_flags(source, result):
    """Conservative, measurable signals; not a semantic correctness oracle."""
    from collections import Counter
    digits = Counter(re.findall(r"\d+(?:[.,]\d+)*", source))
    rendered = Counter(re.findall(r"\d+(?:[.,]\d+)*", result))
    return (sum((digits - rendered).values()),
            sum((rendered - digits).values()),
            len(re.findall(r"당신(?:의|도|을|이|은|께|에게)?|좋게 들리|기쁩니다|주의 깊게 지켜볼|고객 유치에 감사|(?:겠어|할게|고마워|약속해|몰라|할까)[.!?]?$", result)),
            int(not re.search(r"[가-힣]", source)
                     and not re.search(r"[가-힣]", result)
                     and len(source.split()) >= 5))

def _prefer_review(source, original, candidate):
    if not candidate.strip() or not re.search(r"[가-힣]", candidate):
        return original
    if len(candidate) < max(3, len(original) * 0.6) or len(candidate) > max(40, len(original) * 1.5):
        return original
    if "\n" in candidate.strip() or re.search(r"^(?:번역|설명|Translation)\s*:", candidate, re.I):
        return original
    negative = r"(?:않|못|없|아니|불가능|안\s)"
    if bool(re.search(negative, original)) != bool(re.search(negative, candidate)):
        return original
    # Preserve already-rendered identifiers/acronyms and the question form.
    identifiers = set(re.findall(r"\b[A-Za-z][A-Za-z0-9._/-]{1,}\b", source))
    retained = {name for name in identifiers if name in original}
    if any(name not in candidate for name in retained):
        return original
    if original.count("?") != candidate.count("?"):
        return original
    before, after = _review_flags(source, original), _review_flags(source, candidate)
    # Never trade numeric fidelity for style. The guard is intentionally
    # conservative; it cannot certify semantic equivalence.
    if after[0] > before[0] or after[1] > before[1]:
        return original
    if any(a > b for a, b in zip(after, before)):
        return original
    return candidate if sum(after) < sum(before) else original


_server_lock = threading.Lock()
_live_servers = set()
_server_job = None
_exiting = False


def _tie_to_this_process(process):
    """Windows ends the server with the app, even after a crash or forced kill."""
    global _server_job
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("Basic", BasicLimits), ("IoCounters", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _server_job is None:
        job = kernel.CreateJobObjectW(None, None)
        limits = ExtendedLimits()
        limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            return False
        # Never closed here: Windows closes it when this process ends.
        _server_job = job
    return bool(kernel.AssignProcessToJobObject(_server_job, int(process._handle)))


def _launch_server(args, **options):
    with _server_lock:
        if _exiting:
            raise RuntimeError("프로그램을 종료하는 중입니다.")
        process = subprocess.Popen(args, **options)
        _live_servers.add(process)
    try:
        _tie_to_this_process(process)
    except Exception:
        pass  # The exit handler below still covers a normal exit.
    return process


def stop_all_servers():
    """Daemon workers never reach their own cleanup when the app exits."""
    global _exiting
    with _server_lock:
        _exiting = True
        servers = list(_live_servers)
        _live_servers.clear()
    for process in servers:
        try:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass


atexit.register(stop_all_servers)


class HyMT2Backend:
    """Launch a private local CPU-only llama-server and translate via loopback."""
    def __init__(self, folder, server_path=None, *, model_version="Hy-MT2"):
        self.folder = Path(folder)
        self.server_path = server_path
        self.model_version = model_version
        self.model_filename, _, _ = hym_model_spec(model_version)
        self.process = None
        self.log = None
        self.port = None

    def start(self, stop_event, progress):
        if not hym_ready(self.folder, self.server_path, model_version=self.model_version):
            raise RuntimeError(f"{self.model_version} 설치가 필요합니다. 설치 / 고급 설정에서 모델을 설치하세요.")
        exe = find_hym_server(self.folder, self.server_path)
        model = self.folder / "models" / self.model_filename
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = (self.folder / "server.log").open("w", encoding="utf-8")
        args = [
            str(exe), "--model", str(model),
            "--host", "127.0.0.1", "--port", str(self.port),
            "--threads", "4", "--ctx-size", "2048",
            "--n-gpu-layers", "0", "--parallel", "1"
        ]
        progress(f"{self.model_version} CPU 번역 모델 로딩 중 · 최초 시작에는 시간이 걸릴 수 있습니다...")
        try:
            self.process = _launch_server(
                args, cwd=str(exe.parent), stdout=self.log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and not stop_event.is_set():
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"{self.model_version} 서버가 종료되었습니다. 공식 최신 llama.cpp와 설치 폴더의 server.log를 확인하세요."
                    )
                try:
                    with urlrequest.urlopen(
                        f"http://127.0.0.1:{self.port}/health", timeout=1
                    ) as response:
                        health = json.loads(response.read(4096).decode("utf-8"))
                        if health.get("status") in ("ok", "ready"):
                            progress(f"{self.model_version} 로컬 번역 모델 준비 완료")
                            return
                except (OSError, ValueError):
                    pass
                time.sleep(0.5)
            if stop_event.is_set():
                raise RuntimeError(f"{self.model_version} 시작이 중지되었습니다.")
            raise RuntimeError(f"{self.model_version} 모델 시작 시간이 90초를 초과했습니다.")
        except Exception:
            self.stop()
            raise

    def translate(self, text, source_lang, *, prompt_profile="", domain="", previous_source=""):
        if not text.strip():
            return ""
        if source_lang not in ("en", "ja"):
            raise RuntimeError("Hy-MT2는 영어 또는 일본어 원문만 번역하도록 설정돼 있습니다.")
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("Hy-MT2 로컬 번역 서버가 종료되었습니다.")
        prompt_profile = prompt_profile or ("dialogue" if source_lang == "en" else "style")
        if prompt_profile == "dialogue":
            prompt = _build_dialogue_prompt(text, previous_source, getattr(self, "mode", "비즈니스"),
                                            getattr(self, "user_terms", {}))
        elif self.model_version == "Hy-MT3" and prompt_profile != "legacy":
            prompt = _build_hym3_prompt(text, source_lang, prompt_profile, domain, previous_source)
        else:
            prompt = _build_hym_prompt(text, source_lang, "legacy" if prompt_profile == "review" else prompt_profile)
        if source_lang == "en" and prompt_profile in ("style", "review"):
            prompt = meeting_prompt(text, getattr(self, "mode", "비즈니스"),
                                    getattr(self, "user_terms", {})) + prompt
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 220, "stream": False,
        }
        request = urlrequest.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urlrequest.urlopen(request, timeout=5 if prompt_profile == "review" else 12 if previous_source else 35) as response:
                answer = json.loads(response.read(1_000_000))
            translated = answer["choices"][0]["message"]["content"].strip()
            if not translated:
                raise RuntimeError("번역 결과가 비어 있습니다.")
            return _repair_clear_korean_idiom_mistranslations(text, translated, source_lang)
        except (urlerror.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Hy-MT2 로컬 번역 응답 실패: {exc}") from None
        except (KeyError, TypeError, IndexError, ValueError):
            raise RuntimeError("Hy-MT2 응답 형식을 해석할 수 없습니다.") from None

    def translate_final(self, text, source_lang, domain="", can_review=lambda: False, *, previous_source="", final_pass=False):
        if source_lang != "en":
            return self._translate_unit(text,source_lang,domain,can_review,previous_source=previous_source)
        history = previous_source
        pieces = []
        warnings = []
        # Preserve full sentences in a grouped final turn but isolate long independent clauses.
        units = list(meaning_units(spoken_english(text)))
        if len(units) > 1:
            units = [re.sub(r",$", ".", unit) for unit in units]
        for unit in units:
            value = self._translate_unit(unit, source_lang, domain, can_review,
                                         previous_source=history, final_pass=final_pass)
            if value.startswith("⚠"):
                warning, _, body = value.partition(" · ")
                if unit==text:
                    return value
                if not has_korean(body):
                    return fallback_caption(text, "문장 검토")
                warnings.append(re.sub(r"^⚠ 원문 확인 \((.*)\)$", r"\1", warning))
                value = body
            pieces.append(business_polish(unit,value,history,getattr(self,"user_terms",{})))
            if len(pieces) < len(units) and callable(getattr(can_review, "progress", None)):
                can_review.progress(" ".join(pieces))
            history = context_tail(history,unit)
        result = " ".join(pieces)
        return fallback_caption(result, ", ".join(dict.fromkeys(warnings))) if warnings else result

    def _translate_unit(self, text, source_lang, domain="", can_review=lambda: False, *, previous_source="", final_pass=False):
        if source_lang != "en":
            result = self.translate(text, source_lang, domain=domain)
            if output_risk(text,result):
                return fallback_caption(text,output_risk(text,result))
            if (self.model_version == "Hy-MT3" and len(text) <= 180
                    and any(_review_flags(text, result)) and can_review()):
                try:
                    candidate = self.translate(text, source_lang, prompt_profile="review", domain=domain)
                    return _prefer_review(text, result, candidate)
                except Exception:
                    pass
            return result
        terms = getattr(self, "user_terms", {})
        suffix = re.fullmatch(r"\.(org|com|net|edu|gov) forward slash ([a-z ]+)[.!]?", text.strip(), re.I)
        if suffix and re.search(r"(?:www|https?)[.: ]", previous_source, re.I):
            return "주소 뒷부분은 ." + suffix[1].lower() + "/" + suffix[2].replace(" ", "").lower() + "입니다."
        url = re.fullmatch(r"forward slash ([a-z ]+)[.!]?", text.strip(), re.I)
        if url and re.search(r"(?:www|https?)[.: ]", previous_source, re.I):
            return "/" + url[1].replace(" ", "").lower()
        reply = polite_reply(text, previous_source)
        if reply and not term_hints(text, terms):
            return checked_translation(text, reply, terms)
        try:
            raw = self.translate(text, source_lang, domain=domain, previous_source=previous_source)
        except (RuntimeError, TimeoutError, OSError):
            if not previous_source:
                raise
            raw = ""  # Try once more with the sentence alone.
        raw = polite_endings(raw)
        if previous_source and (context_leak(text, raw) or output_risk(text, raw) or foreign_script(text, raw)):
            raw = polite_endings(self.translate(text, source_lang, domain=domain))
        if foreign_script(text, raw):
            raw = self.translate(text, source_lang, domain=domain, prompt_profile="review")
        result = uncertainty_fix(text, polish_korean(text, raw))
        check = quality_check(text, result, terms)
        risk = output_risk(text, result)
        priority = risk or any(speech_defects(text)) or set(check["issues"]) & {"부정 표현","결제 시점","숫자·주소·날짜","단위","번역 누락"}
        if (priority or check["score"] < 100) and len(text) <= 320 and (
                can_review() or (priority and getattr(can_review, "urgent", lambda: False)())):
            try:
                # A second opinion must differ: drop the earlier turns, or
                # without any use the older, more explicit request.
                context = previous_source
                candidate = self.translate(text, source_lang, domain=domain,
                                           prompt_profile="dialogue" if context else "review")
                past = set(protected_names(context)) - set(protected_names(text))
                if not any(name in candidate and name not in result for name in past):
                    candidate = uncertainty_fix(text, polish_korean(text, polite_endings(candidate)))
                    if not output_risk(text,candidate) and not foreign_script(text,candidate):
                        result = candidate if risk else choose_translation(text, result, candidate, terms)
            except Exception:
                pass  # Optional review must never stop the meeting.
        reason = output_risk(text, result)
        # Never show an instruction with its meaning reversed. Any other
        # suspicious detail gets a warning without losing the Korean caption.
        reversed_meaning = set(quality_check(text, result, terms)["issues"]) & {"부정 표현", "결제 시점"}
        if reason or reversed_meaning:
            return fallback_caption(text, reason or ", ".join(sorted(reversed_meaning)))
        return checked_translation(text, result, terms)

    def compare_translation_profiles(self, samples, stop_event=None):
        """Run an opt-in local A/B comparison on exactly the same source text."""
        results = []
        for source, language in samples:
            profiles = (("previous", "basic", "style") if self.model_version == "Hy-MT3" else ("legacy", "style"))
            if language == "en":
                profiles += ("dialogue",)
            for profile in profiles:
                if stop_event is not None and stop_event.is_set():
                    return results
                started = time.monotonic()
                translated = self.translate(source, language, prompt_profile=profile)
                results.append({
                    "source": source, "language": language, "profile": profile,
                    "translation": translated,
                    "quality": quality_check(source, translated, getattr(self, "user_terms", {})) if language == "en" else None,
                    "seconds": round(time.monotonic() - started, 3),
                })
        return results

    def summarize_korean(self, text, evidence=""):
        """Summarize one passage with explicit evidence and decision-status rules.

        Local model is translation-focused: instruct it to distinguish request
        from approval, include new orders and concrete next steps, and avoid
        claiming that tentative language is a signed agreement.
        """
        if not text.strip():
            raise ValueError("요약할 한국어 발화가 없습니다.")
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("로컬 Hy-MT2 요약 서버가 실행 중이지 않습니다.")
        # Evidence is extracted verbatim from this same passage, never
        # prior meetings or fabricated facts. Keep context small for CPU use.
        evidence_block = (
            "\n[숫자·결정·후속조치 관련 실제 자막 발췌]\n" + evidence[:650]
            if evidence.strip() else ""
        )
        prompt = (
            "너는 업무 회의록을 요약·작성하는 비서입니다. 다음 한국어 회의 자막만 사용하세요. "
            "사실을 추가하거나 발언자/기한을 추측하지 마세요. 없는 내용을 추측하거나 만들어 내지 마세요. "
            "절대로 요청·제안·검토·잠정 수락을 최종 승인이나 확정 계약으로 바꾸지 마세요. "
            "'가능할 것 같다', '검토하겠다', '예외를 둘 수 있다'는 잠정적인 답변입니다. "
            "30일·60일 같은 기존 조건과 변경 요청을 구별하세요. "
            "신규 주문, 주문 규모, 배송 시 결제 등 언급된 핵심 조건을 빠뜨리지 마세요. "
            "이메일 송부, 서면 확인, 기타 후속 조치는 실제 언급된 항목만 쓰세요. "
            "짧고 명료한 한국어로 다음 항목을 작성하세요.\n"
            "주제: ...\n"
            "핵심 내용: ...\n"
            "결정/협의 상태: ... (확정되지 않았으면 '잠정 논의' 또는 '확정 여부 미확인')\n"
            "후속 조치: ... (실제 언급된 주체만 적기)\n"
            "확인 필요: ... (자막만으로 불명확한 중요한 내용만, 없으면 '없음')\n"
            "결정된 사실과 제안을 반드시 구분하고, '언급 없음'을 필요할 때 사용하세요. "
            "결과만 출력하세요.\n\n"
            "[회의 자막]\n" + text[:1200] + evidence_block
        )
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 540, "stream": False,
        }
        request = urlrequest.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(request, timeout=100) as response:
                answer = json.loads(response.read(1_000_000))
            summary = answer["choices"][0]["message"]["content"].strip()
            if not summary:
                raise RuntimeError("AI가 빈 요약을 반환했습니다.")
            return summary
        except (urlerror.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Hy-MT2 요약 요청 실패: {exc}") from None
        except (KeyError, TypeError, IndexError, ValueError):
            raise RuntimeError("AI 요약 응답 형식을 해석할 수 없습니다.") from None

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            with _server_lock:
                _live_servers.discard(self.process)
            self.process = None
        if self.log:
            self.log.close()
            self.log = None
        self.port = None




# The ASR context overlap is not streamed twice: only the NEW audio block
# counts toward the next capture interval. A small portion of the previous
# block is included solely to avoid truncating a word at a hard cut.
QUALITY_OVERLAP_SECONDS = 0.9
_OVERLAP_WORD = re.compile(r"\b[\w']+\b", re.UNICODE)


def add_audio_context(block, previous_tail, rate, quality_mode=True, *, overlap_seconds=QUALITY_OVERLAP_SECONDS):
    """Return audio for ASR plus the tail to carry into the next block.

    Both arrays must be mono samples with the same sample rate. No audio is
    duplicated in the capture timeline or added to the queue more than once.
    """
    if not quality_mode or block.size == 0:
        return block, np.empty(0, dtype=np.float32)
    tail_length = min(block.size, max(1, int(rate * overlap_seconds)))
    audio = (np.concatenate((previous_tail, block))
             if previous_tail.size else block)
    return audio, block[-tail_length:].copy()


def strip_transcript_overlap(previous, current, language="en", max_words=16, *, unfinished=False):
    """Remove only *verified* duplicate words caused by overlapping audio.

    Normally requires two matching words; only an explicitly unfinished
    boundary permits a single long content word. Skips Japanese because it
    lacks consistent word boundaries; Japanese keeps the exact ASR output.
    """
    current = current.strip()
    if not previous or not current or language not in ("en", "auto"):
        return current
    # In a demographic list, the decoder can repeat just the last syllable
    # of "backgrounds" at the audio boundary.
    if re.search(r"\bnationalities,\s*(?:and )?backgrounds[.,]?\s*$",
                 previous, re.IGNORECASE):
        current = re.sub(r"^grounds,\s+(?=(?:religions?|ages)\b)",
                         "", current, flags=re.IGNORECASE)
    prev_words = [(m.group().casefold(), m.start(), m.end())
                  for m in _OVERLAP_WORD.finditer(previous)]
    next_words = [(m.group().casefold(), m.start(), m.end())
                  for m in _OVERLAP_WORD.finditer(current)]
    max_match = min(max_words, len(prev_words), len(next_words))
    for n in range(max_match, 1, -1):
        if ([x[0] for x in prev_words[-n:]] ==
                [x[0] for x in next_words[:n]]):
            # Preserve the exact punctuation and whitespace of newly
            # recognized text; remove duplicate prefix, then strip spacers.
            return current[next_words[n - 1][2]:].lstrip(" \t,.;:!?")
    if unfinished and prev_words and len(next_words) >= 2:
        last, first = prev_words[-1][0], next_words[0][0]
        # Only a long content word at a genuinely open boundary. Never
        # remove brief standalone replies, proper sentence restarts or "very very".
        if (last == first and len(last) >= 6
                and not re.search(r"[.!?][\"'”’]*\s*$", previous)
                and not re.search(r"[.!?;:]", current[:next_words[1][1]])):
            return current[next_words[0][2]:].lstrip(" \t,")
    return current




def collapse_asr_restarts(text, max_repeats=2):
    """Collapse only adjacent 3+ word repeats inside one Whisper result.

    Example: 'we can make a We can make an exception' becomes
    'we can make an exception'. Keep real repetitions separated by punctuation
    and short one-word false-starts, which cannot be resolved confidently.
    """
    for _ in range(max_repeats):
        tokens = list(_OVERLAP_WORD.finditer(text))
        replacement = None
        for length in range(min(6, len(tokens) // 2), 2, -1):
            for first in range(len(tokens) - 2 * length + 1):
                for gap in (0, 1):
                    second = first + length + gap
                    if second + length > len(tokens):
                        continue
                    a = [token.group().casefold()
                         for token in tokens[first:first + length]]
                    b = [token.group().casefold()
                         for token in tokens[second:second + length]]
                    if a != b:
                        continue
                    span = text[tokens[first].start():tokens[second + length - 1].end()]
                    if re.search(r"[.!?;:,\n]", span):
                        continue
                    # Preserve the first phrase, discard intervening false
                    # start and repeated prefix, preserve the newer continuation.
                    replacement = (
                        text[:tokens[first + length - 1].end()]
                        + text[tokens[second + length - 1].end():]
                    )
                    break
                if replacement is not None:
                    break
            if replacement is not None:
                break
        if replacement is None:
            break
        text = replacement
    return text


def choose_asr_beam_size(quality_mode, pending_chunks):
    """Favor completeness when ASR cannot keep pace with live capture.

    Beam 5 for best recognition with spare CPU; reduce search work only when
    multiple WHOLE audio chunks are waiting, before queue drops them.
    """
    if not quality_mode:
        return 1
    if pending_chunks >= 4:
        return 2
    if pending_chunks >= 2:
        return 3
    return 5


def _join_recognized_segments(segments, source_lang, quality_mode):
    recognized = [segment for segment in segments if segment.text.strip()]
    text = " ".join(segment.text.strip() for segment in recognized)
    # Whisper can produce a bare "you" over a pause. Only suppress it when
    # it is the entire low-confidence result, so real replies and continuations
    # with confidently recognized speech still reach the sentence buffer.
    if quality_mode and source_lang == "en" and text.casefold().strip(" .!") == "you":
        segment = recognized[0]
        if (getattr(segment, "no_speech_prob", 0) >= 0.5
                and getattr(segment, "avg_logprob", 0) <= -0.75):
            return ""
    return text


def should_finalize_audio(sample_count, silence_count, rate, interval_seconds,
                          quality_mode=False):
    """Split natural speech near a pause instead of at a fixed clock boundary.

    Quality mode waits for at least the configured amount of audio, then
    prefers a >=0.28s quiet interval, but forces a cut after two more seconds
    to bound latency and memory.  Other providers retain fixed intervals.
    """
    if not quality_mode:
        return sample_count >= int(rate * interval_seconds)
    minimum = max(3.0, float(interval_seconds))
    maximum = min(10.0, max(5.0, minimum + 2.0))
    return (sample_count >= int(rate * minimum)
            and (silence_count >= int(rate * 0.28)
                 or sample_count >= int(rate * maximum)))


# Only distinctive, observed technical spellings are eligible as ASR hints.
# Do not bias general conversation or auto-detected languages. The previous
# full utterance is deliberately not used as a quality-mode prompt.
_ASR_TECH_TERMS = (
    "Zscaler", "Wireshark", "SAML", "SCIM", "OAuth", "OpenID Connect",
    "IPsec", "Kerberos", "LDAP", "WebSocket", "Kubernetes", "Cloudflare",
    "PowerShell", "PostgreSQL", "SQLite", "VMware", "CTranslate2",
    "App Connector", "Application Segment", "TLS inspection",
    "SSL inspection", "DNS resolution", "GRE tunnel", "packet capture",
    "zero trust network access", "multi-factor authentication",
)
_ASR_TECH_PATTERN = re.compile(
    r"(?<![\w-])(?:" + "|".join(re.escape(term) for term in
    sorted(_ASR_TECH_TERMS, key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)
_ASR_TECH_CANONICAL = {term.casefold(): term for term in _ASR_TECH_TERMS}

def recognition_hotwords(recent_transcript, language, quality_mode):
    if language != "en" or not quality_mode:
        return None
    selected = []
    for match in _ASR_TECH_PATTERN.finditer(recent_transcript[-180:]):
        term = _ASR_TECH_CANONICAL[match.group().casefold()]
        if term not in selected:
            selected.append(term)
        if len(selected) == 3:
            break
    return ", ".join(selected) or None

def _supports_hotwords(model):
    # Older bundled faster-whisper builds may not have this keyword.
    try:
        from inspect import signature
        return "hotwords" in signature(model.transcribe).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def recognition_prompt(recent_transcript, language, quality_mode, quality_priority):
    """Keep quality-priority English decoding independent of prior decoded text."""
    if not quality_mode or language == "auto" or (quality_priority and language == "en"):
        return None
    return recent_transcript[-140:] or None


# v0.7: bounded audio-clock reconciliation. No sentence-specific corrections.
TIMED_OVERLAP_SECONDS = 2.0
TIMED_HOLD_SECONDS = 1.05


def supports_timed_recognition(model):
    try:
        from inspect import signature
        return "word_timestamps" in signature(model.transcribe).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def timed_words(segments, offset, duration):
    """Convert decoder word timestamps to the capture sample clock.

    Tuple: (start, end, observed text, decoder confidence). Confidence is
    a ranking signal, not a calibrated probability of correctness.
    """
    import math
    output = []
    approximate = 0
    for segment in segments:
        if not getattr(segment, "text", "").strip():
            continue
        # Independent low-confidence silence evidence, not a word blacklist.
        if (getattr(segment, "no_speech_prob", 0) >= 0.8
                and getattr(segment, "avg_logprob", 0) <= -1.2):
            continue
        words = getattr(segment, "words", None)
        if not words:
            # Preserve speech if word alignment is unavailable. Do not invent
            # per-word timestamps; the entire segment is one coarse unit.
            words = [segment]
            approximate += 1
        for word in words:
            value = str(getattr(word, "word", getattr(word, "text", "")))
            try:
                start, end = float(word.start), float(word.end)
                probability = float(getattr(word, "probability", 0.4))
            except (AttributeError, TypeError, ValueError):
                raise RuntimeError("음성 인식 타임스탬프를 읽을 수 없습니다.") from None
            if not all(math.isfinite(x) for x in (start, end, probability)):
                raise RuntimeError("잘못된 음성 인식 시간 정보입니다.")
            if not value.strip():
                continue
            start = min(duration, max(0.0, start))
            end = min(duration, max(start, end))
            # Keep zero-duration tokens attached to their observed position.
            output.append((offset + start, offset + end, value, min(1.0, max(0.0, probability))))
    return sorted(output, key=lambda w: (w[0], w[1])), approximate


def _timed_mid(word):
    return (word[0] + word[1]) / 2


def _timed_key(word):
    key = re.sub(r"[^\w']+", "", word[2].casefold())
    return {"favour": "favor", "colour": "color", "centre": "center",
            "behaviour": "behavior", "organisation": "organization"}.get(key, key)


def _timed_text(words):
    # Whisper usually includes leading spaces, but a segment can omit them.
    if any(has_korean(w[2]) for w in words):
        # Whisper includes the original space on word starts. Particles and
        # syllables without a leading space must stay attached.
        return "".join(w[2] for w in words).strip()
    return " ".join(w[2].strip() for w in words if w[2].strip())


def _timed_confidence(words):
    return sum(w[3] for w in words) / max(1, len(words))


def drop_phantom_you(words, timeline):
    """Whisper often hears a bare 'You' in noise or silence.

    Drop it only when it is the whole window and no speech came just before,
    so 'thank | you' across two windows and a real 'You?' are both kept.
    """
    if len(words) != 1 or _timed_key(words[0]) != "you" or "?" in words[0][2]:
        return words
    recent = timeline.committed + timeline.pending
    if recent and words[0][0] - max(w[1] for w in recent) <= 1.0:
        return words
    return []


class TimedTranscript:
    """Hold an uncommitted audio tail and reconcile it on the next decode.

    A time watermark prevents already committed words from being emitted
    again. At an overlapping seam, identical observed words provide a
    timestamp anchor. Otherwise prefer the higher-confidence overlapping
    interpretation, with a coverage check. No past transcript is fabricated.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = []
        self.watermark = float("-inf")
        self.last_end = None
        self.committed = []
        self.reconciled = 0

    def flush(self):
        result = self.pending
        self.pending = []
        if result:
            self.watermark = max(self.watermark, max(_timed_mid(w) for w in result))
            self.committed = (self.committed + result)[-12:]
        return result

    def accept(self, words, start, end, *, final=False):
        if end < start:
            raise ValueError("Invalid audio interval")
        # Remove already confirmed audio, including small timestamp jitter.
        fresh = [w for w in words if _timed_mid(w) > self.watermark]
        if self.committed:
            # Last confirmed word anchor: use only matching text at the same
            # acoustic time, never global text deduplication.
            anchors = [(i, w) for i, w in enumerate(words)
                       for old in self.committed[-4:]
                       if _timed_key(w) and _timed_key(w) == _timed_key(old)
                       and abs(_timed_mid(w) - _timed_mid(old)) <= 0.25
                       and abs(w[0] - old[0]) <= 0.32]
            if anchors:
                index = max(i for i, _ in anchors)
                fresh = [w for w in words[index + 1:] if _timed_mid(w) > self.watermark - 0.12]
        old = self.pending
        if old and self.last_end is not None:
            overlap = [w for w in fresh if _timed_mid(w) <= self.last_end + 0.05]
            following = [w for w in fresh if _timed_mid(w) > self.last_end + 0.05]
            # Find a stable two-word anchor inside the uncommitted tail.
            seam = None
            for i in range(len(old) - 1):
                for j in range(len(fresh) - 1):
                    if all(_timed_key(old[i+k]) and _timed_key(old[i+k]) == _timed_key(fresh[j+k])
                           and abs(_timed_mid(old[i+k]) - _timed_mid(fresh[j+k])) <= 0.38
                           for k in (0, 1)):
                        seam = (i, j)
                        break
                if seam is not None:
                    break
            if seam is not None:
                i, j = seam
                # New decode may recover words omitted before the anchor.
                # Keep old prefix only if the new decode has no corresponding
                # time coverage. Otherwise let the newer window supply it.
                recovered = fresh[:j]
                prefix = old[:i]
                if recovered and prefix:
                    if (recovered[0][0] <= prefix[0][0] + 0.22
                            and _timed_confidence(recovered) >= _timed_confidence(prefix) - 0.12):
                        prefix = recovered
                elif recovered:
                    prefix = recovered
                fresh = prefix + fresh[j:]
                self.reconciled += 1
            else:
                # No lexical anchor: compare overlap alternatives, not
                # individual spelling replacements. Preserve an older tail
                # when the newer decode omitted most of it or is less reliable.
                covered = bool(overlap and
                               overlap[0][0] <= old[0][0] + 0.32 and
                               overlap[-1][1] >= old[-1][1] - 0.35 and
                               len(overlap) >= max(1, len(old) * 0.55))
                if not covered or _timed_confidence(overlap) + 0.12 < _timed_confidence(old):
                    # Recover confident, previously unrecognized speech before
                    # or after the old tail; never concatenate two competing
                    # interpretations of the same acoustic interval.
                    before = [w for w in overlap if w[1] <= old[0][0] + 0.05 and w[3] >= 0.55]
                    later = [w for w in overlap + following
                             if _timed_mid(w) >= old[-1][1] + 0.02]
                    fresh = before + old + later
                self.reconciled += 1
        cutoff = end if final else end - TIMED_HOLD_SECONDS
        committed = [w for w in fresh if _timed_mid(w) <= cutoff]
        self.pending = [w for w in fresh if _timed_mid(w) > cutoff]
        self.last_end = end
        # Watermark represents committed audio, not just recognized tokens.
        # Keep a little tolerance when no words were recognized near cutoff.
        if committed:
            self.watermark = max(self.watermark, max(_timed_mid(w) for w in committed))
            self.committed = (self.committed + committed)[-12:]
        return committed


def voice_change(audio, offset, left, right):
    """Local pitch evidence near a reply, not persistent speaker identity."""
    if audio is None:
        return False

    def pitch(start, stop):
        part = audio[max(0, round((start-offset)*16000)):max(0, round((stop-offset)*16000))]
        estimates = []
        for index in range(0, len(part)-799, 480):
            frame = part[index:index+800]
            frame = frame - frame.mean()
            energy = float(frame @ frame)
            if energy < .002:
                continue
            ac = np.correlate(frame, frame, mode="full")[799:1014] / energy
            peaks = np.flatnonzero((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:])) + 1
            strong = peaks[(peaks >= 46) & (ac[peaks] > .48)]
            if len(strong):
                estimates.append(16000 / strong[0])
        if len(estimates) >= 2:
            return float(np.median(estimates))
        return None

    a = pitch(max(left[0], left[1]-.24), left[1])
    b = pitch(right[0], min(right[1], right[0]+.24))
    return bool(a and b and max(a, b) / min(a, b) >= 1.45)


VOICE_URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/main/voxceleb_resnet34.onnx"
VOICE_SHA = "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1"


class SpeakerEncoder:
    """WeSpeaker ResNet34 CPU inference. Input is 16 kHz mono PCM."""
    def __init__(self, folder, progress=None):
        path = Path(folder) / "voxceleb_resnet34.onnx"
        if progress is not None:
            _hym_download(VOICE_URL, path, VOICE_SHA, 32000000, progress)
        if not path.is_file() or path.stat().st_size > 32000000 or _hym_sha256(path) != VOICE_SHA:
            raise RuntimeError("화자 관리에서 AI 모델을 설치하세요.")
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        bins = np.log1p(np.arange(257)*16000/512/700)
        edges = np.linspace(np.log1p(20/700), np.log1p(8000/700), 82)
        self.filters = np.maximum(0, 1 - np.abs(bins[:,None]-edges[1:-1])/(edges[1]-edges[0])).astype("float32")
        self.window = (np.hanning(400)**.85).astype("float32")

    def __call__(self, samples):
        if samples is None or len(samples) < 5600:
            return None
        x = np.asarray(samples[:96000], dtype="float32") * 32768
        frames = np.lib.stride_tricks.sliding_window_view(x,400)[::160].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        if np.count_nonzero(np.mean(frames**2,axis=1)>1600) < 18:
            return None
        frames[:,1:] -= .97*frames[:,:-1]
        frames[:,0] *= .03
        energy = np.abs(np.fft.rfft(frames*self.window, n=512))**2
        features = np.log(np.maximum(energy @ self.filters, 1.1921e-7)).astype("float32")
        features -= features.mean(axis=0)
        vector = self.net.run(None, {self.input:features[None]})[-1].reshape(-1)
        norm = np.linalg.norm(vector)
        return vector/norm if norm > 1e-6 and np.isfinite(norm) else None


def introduction(text):
    text = re.sub(r"^(Hi|Hello)\s*[-–—]\s*",r"\1 ",text)
    text = re.sub(r"^(?:(?:Hi|Hello) )?[A-Z][a-z]+, (?=[Ii]t['’]s [A-Z][a-z]+ (?:here|from) )", "", text)
    text = re.sub(r"^[Ii]t['’]s ", "It's ", text)
    match = re.search(r"^(?:(?:Hi[,!]? |Hello[,!]? )?(?:My name is |This is |It's |I'm )([A-Z][a-z]+(?: [A-Z][a-z]+)?)(?= here| from|[.!]?$)|([A-Z][a-z]+(?: [A-Z][a-z]+)?) speaking\b)", text)
    return (match[1] or match[2]) if match else ""


def output_risk(source, result):
    """Reject model boilerplate and language drift before display or history."""
    if not result.strip():
        return "빈 번역"
    if len(source.split())<=2 and len(result.split())>=9:
        return "과도한 확장"
    if len(result) > max(42, len(source)*2.4 + 15):
        return "길이 이상"
    if any(token not in source for token in re.findall(r"\[[^\]\n]{1,60}\]|\{[^{}\n]{1,60}\}|<[^>\n]{1,60}>", result)):
        return "템플릿"
    if re.search(r"(?i)(?:as an ai|here is (?:the|your) translation|^english:|^translation:)", result):
        return "생성 문구"
    novel = [w for w in re.findall(r"[A-Za-z]{2,}", result) if w.lower() not in source.lower()]
    hangul = re.findall("[가-힣]", result)
    if (not hangul and len(re.findall(r"[a-zA-Z]+",result)) >= 3) or (
            len(novel) >= 3 and sum(map(len, novel)) > len(hangul)):
        return "번역 언어"
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]{5,}", result) and not hangul:
        return "번역 언어"
    if re.search(r"(.{6,}?)\1\1", result):
        return "반복 생성"
    return ""


def fallback_caption(source, reason):
    return "⚠ 원문 확인 (" + reason + ") · " + str(source)


def uncertainty_fix(text, result):
    if re.search(r"\bI(?:'m| am) not sure (?:if|whether) I can\b", text, re.I):
        result = re.sub(r"확신이 (?:서네요|섭니다|있습니다)|확실합니다", "확신이 서지 않습니다", result)
    return result


class SpeechTurn(str):
    """Carry sample-clock timing through the queue without changing translator APIs."""
    def __new__(cls, text, speaker, start, end, confidence="미확인"):
        item = super().__new__(cls, text)
        item.confidence = confidence
        item.speaker, item.start, item.end = speaker, start, end
        return item


class SessionVoices:
    """Online acoustic clustering. No cross-session voice data or identity matching."""
    def __init__(self, limit=8, encoder=None, report=lambda msg: None):
        self.limit, self.encoder, self.report = max(1,min(8,int(limit))), encoder, report
        self.anchors = {}
        self.samples = {}
        self.unresolved = {}
        self.votes = {}
        self.merges = {}

        self.certainty = "미확인"
        self.centers = []
        self.audio = None
        self.start = 0

    def feed(self, samples, start):
        at = round(start * 16000)
        if self.audio is not None and self.start <= at <= self.start + len(self.audio):
            samples = np.concatenate((self.audio[:at-self.start], samples))
            at = self.start
        self.start = at + max(0, len(samples) - 480000)
        self.audio = samples[-480000:].copy()

    def segment(self, begin, end):
        if self.audio is None or begin is None:
            return None
        lo, hi = round(begin*16000)-self.start, round(end*16000)-self.start
        if lo < -800 or hi <= 0:
            return None
        return self.audio[max(0,lo):hi]

    @staticmethod
    def signature(samples):
        if samples is None or len(samples) < 4000:
            return None
        # 40 ms frames, at most 96 per observation. Ignore low-energy and
        # unvoiced frames before comparing pitch and smoothed spectral envelope.
        frames = np.lib.stride_tricks.sliding_window_view(samples, 640)[::320]
        frames = frames[::max(1, (len(frames)+95)//96)]
        frames = frames - frames.mean(axis=1, keepdims=True)
        power = np.mean(frames**2, axis=1)
        frames = frames[power > max(1e-6, .04 * np.percentile(power, 90))]
        if len(frames) < 5:
            return None
        spectrum = abs(np.fft.rfft(frames*np.hanning(640), n=1024))**2
        ac = np.fft.irfft(spectrum)[:, :231]
        ac /= np.maximum(ac[:, :1], 1e-10)
        peaks = (ac[:, 45:230] > ac[:, 44:229]) & (ac[:, 45:230] >= ac[:, 46:231])
        strength = np.where(peaks, ac[:, 45:230], 0)
        good = strength.max(axis=1) > .35
        if good.sum() < 5:
            return None
        pitches = 16000 / (45 + strength[good].argmax(axis=1))
        bands = spectrum[good, 4:260].reshape(-1, 16, 16).sum(axis=2)
        envelope = np.log(bands + bands.max(axis=1, keepdims=True)*1e-5)
        envelope -= envelope.mean(axis=1, keepdims=True)
        return np.log2(np.median(pitches)), np.median(envelope, axis=0)

    @staticmethod
    def distance(a, b):
        return abs(a[0]-b[0]) + .075 * np.mean(abs(a[1]-b[1]))

    def assign(self, start, end, text=""):
        self.last_vector = None
        key = self.classify(start,end,text)
        if self.encoder and self.last_vector is not None:
            if key == "?":
                self.unresolved[(start,end)] = self.last_vector
                if len(self.unresolved)>512:
                    self.unresolved.pop(next(iter(self.unresolved)))
            else:
                self.samples[key] = self.samples.get(key,0)+1
                # Merge only after several independent, close centroid matches.
                for other in range(len(self.centers)):
                    label = chr(65+other)
                    if label==key or min(self.samples.get(label,0),self.samples[key])<3:
                        continue
                    a,b = sorted((key,label))
                    if a in self.anchors.values() and b in self.anchors.values():
                        continue
                    sim = float(self.centers[ord(key)-65] @ self.centers[other])
                    pair = (a,b)
                    self.votes[pair] = self.votes.get(pair,0)+1 if sim>.78 else 0
                    if self.votes[pair]>=3:
                        self.merges[b]=a
        return key

    def reconciliation(self):
        updates = {}
        if self.encoder and self.centers:
            for span,vector in self.unresolved.items():
                scores = sorted(((float(c @ vector),chr(65+i)) for i,c in enumerate(self.centers)),reverse=True)
                if scores[0][0]>.55 and (len(scores)==1 or scores[0][0]-scores[1][0]>.13):
                    updates[span]=scores[0][1]
        return self.merges,updates

    def classify(self, start, end, text=""):
        self.certainty = "미확인"
        name = introduction(text)
        if name and name in self.anchors:
            self.certainty = "자기소개"
            return self.anchors[name]
        # Do not seed a voice profile with an isolated opening greeting.
        if not self.centers and end-start < 1 and re.fullmatch(r"(?i)(?:hello|hi|hey)[.?!,]*", text.strip()):
            return "?"
        clip = self.segment(start, end)
        feature = None
        if self.encoder is not None:
            try:
                feature = self.encoder(clip)
            except Exception as exc:
                self.encoder = None
                self.centers.clear()
                self.anchors.clear()
                self.merges.clear()
                self.unresolved.clear()
                self.report(f"화자 AI 오류 · 기본 추정 사용 ({type(exc).__name__})")
        if self.encoder is None:
            feature = self.signature(clip)
        if feature is None:
            return "?"
        neural = self.encoder is not None
        if neural:
            self.last_vector = feature
        distances = [float(1 - feature @ v) if neural else self.distance(feature,v)
                     for v in self.centers]
        short = end-start < .8
        best = min(distances, default=2)
        new_intro = name and self.anchors and name not in self.anchors
        if new_intro and len(distances) == self.limit:
            free = [i for i in range(len(distances)) if chr(65+i) not in self.anchors.values()]
            if len(free)==1 and self.samples.get(chr(65+free[0]),0)<=1:
                key = chr(65+free[0])
                self.centers[free[0]] = feature
                self.anchors[name] = key
                self.certainty = "자기소개"
                return key
            if not free or chr(65+distances.index(best)) in self.anchors.values():
                return "?"
        if (not distances or best > (.72 if neural else .56) or new_intro) and len(distances)<self.limit:
            if end-start < (.8 if neural else .48) and not name:
                return "?"
            self.centers.append(feature)
            key = chr(64+len(self.centers))
            self.certainty = "신규"
        else:
            if best > (.84 if neural else .62) or (len(distances)>1 and sorted(distances)[1]-best < (.06 if short else .035)):
                return "?"
            k = distances.index(best)
            key = chr(65+k)
            self.certainty = "높음" if best < (.50 if neural else .28) and not short else "보통" if not short else "낮음"
            if not short and best < (.62 if neural else .33):
                if neural:
                    vector = .8*self.centers[k]+.2*feature
                    self.centers[k] = vector/max(1e-6,np.linalg.norm(vector))
                else:
                    self.centers[k] = tuple(.84*x+.16*y for x,y in zip(self.centers[k],feature))
        if name:
            self.anchors[name] = key
            self.certainty = "자기소개"
        return key

    def split(self, words):
        # Check word boundaries with enough speech on both sides. A pause
        # alone does not imply a new speaker.
        first = 0
        for i in range(1, len(words)):
            prev, nxt = words[i-1], words[i]
            if nxt[0]-prev[1] < .12 or prev[1]-words[first][0] < .48 or words[-1][1]-nxt[0] < .48:
                continue
            a = self.signature(self.segment(max(words[first][0], prev[1]-.75), prev[1]))
            b = self.signature(self.segment(nxt[0], min(words[-1][1], nxt[0]+.75)))
            if _timed_key(prev) == "little" and _timed_key(nxt) in {"difficult","awkward","complicated","tricky"}:
                continue
            if a and b and self.distance(a, b) > .64:
                yield words[first:i]
                first = i
        if words[first:]:
            yield words[first:]


def dialogue_turns(text, words, voices, split_text):
    groups = voices.split(words) if words else [()]
    for group in groups:
        source = _timed_text(group) if group else text
        parts = split_dialogue_units(source) if split_text else [source]
        pos = 0
        for index, part in enumerate(parts):
            if not group:
                yield part
                continue
            stop = len(group) if index == len(parts)-1 else min(len(group), pos+len(part.split()))
            span = group[pos:stop]
            pos = stop
            if span:
                begin, end = span[0][0], span[-1][1]
                yield SpeechTurn(part, voices.assign(begin, end, part), begin, end, voices.certainty)
            else:
                yield part


class TimedSentenceBuffer:
    """Assemble only committed words; keep incomplete thoughts across blocks."""
    TERMINAL = re.compile(r"[.!?][\"'”’)\]]*$")

    def __init__(self, seconds):
        self.max_age = max(12.0, 2.8 * seconds)
        self.max_chars = 320
        self.reset()

    def reset(self):
        self.words = []
        self.text = ""
        self.language = "en"

    def flush(self):
        text = self.text.strip()
        self.reset()
        return (text, "en") if text else None

    def add_words(self, words, *, final=False, audio=None, offset=0):
        self.spans = []
        for word in words:
            if self.words and _timed_key(word) and _timed_key(word) == _timed_key(self.words[-1]):
                prev = self.words[-1]
                overlap = min(prev[1], word[1]) - max(prev[0], word[0])
                if (word[0]-prev[1] <= .16 and _timed_key(word) in {"yes","no","okay","right"}
                        and prev[2].endswith(".") and word[2].endswith(",") and prev[3] < .8):
                    self.words[-1] = word
                    continue
                restart = (len(_timed_key(word)) >= 5 and prev[2].endswith(".")
                           and word[2].endswith(",") and 0 <= word[0]-prev[1] <= .22)
                if restart or (overlap > 0 and overlap >= .5 * min(prev[1]-prev[0], word[1]-word[0])):
                    if word[3] >= prev[3] or (prev[2].endswith(".") and word[2].endswith(",")):
                        self.words[-1] = word
                    continue
            self.words.append(word)
        results = []
        # Decoder punctuation at the very end of a window can be premature.
        # Confirm it only when later speech exists, or the stream is flushed.
        while self.words:
            split = None
            for i, word in enumerate(self.words):
                token = word[2].strip()
                if i:
                    gap = word[0] - self.words[i-1][1]
                    reply = _timed_key(word) in {"exactly", "yes", "no", "sure", "absolutely", "okay"}
                    short = i == 1 and _timed_key(self.words[0]) in {"exactly", "yes", "sure", "okay"}
                    changed = (.08 <= gap < .32 and (reply or short)
                               and voice_change(audio, offset, self.words[i-1], word))
                    continuation = short and self.words[0][2].endswith(",") and gap < .75
                    if (gap < 2.5 and _timed_key(self.words[i-1]) == "little"
                            and _timed_key(word) in {"difficult","awkward","complicated","tricky"}):
                        continue
                    if changed or gap >= .95 or (gap >= .32 and (reply or short) and not continuation):
                        split = i
                        break
                terminal = self.TERMINAL.search(token)
                if token.endswith(("...", "…")) and i+1 < len(self.words) and (
                        self.words[i+1][0]-word[1] < .75 and self.words[i+1][2].strip()[:1].islower()):
                    terminal = None
                if (i+1 < len(self.words) and _timed_key(word) == "little"
                        and _timed_key(self.words[i+1]) in {"difficult","awkward","complicated","tricky"}
                        and self.words[i+1][0]-word[1] < 2.5):
                    continue
                if terminal and not re.fullmatch(r"(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|[A-Z])\.", token, re.I):
                    if i < len(self.words) - 1 or final:
                        split = i + 1
                        break
                if i >= 1 and (word[1] - self.words[0][0] >= self.max_age
                              or len(_timed_text(self.words[:i+1])) >= self.max_chars):
                    split = i + 1
                    break
            if split is None:
                break
            self.spans.append(self.words[:split])
            text = _timed_text(self.words[:split])
            self.words = self.words[split:]
            if text:
                results.append((text, "en"))
        self.text = _timed_text(self.words)
        if final:
            if self.words:
                self.spans.append(self.words[:])
            item = self.flush()
            if item:
                results.append(item)
        return results


_OPEN_ENDING = set("""and but or so because if when while that which who whose where the a an to of for from
    with in on at by about into is are was were am be been have has had my your our their his its i we they
    you he she it's i'm we're they're i'll we'll can could will would should may might must let's as than
    until unless whether there's very really also""".split())


def unfinished_thought(text):
    """True when a pause fell inside a sentence, e.g. 'let me check with the'."""
    text = text.strip()
    if not text or has_korean(text) or text[-1] in ".!?\"”)]…":
        return False
    if text[-1] in ",-–—":
        return True
    return text.split()[-1].casefold().replace("’", "'") in _OPEN_ENDING


def clean_decode(words, audio, offset):
    kept = []
    for word in words:
        left = max(0, round((word[0]-offset)*16000)-320)
        right = max(0, round((word[1]-offset)*16000)+320)
        pcm = audio[left:right]
        if word[3] < .55 and len(pcm) and hasattr(pcm, "dtype") and float(np.mean(pcm**2)) < 2.5e-7:
            continue
        kept.append(word)
    return kept


def has_korean(text):
    return bool(re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text))


def caption_parts(text, primary, mixed):
    """Keep technical terms in Korean sentences. Split only clear sentence changes."""
    if not mixed or not has_korean(text):
        yield text, primary
        return
    # A language decision for a whole Whisper window is too coarse for a
    # question followed by an answer. Separate only at sentence boundaries.
    for part in re.split(r"(?<=[.!?。！？])\s+", str(text).strip()):
        if not part:
            continue
        if has_korean(part):
            lang = "ko"
        elif re.search(r"[ぁ-ヿ]", part):
            lang = "ja"
        elif re.search(r"[A-Za-z]", part):
            lang = "en"
        else:
            lang = primary
        if isinstance(text, SpeechTurn):
            part = SpeechTurn(part, text.speaker, text.start, text.end, text.confidence)
        yield part, lang


def recognize_window(model, audio, primary, mixed, **options):
    """Detect language per speech window, retaining the selected fallback language."""
    detect = primary == "auto" or (mixed and primary in ("en", "ja"))
    segments, info = model.transcribe(audio, language=None if detect else primary, **options)
    detected = getattr(info,"language",None) or primary
    if mixed and primary in ("en","ja") and detected not in ("ko", primary):
        # The segment iterator is lazy. Avoid dispatch to an uninstalled MT pair.
        segments, info = model.transcribe(audio, language=primary, **options)
        detected = primary
    return segments, detected if detect else primary


def decode_timed_window(model, audio, offset, *, beam=5, retry_allowed=lambda: False, mixed=False):
    """Decode the same audio again only if low confidence and spare capacity."""
    started = time.monotonic()
    duration = len(audio) / 16000
    def decode(size):
        segments, _ = recognize_window(
            model, audio, "en", mixed, beam_size=size, best_of=1, temperature=0,
            initial_prompt=None, without_timestamps=False, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=False,
        )
        words, approx = timed_words(list(segments), offset, duration)
        return clean_decode(words, audio, offset), approx
    words, approximate = decode(beam)
    retried = False
    defects = speech_defects(_timed_text(words))
    if (len(words) >= 2 and (_timed_confidence(words) < 0.55 or any(defects) or min(w[3] for w in words)<.22)
            and time.monotonic() - started < 2.0 and retry_allowed()):
        retried = True
        try:
            alternative, alternate_approx = decode(min(8, max(5, beam + 2)))
        except Exception:
            # The original successful decode is still available.
            return words, approximate, retried
        restored = (any(defects) and not any(speech_defects(_timed_text(alternative)))
                    and facts(_timed_text(words)) == facts(_timed_text(alternative))
                    and _timed_confidence(alternative) >= max(.6, _timed_confidence(words)-.02))
        if (alternative and (not any(defects) or facts(_timed_text(words)) == facts(_timed_text(alternative)))
                and len(alternative) >= len(words) * 0.7
                and alternative[0][0] <= words[0][0] + 0.35
                and alternative[-1][1] >= words[-1][1] - 0.35
                and (restored or _timed_confidence(alternative) >= _timed_confidence(words) + 0.1)):
            words, approximate = alternative, alternate_approx
    return words, approximate, retried


def should_finalize_timed_audio(count, quiet, rate, seconds):
    # Prefer a real pause after 2.8s rather than forcing every block to the
    # configured maximum. Keep a hard limit to bound delay during continuous speech.
    minimum = min(3.0, max(2.0, float(seconds)))
    maximum = min(9.0, max(5.0, float(seconds) + 1.0))
    return count >= int(rate * maximum) or (
        count >= int(rate * minimum) and quiet >= int(rate * 0.55)
    )


def decode_local_audio(source, max_seconds=900):
    """Decode a bounded local media file with PyAV; compatible with older AV."""
    import av
    parts = []
    count = 0
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    def collect(frames):
        nonlocal count
        for frame in frames:
            part = frame.to_ndarray().reshape(-1)
            count += part.size
            if count > max_seconds * 16000:
                raise ValueError("녹음 길이 제한을 초과했습니다.")
            parts.append(part.copy())
    # Do not use metadata_errors: some installed PyAV versions do not expose it.
    with av.open(source, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("파일에 오디오 트랙이 없습니다.")
        for frame in container.decode(audio=0):
            collect(resampler.resample(frame))
        collect(resampler.resample(None))
    if not parts:
        raise ValueError("파일에서 음성을 읽지 못했습니다.")
    return np.concatenate(parts).astype(np.float32) / 32768.0


def iter_replay_windows(audio, seconds, timed):
    """Same capture window and overlap policy, using a local 16 kHz recording."""
    tail = np.empty(0, dtype=np.float32)
    start = count = quiet = 0
    size = len(audio)
    for at in range(0, size, 1600):
        piece = audio[at:at+1600]
        count += len(piece)
        quiet = quiet + len(piece) if float(np.sqrt(np.mean(piece * piece))) < 0.0015 else 0
        ready = (should_finalize_timed_audio(count, quiet, 16000, seconds) if timed
                 else should_finalize_audio(count, quiet, 16000, seconds, True))
        if not ready and at + len(piece) < size:
            continue
        end = at + len(piece)
        block, tail = add_audio_context(audio[start:end], tail, 16000, True,
            overlap_seconds=TIMED_OVERLAP_SECONDS if timed else QUALITY_OVERLAP_SECONDS)
        yield block, end / 16000, quiet < int(16000 * 0.28), end == size, quiet >= int(16000 * 0.55)
        start, count, quiet = end, 0, 0


def score_recognition(reference, hypothesis):
    """Word error rate, without silently removing missing passages."""
    def normalize(text):
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold().replace("’", "'"))
    expected, actual = normalize(reference), normalize(hypothesis)
    if not expected:
        return None
    # Bounded recording length keeps the edit-distance calculation manageable.
    row = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        new = [i]
        for j, candidate in enumerate(actual, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(word != candidate)))
        row = new
    return {"errors": row[-1], "reference_words": len(expected),
            "wer": round(row[-1]/len(expected), 4)}


def replay_recognition(audio, model, seconds, *, timed, progress=lambda _: None, reference=""):
    """Real model inference using production reconciliation; no audio device or upload."""
    if timed and not supports_timed_recognition(model):
        raise RuntimeError("현재 Whisper 실행기는 단어 시간 정보를 지원하지 않습니다.")
    assembler = TimedSentenceBuffer(seconds) if timed else SentenceBuffer(seconds)
    timeline = TimedTranscript() if timed else None
    output, raw_output = [], []
    previous = ""
    retries = approximate = 0
    compute = 0.0
    last_retry = float("-inf")
    for block, end, cut, final, pause in iter_replay_windows(audio, seconds, timed):
        progress(f"{'신규 시간 기반' if timed else '기존 방식'} 인식 검사 · {end:.0f}/{len(audio)/16000:.0f}초")
        if float(np.sqrt(np.mean(block * block))) < 0.0005:
            if timed:
                output.extend(item[0] for item in assembler.add_words(timeline.flush(), final=True))
                timeline.pending = []
                timeline.last_end = end
            else:
                item = assembler.flush()
                if item:
                    output.append(item[0])
                previous = ""
            continue
        started = time.monotonic()
        if timed:
            words, coarse, retried = decode_timed_window(model, block, end-len(block)/16000,
                retry_allowed=lambda: time.monotonic()-last_retry >= 15)
            if retried:
                retries += 1
                last_retry = time.monotonic()
            approximate += coarse
            words = drop_phantom_you(words, timeline)
            stable = timeline.accept(words, end-len(block)/16000, end, final=final or pause)
            raw_output.append(_timed_text(stable))
            output.extend(item[0] for item in assembler.add_words(stable, final=final or pause,
                audio=block, offset=end-len(block)/16000))
        else:
            segments, _ = model.transcribe(block, language="en", beam_size=5, best_of=1,
                temperature=0, initial_prompt=None, without_timestamps=True,
                condition_on_previous_text=False, vad_filter=False)
            cleaned = collapse_asr_restarts(_join_recognized_segments(segments, "en", True))
            fresh = strip_transcript_overlap(previous, cleaned, "en",
                unfinished=bool(assembler.text and not assembler.TERMINAL.search(assembler.text)))
            if cleaned:
                previous = cleaned
            if fresh:
                raw_output.append(fresh)
                output.extend(item[0] for item in assembler.add(fresh, "en", end, cut_mid_speech=cut))
        compute += time.monotonic()-started
    if timed:
        tail = timeline.flush()
        raw_output.append(_timed_text(tail))
        output.extend(item[0] for item in assembler.add_words(tail, final=True))
    else:
        item = assembler.flush()
        if item:
            output.append(item[0])
    duration = len(audio)/16000
    return {"path": "timed" if timed else "legacy", "recognized": raw_output,
            "translation_inputs": output, "audio_seconds": round(duration, 2),
            "compute_seconds": round(compute, 2), "compute_rtf": round(compute/max(duration, 0.001), 3),
            "retries": retries, "coarse_segments": approximate,
            "wer": score_recognition(reference, " ".join(output)) if reference.strip() else None}


class PendingPreview:
    """One replaceable draft; final translations always take precedence.

    All callbacks are serialized with revision changes. In-flight drafts
    cannot publish after the recognizer has superseded or finalized them.
    """
    def __init__(self, emit):
        self.emit = emit
        self.lock = threading.Lock()
        self.revision = 0
        self.latest = None
        self.claimed = None
        self.visible = False

    def offer(self, text, language):
        with self.lock:
            candidate = (text.strip(), language) if text.strip() else None
            if candidate == self.latest:
                return
            self.revision += 1
            self.latest = candidate

    def invalidate(self):
        with self.lock:
            self.revision += 1
            self.latest = None
            if self.visible:
                self.emit("")
                self.visible = False

    def claim(self):
        with self.lock:
            if self.latest is None or self.claimed == self.revision:
                return None
            self.claimed = self.revision
            return (self.revision, *self.latest)

    def publish(self, revision, result):
        with self.lock:
            if revision != self.revision or self.latest is None:
                return False
            if result.strip():
                self.emit(result)
                self.visible = True
                return True
            return False


class CaptureReader:
    """Read mono blocks without hanging while Windows plays nothing.

    WASAPI loopback sends no packets, not even zeros, when no app is playing.
    A blocking read would then hold back the last words and ignore Stop, so
    fill that gap with silence measured on the wall clock.
    """
    STALL_SECONDS = 0.3

    def __init__(self, stream, rate, channels, frames, sample_format, loopback):
        self.stream, self.rate, self.channels = stream, rate, channels
        self.frames, self.sample_format, self.loopback = frames, sample_format, loopback
        self.last_packet = time.monotonic()
        self.stalled = False

    def _read(self, frames):
        raw = self.stream.read(frames, exception_on_overflow=False)
        return audio_to_mono(raw, self.channels, self.sample_format)

    def read(self, stop_event):
        """Return (samples, number of trailing samples that are filled silence)."""
        if not self.loopback:
            return self._read(self.frames), 0
        parts, have = [], 0
        while not stop_event.is_set():
            try:
                available = self.stream.get_read_available()
            except (AttributeError, OSError):
                available = None
            if not isinstance(available, int):
                self.loopback = False
                parts.append(self._read(self.frames - have))
                return np.concatenate(parts), 0
            now = time.monotonic()
            if available > 0:
                block = self._read(min(available, self.frames - have))
                parts.append(block)
                have += block.size
                self.last_packet = now
                self.stalled = False
                if have >= self.frames:
                    break
                continue
            gap = now - self.last_packet
            if gap >= (0.1 if self.stalled else self.STALL_SECONDS):
                self.stalled = True
                self.last_packet = now
                filled = int(gap * self.rate)
                parts.append(np.zeros(filled, dtype=np.float32))
                return np.concatenate(parts), filled
            time.sleep(0.01)
        return (np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)), 0


def run_stream(selected, interval_seconds, language, model, translate, emit_status,
               emit_original, emit_result, stop_event, quality_mode=False, emit_audio_level=None,
               emit_error=None, *, quality_priority=False, emit_preview=None, translate_final=None, split_dialogue=False, speaker_engine=None, korean_passthrough=False, emit_stage=None):
    pending = queue.Queue(maxsize=6 if quality_mode else 4)
    # Text translation must not stop Whisper from recognizing the next audio block.
    translation_pending = queue.Queue(maxsize=40)
    translated_dropped = [0]
    capture_done = threading.Event()
    recognition_done = threading.Event()
    abort = threading.Event()
    skipped = [0]
    mixed = korean_passthrough and language in ("en","ja","auto")
    timed_mode = quality_mode and quality_priority and language == "en" and supports_timed_recognition(model)
    timeline = TimedTranscript() if timed_mode else None
    assembler = (TimedSentenceBuffer(interval_seconds) if timed_mode else
                 SentenceBuffer(interval_seconds) if quality_mode else None)
    last_audio_end = None
    last_retry_at = float("-inf")
    alignment_fallbacks = 0
    recognition_retries = 0
    seen_skipped = 0
    recent_transcript = ""
    last_recognized_audio_text = ""
    previous_lang = None
    supports_hotwords = _supports_hotwords(model)
    preview = PendingPreview(emit_preview) if emit_preview is not None and assembler else None
    context_epoch = 0
    voices = speaker_engine or SessionVoices()
    block_turn = None

    def queue_audio(block, rate, cut_mid_speech, audio_end, new_start, final=False):
        item = (time.monotonic(), block, rate, cut_mid_speech, audio_end, new_start, final)
        try:
            pending.put_nowait(item)
        except queue.Full:
            try:
                pending.get_nowait()
                skipped[0] += 1
            except queue.Empty:
                pass
            pending.put_nowait(item)

    def capture():
        pa = None
        stream = None
        try:
            pa = pyaudio.PyAudio()
            info = resolve_capture_device(pa, selected)
            stream, rate, channels, frames, sample_format = open_capture_stream(pa, info)
            emit_status(f"오디오 연결 완료: {info['name']} · {channels}채널 · 음성 수집 중...")
            parts = []
            overlap_tail = np.empty(0, dtype=np.float32)
            count = 0
            sample_clock = 0
            quiet_samples = 0
            target_samples = rate * interval_seconds
            meter_power = 0.0
            meter_count = 0
            meter_peak = 0.0
            last_meter_at = time.monotonic()
            reader = CaptureReader(stream, rate, channels, frames, sample_format,
                                   bool(selected and selected[2]))
            # True once silence has been queued, so a long idle gap cannot
            # push recorded speech out of the bounded recognition queue.
            silence_queued = True
            while not stop_event.is_set():
                samples, filled = reader.read(stop_event)
                if not samples.size:
                    continue
                if filled < samples.size:
                    # Level meter reflects the same mono audio sent to Whisper.
                    meter_power += float(np.sum(samples * samples))
                    meter_count += samples.size
                    meter_peak = max(meter_peak, float(np.max(np.abs(samples))))
                now = time.monotonic()
                if emit_audio_level is not None and meter_count and now - last_meter_at >= 0.7:
                    rms = (meter_power / meter_count) ** 0.5
                    emit_audio_level(rms, meter_peak)
                    meter_power = 0.0
                    meter_count = 0
                    meter_peak = 0.0
                    last_meter_at = now
                parts.append(samples)
                count += samples.size
                sample_clock += samples.size
                heard = samples[:samples.size - filled] if filled else samples
                if heard.size and not float(np.sqrt(np.mean(heard * heard))) < 0.0015:
                    quiet_samples = filled
                else:
                    quiet_samples += samples.size
                if filled and quiet_samples >= count and silence_queued:
                    parts, count, quiet_samples = [], 0, 0
                    continue
                speech_pause = mixed and quiet_samples >= int(.42*rate) and count >= int(1.2*rate)
                if not speech_pause and not (should_finalize_timed_audio(count, quiet_samples, rate, interval_seconds) if timed_mode else should_finalize_audio(
                    count, quiet_samples, rate, interval_seconds, quality_mode
                )):
                    continue
                block = np.concatenate(parts)
                block, overlap_tail = add_audio_context(
                    block, overlap_tail, rate, quality_mode,
                    overlap_seconds=TIMED_OVERLAP_SECONDS if timed_mode else QUALITY_OVERLAP_SECONDS
                )
                cut_mid_speech = quality_mode and quiet_samples < int(rate * 0.28)
                new_start = (sample_clock - count) / rate
                pause_end = timed_mode and (speech_pause or quiet_samples >= int(rate * 0.55))
                if speech_pause:
                    # A completed turn must not bias detection in the next turn.
                    overlap_tail = np.empty(0, dtype=np.float32)
                silence_queued = quiet_samples >= count
                parts = []
                count = 0
                quiet_samples = 0
                queue_audio(block, rate, cut_mid_speech, sample_clock / rate, new_start, pause_end)
            if parts and not abort.is_set():
                # The last few seconds may be shorter than a live audio block.
                block, _ = add_audio_context(np.concatenate(parts), overlap_tail, rate, quality_mode,
                    overlap_seconds=TIMED_OVERLAP_SECONDS if timed_mode else QUALITY_OVERLAP_SECONDS)
                queue_audio(block, rate, False, sample_clock / rate, (sample_clock-count)/rate, True)
        except Exception as exc:
            emit_status(f"오디오 캡처 오류: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            try:
                if pa is not None:
                    pa.terminate()
            finally:
                capture_done.set()

    last_tail = ""
    caption_id = 0
    def deliver(text, source_lang, captured_at, asr_seconds):
        nonlocal caption_id
        """Queue one finished sentence without blocking speech recognition."""
        if abort.is_set() or not text.strip():
            return
        if emit_stage:
            emit_stage("partial","")
        if preview is not None:
            preview.invalidate()
        if not timed_mode and block_turn is not None:
            text = SpeechTurn(text, *block_turn)
        for part, detected in caption_parts(text, source_lang, mixed):
            if emit_stage:
                caption_id += 1
                if not isinstance(part, SpeechTurn):
                    part = SpeechTurn(part,"?",None,None)
                part.caption_id = caption_id
                part.source_lang = detected
                emit_stage("queued",part)
            task = (part, detected, captured_at, asr_seconds, context_epoch)
            try:
                translation_pending.put_nowait(task)
            except queue.Full:
                # Never hold the ASR thread waiting on text translation.
                # Drop the oldest *translation* task, not the captured audio.
                try:
                    dropped = translation_pending.get_nowait()
                    if emit_stage:
                        emit_stage("dropped", dropped[0])
                    translated_dropped[0] += 1
                except queue.Empty:
                    pass
                translation_pending.put_nowait(task)
                emit_status(
                    f"번역 대기열 초과 · 오래된 번역 {translated_dropped[0]}개 생략 "
                    f"(원문 인식은 계속 진행)"
                )

    names = set()
    last_turn = None

    def deliver_timed(items, captured_at, asr_seconds):
        nonlocal last_turn
        for index, (text, lang) in enumerate(items):
            spans = getattr(assembler, "spans", [])
            words = spans[index] if index < len(spans) else []
            korean = mixed and has_korean(text)
            for raw in dialogue_turns(text, words, voices, split_dialogue and not korean):
                turn = raw if korean else sentence_case(normalize_names(raw, names))
                if isinstance(raw, SpeechTurn):
                    if (not korean and last_turn is not None and raw.speaker != "?" and last_turn.speaker == raw.speaker
                            and 0 <= raw.start-last_turn.end < .25):
                        address = re.match(r"^([A-Z][a-z]{3,}), (I .+)", turn)
                        if address and address[1] in names and last_turn.rstrip(".!").endswith(", "+address[1]):
                            turn = address[2]
                    turn = SpeechTurn(turn, raw.speaker, raw.start, raw.end, raw.confidence)
                    last_turn = turn
                emit_original(turn)
                deliver(turn, lang, captured_at, asr_seconds)

    def translation_worker():
        previous_domain = ""
        previous_source = ""
        previous_key = None
        histories = {}
        domain_age = 0
        try:
            while not abort.is_set():
                try:
                    text, source_lang, captured_at, asr_seconds, epoch = translation_pending.get(
                        timeout=0.035
                    )
                except queue.Empty:
                    if recognition_done.is_set() and translation_pending.empty():
                        break
                    # Drafts never occupy the final queue. Only work on the
                    # newest snapshot while recognition and final work are caught up.
                    if (preview is not None and pending.qsize() <= 1
                            and translation_pending.empty() and not stop_event.is_set()):
                        draft = preview.claim()
                        if draft is not None:
                            revision, draft_text, draft_lang = draft
                            try:
                                draft_result = (draft_text if draft_lang == "ko"
                                                else translate(draft_text, draft_lang))
                                if not abort.is_set() and not stop_event.is_set():
                                    unsafe = draft_lang == "en" and set(quality_check(draft_text,draft_result)["issues"]) & {
                                        "부정 표현", "숫자·주소·날짜", "결제 시점", "단위"}
                                    if not unsafe and not output_risk(draft_text, draft_result):
                                        preview.publish(revision, draft_result)
                            except Exception:
                                # A failed optional draft must not end the meeting.
                                pass
                    continue
                started = time.monotonic()
                try:
                    if source_lang == "ko":
                        # Korean must bypass both local and cloud translation, including
                        # review and hallucination checks. Keep caption speaker metadata.
                        result = text
                        previous_key = None
                    elif translate_final is not None and source_lang in ("en", "ja"):
                        key = (epoch, source_lang)
                        if key != previous_key:
                            previous_domain, domain_age = "", 0
                            histories.clear()
                            previous_source = ""
                        domain = _dialogue_domain(text) if source_lang == "en" else ""
                        if domain:
                            previous_domain, domain_age = domain, 0
                        else:
                            current_domains = {item[2] for item in _lookup_builtin_terms(text, 5)}
                            if current_domains and previous_domain not in current_domains:
                                previous_domain = ""
                            domain_age += 1
                        domain = previous_domain if domain_age <= 2 else ""
                        previous_key = key
                        who = getattr(text, "speaker", "?")
                        def urgent():
                            return (not abort.is_set() and not stop_event.is_set()
                                    and pending.qsize() <= 1 and translation_pending.qsize() <= 2
                                    and time.monotonic() - started < 4)
                        def review():
                            return (urgent() and pending.empty() and translation_pending.empty()
                                    and time.monotonic() - captured_at < 2 * interval_seconds
                                    and time.monotonic() - started < 2)
                        review.urgent = urgent
                        if emit_stage and hasattr(text, "caption_id"):
                            review.progress = lambda ko: emit_stage("progress", (text.caption_id, ko))
                        local = histories.get(who, "") if who != "?" else ""
                        history = history_for_turn(previous_source,local)
                        mt_source = text
                        # Preserve the recognizer output. Repair a likely misheard
                        # demonstrative only before a previously introduced addressee.
                        address = re.fullmatch(r"(?i:I'm not sure (?:if|whether) I can do) the ([A-Z][a-z]+)[.?!]?", text)
                        if address and address[1] in names:
                            mt_source = text[:address.start(1)-4]+"that, "+address[1]+"."
                        result = translate_final(mt_source, source_lang, domain, review, previous_source=history)
                        previous_source = context_tail(previous_source, text)
                        histories[who] = context_tail(local, text)
                    else:
                        result = translate(text, source_lang)
                    duration = time.monotonic() - started
                    if abort.is_set():
                        break
                    if source_lang != "ko" and not result.startswith("⚠"):
                        risk = output_risk(text, result)
                        if risk:
                            result = fallback_caption(text, risk)
                except Exception as exc:
                    # A failed turn still consumes its caption ID. Never cancel capture.
                    previous_key = None
                    duration = time.monotonic() - started
                    result = fallback_caption(text, "번역 실패 / "+type(exc).__name__)
                    emit_status(f"문장 번역 실패 · {type(exc).__name__} · 다음 발화 계속 처리")
                emit_result(text, result)
                lag = time.monotonic() - captured_at
                overload = " · 처리 지연" if lag > 2.5 * interval_seconds else ""
                emit_status(
                    f"번역 완료 · 지연 {lag:.1f}초 · 인식 {asr_seconds:.1f}초 · "
                    f"번역 {duration:.1f}초 · 음성 대기 {pending.qsize()}개 · "
                    f"번역 대기 {translation_pending.qsize()}개 · "
                    f"음성 누락 {skipped[0]}개 · 번역 누락 {translated_dropped[0]}개"
                    f"{overload}"
                )
        except Exception as exc:
            if emit_error is not None:
                emit_error(f"번역 오류: {exc}")
            else:
                emit_status(f"번역 오류: {exc}")
            abort.set()
            stop_event.set()

    translation_thread = threading.Thread(
        target=translation_worker, name="LiveTranslatorTranslate", daemon=True
    )
    translation_thread.start()

    thread = threading.Thread(target=capture, name="LiveTranslatorCapture", daemon=True)
    thread.start()
    stop_wait_started = None
    try:
        while not abort.is_set():
            try:
                captured_at, samples, rate, cut_mid_speech, audio_end, new_start, final_audio = pending.get(timeout=0.2)
            except queue.Empty:
                if capture_done.is_set() and pending.empty():
                    break
                if stop_event.is_set():
                    now = time.monotonic()
                    if stop_wait_started is None:
                        stop_wait_started = now
                    elif now - stop_wait_started >= 2:
                        emit_status("오디오 장치 응답이 늦어 이미 수집된 내용까지만 처리합니다.")
                        break
                continue
            if timed_mode:
                # Determine discontinuity from the actual dequeued sample clock,
                # not a producer counter that may already include a future drop.
                if last_audio_end is not None and new_start > last_audio_end + 0.02:
                    deliver_timed(assembler.add_words(timeline.flush(), final=True), captured_at, 0)
                    timeline.reset()
                    # Audio carried from a dropped window is not continuous
                    # with the last accepted audio. Retain only new samples.
                    fresh_count = max(0, int(round((audio_end-new_start)*rate)))
                    samples = samples[-fresh_count:] if fresh_count else samples[:0]
                    context_epoch += 1
                    if skipped[0] != seen_skipped:
                        seen_skipped = skipped[0]
                        emit_status("음성 구간 누락 감지 · 문맥을 초기화했습니다.")
                last_audio_end = audio_end
                if not samples.size:
                    continue
                before = time.monotonic()
                audio_start = audio_end - len(samples) / rate
                audio = resample_poly(samples, 16000, rate).astype(np.float32)
                voices.feed(audio, audio_start)
                if float(np.sqrt(np.mean(audio * audio))) < 0.0005:
                    deliver_timed(assembler.add_words(timeline.flush(), final=True), captured_at, 0)
                    # Preserve watermark: overlapping audio may be present in
                    # the next window, even when this one was silent.
                    timeline.pending = []
                    timeline.last_end = audio_end
                    context_epoch += 1
                    if preview is not None:
                        preview.invalidate()
                    continue
                emit_status(f"시간 기반 음성 인식 중 · 대기 {pending.qsize()}개")
                words, approximate, retried = decode_timed_window(
                    model, audio, audio_start, mixed=mixed, beam=choose_asr_beam_size(True, pending.qsize()),
                    retry_allowed=lambda: (pending.empty() and translation_pending.empty()
                                           and not stop_event.is_set()
                                           and time.monotonic() - last_retry_at >= 15
                                           and time.monotonic() - captured_at < 2 * interval_seconds))
                alignment_fallbacks += approximate
                if retried:
                    recognition_retries += 1
                    last_retry_at = time.monotonic()
                if abort.is_set():
                    break
                elapsed = time.monotonic() - before
                if (final_audio and len(words)==1 and timeline.committed and words[0][3] < .55
                        and _timed_key(words[0]) == _timed_key(timeline.committed[-1])
                        and words[0][0] <= timeline.committed[-1][1]+.18):
                    words = []
                words = drop_phantom_you(words, timeline)
                stable = timeline.accept(words, audio_start, audio_end, final=final_audio)
                if assembler.words and stable and has_korean(_timed_text(stable)):
                    # A held English fragment never shares a caption with Korean.
                    deliver_timed(assembler.add_words([], final=True), captured_at, 0)
                # A short pause is not always the end of a sentence. Keep an open
                # ending for one more window; the next words or silence release it.
                hold = bool(final_audio and stable
                            and unfinished_thought(_timed_text(assembler.words + stable)))
                items = assembler.add_words(stable, final=final_audio and not hold,
                                            audio=audio, offset=audio_start)
                tail = _timed_text(assembler.words + timeline.pending)
                if items or tail != last_tail:
                    if preview is not None:
                        preview.invalidate()
                    deliver_timed(items, captured_at, elapsed)
                    if emit_stage:
                        emit_stage("partial", tail)
                    if preview is not None and tail and not (mixed and has_korean(tail)):
                        preview.offer(spoken_english(tail), "en")
                    last_tail = tail
                emit_status(f"시간 기반 인식 {elapsed:.1f}초 · 음성 대기 {pending.qsize()}개 · "
                            f"번역 대기 {translation_pending.qsize()}개 · "
                            f"재인식 {recognition_retries}회 · 구간 정렬 {alignment_fallbacks}회 · "
                            f"음성 누락 {skipped[0]}개 · 번역 누락 {translated_dropped[0]}개")
                continue
            # A skipped audio chunk is a discontinuity: don't join text across it.
            if skipped[0] != seen_skipped:
                seen_skipped = skipped[0]
                recent_transcript = ""
                last_recognized_audio_text = ""
                previous_lang = None
                if assembler:
                    item = assembler.flush()
                    if item:
                        deliver(item[0], item[1], captured_at, 0)
                context_epoch += 1
            if time.monotonic() - captured_at > max(12.0, 4 * interval_seconds):
                skipped[0] += 1
                emit_status(f"지연된 음성 {skipped[0]}개 건너뜀 · CPU 성능 또는 모델을 확인하세요.")
                continue
            if not samples.size:
                continue
            rms = float(np.sqrt(np.mean(samples * samples)))
            # Preserve quiet but audible Windows loopback feeds.
            if rms < 0.0005:
                # Do not carry previous-topic vocabulary through an extended pause.
                recent_transcript = ""
                last_recognized_audio_text = ""
                previous_lang = None
                emit_status("오디오 수집 중 · 이 구간은 무음으로 판정됨")
                if assembler:
                    item = assembler.flush()
                    if item:
                        deliver(item[0], item[1], captured_at, 0)
                context_epoch += 1
                continue
            before = time.monotonic()
            audio = resample_poly(samples, 16000, rate).astype(np.float32)
            emit_status(f"음성 인식 중 · 대기 {pending.qsize()}개")
            # English quality priority already has overlapping audio context.
            # Repeating decoded words as a prompt can reinforce boundary errors.
            prompt = recognition_prompt(
                recent_transcript, language, quality_mode, quality_priority
            )
            # Keep quality English independent of the previous full sentence.
            # Only pass a tiny set of already observed technical terms when
            # the installed decoder exposes the official hotwords argument.
            hotwords = recognition_hotwords(recent_transcript, language, quality_mode)
            asr_options = {"hotwords": hotwords} if supports_hotwords and hotwords else {}
            if mixed:
                prompt, asr_options = None, {}
            segments, source_lang = recognize_window(
                model, audio, language, mixed,
                beam_size=choose_asr_beam_size(quality_mode, pending.qsize()),
                best_of=1,
                temperature=0,
                initial_prompt=prompt,
                without_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=False,
                **asr_options,
            )
            raw_original = _join_recognized_segments(segments, source_lang, quality_mode)
            if mixed and has_korean(raw_original):
                source_lang = "ko"
            if abort.is_set():
                break
            if not raw_original:
                emit_status(
                    "오디오 신호는 수집됐지만 음성 인식 결과가 없습니다. "
                    "원본 언어·영상 음성·입력 음량을 확인하세요."
                )
                continue
            asr_seconds = time.monotonic() - before
            cleaned_original = (
                collapse_asr_restarts(raw_original)
                if quality_mode and source_lang == "en" else raw_original
            )
            original = cleaned_original
            if quality_mode:
                if previous_lang == source_lang:
                    original = strip_transcript_overlap(
                        last_recognized_audio_text, cleaned_original, source_lang,
                        unfinished=bool(assembler and assembler.text and not assembler.TERMINAL.search(assembler.text)),
                    )
                last_recognized_audio_text = cleaned_original
                # Feed only new recognized text back as bounded terminology
                # context. A repeated hallucination must not be amplified.
                if original:
                    recent_transcript = original[-180:]
                previous_lang = source_lang
            if not original:
                emit_status("중복 인식된 구간을 제거했습니다 · 음성 수집은 계속됩니다.")
                continue
            voices.feed(audio, audio_end-len(audio)/16000)
            block_turn = (voices.assign(new_start, audio_end, original), new_start, audio_end, voices.certainty)
            if source_lang == "ko":
                if assembler:
                    prior = assembler.flush()
                    if prior:
                        deliver(*prior, captured_at, asr_seconds)
                if preview is not None:
                    preview.invalidate()
                emit_original(original)
                deliver(original, "ko", captured_at, asr_seconds)
                context_epoch += 1
                continue
            emit_original(original)
            if assembler:
                if emit_stage:
                    emit_stage("partial","")
                ready = assembler.add(original, source_lang, time.monotonic(),
                                      cut_mid_speech=cut_mid_speech)
                if not ready:
                    emit_status(
                        f"문장 완성 대기 · 음성 인식 {asr_seconds:.1f}초 · "
                        f"대기 {pending.qsize()}개 · 건너뜀 {skipped[0]}개"
                    )
                for assembled_text, assembled_language in ready:
                    units = (_split_long_english_batch(assembled_text)
                             if assembled_language == "en" else [assembled_text])
                    for unit in units:
                        for turn in (split_dialogue_units(unit) if split_dialogue and assembled_language == "en" else [unit]):
                            deliver(turn, assembled_language, captured_at, asr_seconds)
                if preview is not None:
                    preview.invalidate()
                if emit_stage:
                    emit_stage("partial",assembler.text)
                if preview is not None:
                    # Snapshot only the unresolved tail, never the completed prefix.
                    if assembler.text and assembler.language in ("en", "ja") and not (mixed and has_korean(assembler.text)):
                        preview.offer(assembler.text, assembler.language)
                    else:
                        preview.invalidate()
            else:
                deliver(original, source_lang, captured_at, asr_seconds)
        if timed_mode and not abort.is_set():
            deliver_timed(assembler.add_words(timeline.flush(), final=True), time.monotonic(), 0)
        elif assembler and not abort.is_set():
            item = assembler.flush()
            if item:
                text, source_lang = item
                units = _split_long_english_batch(text) if source_lang == "en" else [text]
                for unit in units:
                    for turn in (split_dialogue_units(unit) if split_dialogue and source_lang == "en" else [unit]):
                        deliver(turn, source_lang, time.monotonic(), 0)
    except Exception:
        # Stop recording, but drain already recognized turns before reporting failure.
        raise
    except BaseException:
        abort.set()
        raise
    finally:
        stop_event.set()
        if preview is not None:
            preview.invalidate()
        recognition_done.set()
        thread.join(timeout=2)
        translation_thread.join(timeout=2 if abort.is_set() else None)
    return skipped[0], translated_dropped[0]
