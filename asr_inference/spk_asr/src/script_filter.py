"""Script filter: keep only Vietnamese / English text in ASR output.

Removes text in other scripts that the ASR sometimes hallucinates (Chinese, Japanese, Korean, Thai, Cyrillic,
Arabic, emoji, ...) and folds Latin letters that Vietnamese does not use to plain ASCII:
  "chúng ta họp 你好"  -> "chúng ta họp"        "OK吧 anh" -> "OK anh"
  "Müller nói naïve"   -> "Muller nói naive"    "ＯＫ"     -> "OK"
Vietnamese and English words are never changed. Words that only use letters shared with Vietnamese (French
"café") cannot be told apart and are kept as they are. Translating foreign words or re-spelling phonetic
English ("phây búc" -> "Facebook") is NOT done (needs a dictionary / model).

Steps (per segment):
  1. full-width ASCII (ＡＢＣ１２３，) -> ASCII, ideographic space -> space, ligatures (ﬁ) -> letters,
     invisible format characters (zero-width space, BOM, ...) removed; then Unicode NFC
  2. fold_latin: a word (run of letters) with a Latin letter outside the Vietnamese alphabet, or a stray
     combining mark, is folded to ASCII (ü->u, ñ->n, ß->ss, æ->ae, ø->o, ł->l ...).
     fold_latin false: such words are removed instead.
  3. every run of characters outside ALLOWED (Vietnamese/English letters, digits, ASCII punctuation, … “ ” ‘ ’ – —,
     whitespace, extra_chars) is replaced by a space; spaces are collapsed.
action:
  auto    remove the foreign text; drop the segment if fewer than min_words words remain
  remove  never drop (an empty text is then handled like any empty segment)
  drop    drop any segment that contains foreign text (folded Latin is not foreign)
A segment that needs no change is returned exactly as it was (not even NFC-normalized).
"""
import csv
import os
import re
import unicodedata

ACTIONS = ("auto", "remove", "drop")

# Vietnamese alphabet after NFC (ASCII + 134 precomposed letters); the regex class body
VI_LETTERS = ("A-Za-z"
              "ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúý"   # Latin-1 letters used in Vietnamese
              "ĂăĐđĨĩŨũƠơƯư"                        # Latin Extended-A/B letters used in Vietnamese
              "Ạ-ỹ")                     # Ạ ... ỹ : the Vietnamese block of Latin Extended Additional
PUNCT = r"!-/:-@\[-`{-~…“”‘’–—"                     # ASCII punctuation + common typography
_VI_RE = re.compile(f"[{VI_LETTERS}]")
# tags that are not speech: [noise], [tiếng nói ngắn], <unk>, (cười). "( ... )" around several words is NOT a tag
_TAGS = re.compile(r"\[[^\[\]]*\]|<[^<>]*>|\([^()\s]*\)")


def count_words(text):
    """Words with a letter or digit, tags and pure punctuation excluded."""
    return sum(any(c.isalnum() for c in w) for w in _TAGS.sub(" ", text).split())

# letters that NFD does not decompose into ASCII + marks
_FOLD_MAP = {"ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O",
             "ł": "l", "Ł": "L", "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ı": "i", "ħ": "h", "Ħ": "H",
             "ŧ": "t", "Ŧ": "T", "ŀ": "l", "Ŀ": "L", "ĸ": "k", "ſ": "s", "ŉ": "n"}


def _is_latin_letter(c):
    return c.isalpha() and unicodedata.name(c, "").startswith("LATIN")


def _width_fold(text):
    """Step 1: full-width ASCII -> ASCII, U+3000 -> space, ligatures -> letters, drop format chars, NFC."""
    out = []
    for c in text:
        o = ord(c)
        if 0xFF01 <= o <= 0xFF5E:
            out.append(chr(o - 0xFEE0))
        elif o == 0x3000:
            out.append(" ")
        elif 0xFB00 <= o <= 0xFB06:
            out.append(unicodedata.normalize("NFKC", c))
        elif unicodedata.category(c) == "Cf":
            continue
        else:
            out.append(c)
    return unicodedata.normalize("NFC", "".join(out))


def fold_word(w):
    """Latin letters of w -> ASCII (marks dropped, special letters mapped); đ/Đ and non-Latin chars kept."""
    out = []
    for c in w:
        if c in "đĐ":
            out.append(c)
        elif c in _FOLD_MAP:
            out.append(_FOLD_MAP[c])
        elif _is_latin_letter(c):
            out.append("".join(x for x in unicodedata.normalize("NFD", c) if unicodedata.category(x) != "Mn"))
        elif unicodedata.category(c) == "Mn":
            continue  # stray combining mark
        else:
            out.append(c)
    return "".join(out)


class ScriptFilter:
    def __init__(self, action="auto", fold_latin=True, min_words=1, extra_chars="", **_):
        if action not in ACTIONS:
            raise ValueError(f"segment.script_filter.action must be one of {ACTIONS}, got {action!r}")
        self.action, self.fold_latin, self.min_words = action, bool(fold_latin), int(min_words)
        extra = "".join(re.escape(c) for c in dict.fromkeys(str(extra_chars or "")))
        self.foreign = re.compile(f"[^{VI_LETTERS}0-9\\s{PUNCT}{extra}]+")

    @classmethod
    def from_cfg(cls, cfg):
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in dict(cfg).items() if k not in ("enabled", "save_report")})

    @staticmethod
    def _needs_fold(word):
        return any((_is_latin_letter(c) and not _VI_RE.match(c)) or unicodedata.category(c) == "Mn" for c in word)

    def clean(self, text):
        """-> (cleaned text, list of foreign runs removed, list of 'old->new' folds)."""
        t = _width_fold(text or "")
        folds = []

        def word(m):
            w = m.group(0)
            if not self._needs_fold(w):
                return w
            if not self.fold_latin:
                folds.append(f"{w}->")
                return " "
            f = fold_word(w)
            folds.append(f"{w}->{f}")
            return f
        t = re.sub(r"(?:[^\W\d_]|[̀-ͯ᪰-᫿᷀-᷿⃐-⃿︠-︯])+", word, t)
        foreign = self.foreign.findall(t)
        t = self.foreign.sub(" ", t)
        return " ".join(t.split()), foreign, folds

    def process(self, text):
        """-> (new_text or None if the segment is dropped, record dict or None if nothing changed)."""
        text = text or ""
        new, foreign, folds = self.clean(text)
        if not foreign and not folds and _width_fold(text) == unicodedata.normalize("NFC", text):
            return text, None  # nothing to do: keep the original text as it is (no NFC, no re-spacing)
        has_foreign = bool(foreign) or (not self.fold_latin and bool(folds))
        n_words = count_words(new)
        if self.action == "drop" and has_foreign:
            act = "drop"
        elif self.action == "auto" and n_words < self.min_words:
            act = "drop"
        elif has_foreign:
            act = "cleaned"
        else:
            act = "folded"
        if act != "drop" and new == text:
            return text, None
        rec = dict(n_foreign_chars=sum(len(x) for x in foreign), foreign=" ".join(foreign),
                   folded=" ".join(folds), action=act, text=text)
        if act == "drop":
            return None, rec
        rec["new_text"] = new
        return new, rec

    def __call__(self, items, get=lambda x: x["text"], set_=None, describe=None):
        """items: STM rows (dicts) or Segment objects. Returns (kept items, records of changed ones)."""
        set_ = set_ or (lambda x, t: x.__setitem__("text", t))
        kept, recs = [], []
        for x in items:
            new, rec = self.process(get(x))
            if rec is None:
                kept.append(x)
                continue
            recs.append(dict(**(describe(x) if describe else {}), **rec))
            if new is not None:
                set_(x, new)
                kept.append(x)
        return kept, recs


def stats(recs):
    n = {a: sum(r["action"] == a for r in recs) for a in ("cleaned", "folded", "drop")}
    return f"script: {n['cleaned']} cleaned, {n['folded']} folded, -{n['drop']} dropped"


def save_report(recs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = ["start", "end", "speaker", "n_foreign_chars", "foreign", "folded", "action", "text", "new_text"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(recs, key=lambda r: r.get("start", 0)):
            w.writerow(r)
