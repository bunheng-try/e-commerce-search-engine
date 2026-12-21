"""A small question-answering bot over the catalogue. No AI model is involved."""
import re
from dataclasses import dataclass, field

from .config import TOP_K
from .recommender import MISSING, alternatives, numeric_attributes, recommend
from .search import SearchEngine

HELP = """Hello! Ask me about the products in the catalogue. For example:
- wireless router under $20
- cheapest laptop with 16gb ram
- compare iphone 16 and samsung galaxy s25
- which one has the biggest battery?
- how much ram does the first one have?
- show me something similar"""

FILLER = re.compile(
    r"\b(?:please|can|could|would|you|i|im|i'm|me|my|we|show|find|get|give|search|look|looking|want|need|buy|tell|"
    r"suggest|recommend|recommendation|any|some|something|is|are|was|do|does|did|have|has|there|"
    r"what|whats|what's|which|how|much|many|about|a|an|the|of|one|ones|should|best|good|better|great|nice|"
    r"hi|hello|hey|ok|okay|thanks|product|products|option|options|item|items|also|and|with|for|in|"
    r"sell|stock|available|it|its|them|they|these|those|that|this|to)\b", re.I)

ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
            "fourth": 3, "4th": 3, "fifth": 4, "5th": 4}

ATTRIBUTES = [
    (r"battery(?: life| capacity| size)?", ("Battery Capacity", "Battery Type")),
    (r"ram", ("RAM", "Memory")),
    (r"storage|disk(?: space)?|ssd", ("Storage",)),
    (r"processor|cpu|chip(?:set)?", ("Processor", "Processor Brand")),
    (r"screen(?: size)?|display(?: size)?", ("Display Size", "Screen Size")),
    (r"graphics(?: card)?|gpu", ("Graphics",)),
    (r"(?:wireless )?speed", ("Wireless Speed", "Speed")),
    (r"warranty", ("Warranty Summary",)),
    (r"colou?rs?", ("Color", "Dial Color", "Strap Color")),
    (r"material|fabric|made (?:of|from)", ("Fabric", "Outer Material", "Material", "Strap Material")),
    (r"weigh(?:t|s)?|heavy", ("Weight",)),
    (r"water ?(?:proof|resistant|resistance)", ("Water Resistant", "Water Resistance Depth")),
]
PRICE_WORDS = r"price|cost|costs|how much(?= is| are| does| do|\s*\??$)"
QUESTION = re.compile(r"^\s*(?:what|whats|what's|how|is|are|does|do|tell me)\b", re.I)
PRONOUN = re.compile(r"\b(?:it|its|that one|this one|that|this)\b", re.I)
GROUP = re.compile(r"\b(?:them|these|those|they|all|both|of the (?:five|four|three|two))\b", re.I)


OFF_TOPIC = re.compile(r"^\s*(?:who|when|where|why)\b|\b(?:weather|news|joke|president|football|your name)\b", re.I)


@dataclass
class Answer:
    text: str
    products: list[dict] = field(default_factory=list)
    compare: bool = False


def money(product: dict) -> str:
    return f"${product['price']:,.2f}"


class ShopBot:
    def __init__(self, engine: SearchEngine):
        self.engine = engine
        self.shown: list[dict] = []
        self.focus: dict | None = None
        self.query = ""
        self.offset = 0

    def referenced(self, text: str) -> list[dict]:
        """Products meant by 'the first two', 'number 3', 'the last one', 'them' or 'it'."""
        low = text.lower()
        count = re.search(r"\bfirst (two|three|four|five|[2-5])\b", low)
        if count:
            n = {"two": 2, "three": 3, "four": 4, "five": 5}.get(count[1]) or int(count[1])
            return self.shown[:n]
        picks = [(m.start(), ORDINALS[m[0]]) for m in re.finditer(r"\b(?:" + "|".join(ORDINALS) + r")\b", low)]
        picks += [(m.start(), int(m[1]) - 1) for m in re.finditer(r"(?:\bnumber |\bno\.? |#)(\d)\b", low)]
        picks += [(m.start(), len(self.shown) - 1) for m in re.finditer(r"\blast one\b", low)]
        found = [self.shown[i] for _, i in sorted(picks) if 0 <= i < len(self.shown)]
        if found or picks:
            return found
        if GROUP.search(low):
            return list(self.shown)
        if PRONOUN.search(low) and self.focus:
            return [self.focus]
        return []

    @staticmethod
    def topic(text: str, *remove: str) -> str:
        """What is left after removing question words: the thing to search for."""
        for pattern in remove:
            text = re.sub(rf"\b(?:{pattern})\b", " ", text, flags=re.I)
        text = re.sub(r"[?!,;]|\.(?=\s|$)", " ", text)
        return re.sub(r"\s+", " ", FILLER.sub(" ", text)).strip()

    def remember(self, products: list[dict]) -> None:
        self.shown = products
        self.focus = products[0] if products else None

    def covered(self, response: dict) -> list[dict]:
        """Results that contain every word of the query."""
        return [p for p in response["results"]
                if self.engine.covers(response["terms"], self.engine.doc_of[p["product_id"]])]

    def exact(self, response: dict) -> bool:
        """Does the best result contain every word that was asked for?"""
        return (bool(response["results"]) and not response["unmatched"]
                and self.covered({**response, "results": response["results"][:1]}) != [])

    @staticmethod
    def notes(response: dict) -> str:
        """State corrections, price limits and words that matched nothing."""
        lines = []
        if response["correction"]["changes"]:
            lines.append(f"I searched for \"{response['correction']['corrected']}\".")
        if response["unmatched"]:
            lines.append("Nothing in the catalogue matches: " + ", ".join(response["unmatched"]) + ".")
        low, high = response["price_limits"]
        if low is not None or high is not None:
            lines.append("Price limit:" + (f" from ${low:,.2f}" if low is not None else "")
                         + (f" up to ${high:,.2f}" if high is not None else "") + ".")
        return "\n".join(lines) + ("\n" if lines else "")

    def closest(self, response: dict) -> dict | None:
        """Best result that at least has the first word: for "iphone 99" an iPhone, not "99 Boots"."""
        if not response["results"] or not response["terms"]:
            return None
        return next((p for p in response["results"]
                     if self.engine.covers(response["terms"][:1], self.engine.doc_of[p["product_id"]])), None)

    def not_found(self, response: dict) -> Answer:
        return Answer(self.notes(response) + "I could not find that. I only know the products in this "
                      "catalogue: electronics, footwear and clothing. Try a product or brand name.")

    def reply(self, message: str) -> Answer:
        text = re.sub(r"\s+", " ", message).strip()[:300]
        low = text.lower()
        if not re.search(r"\w", text) or re.fullmatch(r"(?:hi|hello|hey|help|what can you do|start)[\s!?.]*", low):
            return Answer(HELP)
        if re.fullmatch(r"(?:thanks?|thank you|thx|ok(?:ay)?|bye|goodbye)(?: very much| a lot)?[\s!.]*", low):
            return Answer("You're welcome. Ask me about another product any time.")
        if re.fullmatch(r"(?:show |give |see )?(?:me )?(?:some )?(?:more|next)(?: results| options| products)?[\s?!.]*", low):
            return self.more()
        if OFF_TOPIC.search(low):
            return Answer("I can only answer questions about the products in this catalogue.")
        for intent in (self.compare, self.alternatives, self.extreme, self.superlative, self.attribute):
            answer = intent(text)
            if answer:
                return answer
        refs = self.referenced(text)
        if refs and not self.topic(text, *ORDINALS, r"number \d", "last", r"details?|specs?|specifications?|all|both|more"):
            return self.describe(refs)
        return self.search(text)

    def search(self, text: str) -> Answer:
        query = self.topic(text) or text
        response = self.engine.search(query)
        if not response["results"]:
            if not response["terms"] and response["price_limits"] != (None, None):
                return Answer("What kind of product should I look for in that price range?")
            return self.not_found(response)
        self.query, self.offset = query, TOP_K
        self.remember(response["results"])
        lead = "Here is what I found." if self.exact(response) else \
            "I found no product that matches every word. These are the closest."
        return Answer(self.notes(response) + lead, self.shown)

    def more(self) -> Answer:
        if not self.query:
            return Answer("Search for something first, then I can show more results.")
        products = self.engine.search(self.query, top_k=self.offset + TOP_K)["results"][self.offset:]
        if not products:
            return Answer("There are no more results for that search.")
        self.offset += TOP_K
        self.remember(products)
        return Answer("Here are more results.", products)

    def describe(self, products: list[dict]) -> Answer:
        if len(products) > 1:
            return Answer("Here they are.", products)
        product = self.focus = products[0]
        specs = "\n".join(f"- {k}: {v}" for k, v in list(product["specifications"].items())[:10])
        return Answer(f"{product['title']} costs {money(product)}.\n{specs or 'No specifications are listed.'}", products)

    def compare(self, text: str) -> Answer | None:
        low = text.lower()
        versus = re.search(r"\b(?:vs\.?|versus)(?:\s|$)", low)
        asked = re.search(r"\b(?:compare|comparison|differences? between)\b", low)
        either = re.search(r"\bbetter\b.*\bor\b", low)
        if not (versus or asked or either):
            return None
        refs, notes = self.referenced(text), ""
        products = refs[:4]
        if len(products) < 2:
            body = re.sub(r"\b(?:compare|comparison|differences? between|better)\b", " ", text, flags=re.I)
            split = r"\bvs\.?(?=\s)|\bversus\b" if versus else r"\band\b|\bwith\b|\bor\b|\bto\b|,"
            for part in re.split(split, body, flags=re.I)[:4]:
                side = self.topic(part)
                if not side or (refs and self.referenced(part)):
                    continue
                response = self.engine.search(side, top_k=None)
                chosen = {p["product_id"] for p in products}
                response["results"] = [p for p in response["results"] if p["product_id"] not in chosen]
                best = self.closest(response)
                if best is None:
                    return Answer(f"I could not find \"{side}\" in the catalogue, so I cannot compare it.")
                if not self.exact(response):
                    notes += f"I have no exact match for \"{side}\". The closest is {best['title']}.\n"
                products = products + [best]
            if len(products) < 2:
                return Answer("Name two products, for example: compare iphone 16 and galaxy s25. "
                              "Or search first and then say: compare the first two.")
        self.remember(products)
        cheapest = min(products, key=lambda p: p["price"])
        gap = max(p["price"] for p in products) - cheapest["price"]
        line = (f"{cheapest['title']} is the cheapest at {money(cheapest)}, ${gap:,.2f} less than the most expensive."
                if gap else f"They cost the same, {money(cheapest)}.")
        return Answer(notes + line, products, compare=True)

    def alternatives(self, text: str) -> Answer | None:
        pattern = r"alternatives?|similar|instead|something like|like (?:this|that|it)"
        if not re.search(rf"\b(?:{pattern})\b", text, re.I):
            return None
        refs = self.referenced(text)
        topic = self.topic(text, pattern, *ORDINALS, r"number \d")
        if refs or not topic:
            product = refs[0] if refs else self.focus
        else:
            response = self.engine.search(topic)
            if not response["results"]:
                return self.not_found(response)
            product = response["results"][0]
        if product is None:
            return Answer("Similar to which product? Name one, or search first.")
        found = alternatives(product, self.engine.products, {p["product_id"] for p in self.shown}, TOP_K)
        if not found:
            return Answer(f"I have nothing else in the category {product['category']}.")
        self.remember(found)
        return Answer(f"Similar to {product['title']} ({money(product)}):", found)

    def extreme(self, text: str) -> Answer | None:
        """'Which one has the biggest battery?', 'laptop with the most ram'."""
        match = re.search(r"\b(?:biggest|largest|most|highest|longest|fastest|greatest)\s+", text, re.I)
        if not match:
            return None
        for words, names in ATTRIBUTES:
            if not re.match(rf"(?:{words})\b", text[match.end():], re.I):
                continue
            topic, notes, pool = self.topic(text, match[0].strip(), words, "out"), "", self.shown
            if topic:
                response = self.engine.search(topic, top_k=None)
                notes, pool = self.notes(response), self.engine.matching(response)
                if not pool:
                    return self.not_found(response)
            if not pool:
                return Answer("Search for something first, then ask me that.")
            rated = [(v[n], p) for p in pool for v in [numeric_attributes(p)] for n in names if n in v]
            if not rated:
                return Answer(f"Those products do not list a comparable {names[0].lower()}.")
            best = max(value for value, _ in rated)
            winners = [p for value, p in rated if value == best]
            winner = min(winners, key=lambda p: (p["price"], p["product_id"]))
            if topic:
                self.remember([winner])
            self.focus = winner
            value = next(winner["specifications"][n] for n in names if n in winner["specifications"])
            tie = f" {len(winners)} products tie; this is the cheapest of them." if len(winners) > 1 else ""
            return Answer(f"{notes}Of {len(pool)} products, {winner['title']} has the highest "
                          f"{names[0].lower()}: {value}. It costs {money(winner)}.{tie}", [winner])
        return None

    def superlative(self, text: str) -> Answer | None:
        kinds = (("cheapest", r"cheapest|lowest price|least expensive|most affordable"),
                 ("best_value", r"best value(?: for money)?|best deal|value for money"),
                 ("best_specs", r"best specs?|best specifications?|most powerful|highest specs?"))
        for kind, pattern in kinds:
            if not re.search(rf"\b(?:{pattern})\b", text, re.I):
                continue
            topic, notes, pool = self.topic(text, pattern), "", self.shown
            if topic:
                response = self.engine.search(topic, top_k=None)
                if not response["results"]:
                    return self.not_found(response)
                notes, pool = self.notes(response), self.engine.matching(response)
                if not pool:
                    pool = response["results"][:TOP_K]
                    notes += "I found no product that matches every word, so I used the closest ones.\n"
            if not pool:
                return Answer("Of which products? For example: cheapest wireless router.")
            if kind == "cheapest":
                product = min(pool, key=lambda p: (p["price"], p["product_id"]))
                reason = f"Lowest price of {len(pool)} products"
            else:
                pick = recommend([], pool)[kind]
                product, reason = pick["product"], pick["reason"]
            if topic:
                self.query, self.offset = topic, 0
                self.remember([product])
            self.focus = product
            return Answer(f"{notes}{product['title']} at {money(product)}.\n{reason}.", [product])
        return None

    def attribute(self, text: str) -> Answer | None:
        """'How much is the second one?', 'what battery does the galaxy a17 have?'"""
        refs = self.referenced(text)
        if not (QUESTION.search(text) or refs):
            return None
        names, words = None, PRICE_WORDS
        for pattern, specs in ATTRIBUTES:
            if re.search(rf"\b(?:{pattern})\b", text, re.I):
                names, words = specs, pattern
                break
        if names is None and not re.search(rf"\b(?:{PRICE_WORDS})", text, re.I):
            return None
        notes = ""
        if not refs:
            topic = self.topic(text, PRICE_WORDS, words)
            if not topic:
                if not self.focus:
                    return Answer("Of which product? Name one, or search first.")
                refs = [self.focus]
            else:
                response = self.engine.search(topic, top_k=None)
                best = self.closest(response)
                if best is None:
                    return self.not_found(response)
                notes = self.notes(response)
                if not self.exact(response):
                    notes += f"I have no exact match for \"{topic}\". This is the closest.\n"
                refs = [best]
                self.remember(refs)
        self.focus = refs[0]
        lines = []
        for product in refs:
            if names is None:
                lines.append(f"{product['title']} costs {money(product)} "
                             f"({product['source']}).")
            else:
                found = [f"{n}: {product['specifications'][n]}" for n in names if n in product["specifications"]]
                lines.append(f"{product['title']}. {'; '.join(found) or names[0] + ': ' + MISSING.lower()}.")
        return Answer(notes + "\n".join(lines), refs if len(refs) == 1 else [])
