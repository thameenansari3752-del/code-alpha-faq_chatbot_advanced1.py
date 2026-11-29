"""
FAQ CHATBOT  -  NLP + TF-IDF + Cosine Similarity
=================================================
Features
  * Many topics, each stored as an easy-to-edit JSON file in ./topics/
  * Add topics / FAQs from the chat itself, from a CSV file, or from the GUI
  * NLP preprocessing with NLTK (falls back to a built-in cleaner if NLTK
    or its data is not installed, so the program always runs)
  * Hybrid matching: word TF-IDF + character n-gram TF-IDF (handles typos)
  * Confidence score, "did you mean" suggestions, small-talk replies
  * Optional Tkinter chat window  ->  python faq_chatbot.py --gui

Install:   pip install scikit-learn nltk
Run (CLI): python faq_chatbot.py
Run (GUI): python faq_chatbot.py --gui
"""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOPICS_DIR = Path(__file__).parent / "topics"

# Tune these to change how strict the bot is
CONFIDENT = 0.45   # >= this: answer directly
POSSIBLE = 0.20    # >= this (but < CONFIDENT): ask "did you mean ...?"

# --------------------------------------------------------------------------
# 1. TEXT PREPROCESSING
# --------------------------------------------------------------------------
FALLBACK_STOPWORDS = set(
    """a an the and or but if of to in on at by for with about is are was were be
    been am do does did i me my we our you your it its this that these those
    can could would should will shall may might please tell what whats how
    when where which who whom""".split()
)
# NOTE: question words like "how/what" carry little meaning for FAQ matching,
# so they are treated as stop words.


class Preprocessor:
    """Lowercase -> remove punctuation -> tokenize -> remove stopwords -> lemmatize."""

    def __init__(self):
        self.stop = FALLBACK_STOPWORDS
        self.lemmatizer = None
        self._try_nltk()

    def _try_nltk(self):
        try:
            import nltk
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer

            for pkg in ("stopwords", "wordnet", "omw-1.4"):
                try:
                    nltk.download(pkg, quiet=True)
                except Exception:
                    pass
            self.stop = set(stopwords.words("english")) | FALLBACK_STOPWORDS
            lemm = WordNetLemmatizer()
            lemm.lemmatize("tests")  # raises LookupError if data is missing
            self.lemmatizer = lemm
        except Exception:
            self.lemmatizer = None  # use the simple fallback stemmer below

    @staticmethod
    def _simple_stem(word):
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word

    def clean(self, text):
        text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        tokens = [t for t in text.split() if t not in self.stop]
        if self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        else:
            tokens = [self._simple_stem(t) for t in tokens]
        return " ".join(tokens)


# --------------------------------------------------------------------------
# 2. TOPIC STORAGE  (one JSON file per topic)
# --------------------------------------------------------------------------
SAMPLE_TOPIC = {
    "topic": "online_store",
    "faqs": [
        {"question": "How can I track my order?",
         "answer": "Go to 'My Orders' and click 'Track'. You will also get a tracking link by email."},
        {"question": "What is your return policy?",
         "answer": "You can return any item within 30 days of delivery if it is unused and in its original packaging."},
        {"question": "How long does shipping take?",
         "answer": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days."},
        {"question": "Which payment methods do you accept?",
         "answer": "We accept credit/debit cards, UPI, net banking and cash on delivery."},
        {"question": "How do I cancel my order?",
         "answer": "Open 'My Orders', select the order and click 'Cancel'. Orders cannot be cancelled once shipped."},
        {"question": "How can I contact customer support?",
         "answer": "Email support@example.com or call 1800-123-456, Monday to Saturday, 9 AM - 6 PM."},
        {"question": "Do you offer free shipping?",
         "answer": "Yes, shipping is free on orders above Rs. 499."},
        {"question": "How do I reset my password?",
         "answer": "Click 'Forgot password' on the login page and follow the link sent to your email."},
    ],
}


class TopicStore:
    def __init__(self, folder=TOPICS_DIR):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)
        if not list(self.folder.glob("*.json")):
            self.save(SAMPLE_TOPIC["topic"], SAMPLE_TOPIC["faqs"])

    @staticmethod
    def _slug(name):
        return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "topic"

    def path(self, name):
        return self.folder / f"{self._slug(name)}.json"

    def list_topics(self):
        return sorted(p.stem for p in self.folder.glob("*.json"))

    def load(self, name):
        with open(self.path(name), encoding="utf-8") as f:
            return json.load(f)["faqs"]

    def save(self, name, faqs):
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump({"topic": self._slug(name), "faqs": faqs}, f, indent=2, ensure_ascii=False)

    def add_faq(self, name, question, answer):
        faqs = self.load(name) if self.path(name).exists() else []
        faqs.append({"question": question.strip(), "answer": answer.strip()})
        self.save(name, faqs)

    def import_csv(self, name, csv_path):
        """CSV with two columns: question,answer (header row optional)."""
        faqs = self.load(name) if self.path(name).exists() else []
        added = 0
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip().lower() != "question":
                    faqs.append({"question": row[0].strip(), "answer": row[1].strip()})
                    added += 1
        self.save(name, faqs)
        return added

    def delete_topic(self, name):
        if self.path(name).exists():
            self.path(name).unlink()


# --------------------------------------------------------------------------
# 3. MATCHING ENGINE
# --------------------------------------------------------------------------
@dataclass
class Match:
    question: str
    answer: str
    score: float


SMALL_TALK = {
    r"\b(hi|hello|hey|good (morning|afternoon|evening))\b": "Hello! Ask me anything about this topic.",
    r"\b(thanks|thank you|thx)\b": "You're welcome! Anything else I can help with?",
    r"\b(bye|goodbye|see you)\b": "Goodbye! Have a great day.",
}


class FAQBot:
    def __init__(self, faqs):
        self.pre = Preprocessor()
        self.faqs = faqs
        # Word-level TF-IDF (unigrams + bigrams) captures meaning
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2))
        # Character n-grams make the bot tolerant to typos ("retrun polcy")
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
        cleaned = [self.pre.clean(f["question"]) for f in faqs]
        self.word_matrix = self.word_vec.fit_transform(cleaned)
        self.char_matrix = self.char_vec.fit_transform(cleaned)

    def top_matches(self, user_text, k=3):
        cleaned = self.pre.clean(user_text)
        if not cleaned:
            return []
        w = cosine_similarity(self.word_vec.transform([cleaned]), self.word_matrix)[0]
        c = cosine_similarity(self.char_vec.transform([cleaned]), self.char_matrix)[0]
        scores = 0.6 * w + 0.4 * c  # hybrid score
        order = scores.argsort()[::-1][:k]
        return [Match(self.faqs[i]["question"], self.faqs[i]["answer"], float(scores[i])) for i in order]

    def reply(self, user_text):
        low = user_text.lower()
        for pattern, response in SMALL_TALK.items():
            if re.search(pattern, low) and len(low.split()) <= 4:
                return response

        matches = self.top_matches(user_text)
        if not matches or matches[0].score < POSSIBLE:
            return "Sorry, I couldn't find an answer to that. Try rephrasing, or add it with /add."
        best = matches[0]
        if best.score >= CONFIDENT:
            return f"{best.answer}\n   (matched: \"{best.question}\"  |  confidence {best.score:.0%})"
        suggestions = "\n".join(f"   - {m.question}" for m in matches if m.score >= POSSIBLE)
        return f"I'm not sure. Did you mean one of these?\n{suggestions}"


# --------------------------------------------------------------------------
# 4. COMMAND-LINE CHAT
# --------------------------------------------------------------------------
HELP = """Commands
  /topics            list all topics
  /use <topic>       switch topic
  /new <topic>       create a new empty topic
  /add               add a Q&A to the current topic
  /import <file.csv> import Q&A pairs (question,answer) into current topic
  /faqs              show all questions in the current topic
  /delete <topic>    delete a topic
  /help              show this help
  /quit              exit
Anything else is treated as your question."""


def run_cli():
    store = TopicStore()
    topic = store.list_topics()[0]
    bot = FAQBot(store.load(topic))
    print(f"FAQ Chatbot  |  topic: {topic}  |  type /help for commands\n")

    def reload():
        nonlocal bot
        bot = FAQBot(store.load(topic)) if store.load(topic) else None

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text:
            continue

        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            arg = arg.strip()
            if cmd == "/quit":
                print("Bot: Goodbye!")
                break
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/topics":
                print("Topics:", ", ".join(f"{t}{' *' if t == topic else ''}" for t in store.list_topics()))
            elif cmd == "/use":
                if store.path(arg).exists():
                    topic = store._slug(arg)
                    reload()
                    print(f"Bot: Switched to '{topic}'.")
                else:
                    print("Bot: No such topic. Use /topics or /new <name>.")
            elif cmd == "/new":
                if not arg:
                    print("Usage: /new <topic name>")
                else:
                    store.save(arg, [])
                    topic = store._slug(arg)
                    print(f"Bot: Topic '{topic}' created. Use /add to add FAQs.")
                    bot = None
            elif cmd == "/add":
                q = input("  Question: ").strip()
                a = input("  Answer:   ").strip()
                if q and a:
                    store.add_faq(topic, q, a)
                    reload()
                    print("Bot: FAQ saved.")
            elif cmd == "/import":
                try:
                    n = store.import_csv(topic, arg)
                    reload()
                    print(f"Bot: Imported {n} FAQs.")
                except Exception as e:
                    print(f"Bot: Could not import: {e}")
            elif cmd == "/faqs":
                for i, f in enumerate(store.load(topic), 1):
                    print(f"  {i}. {f['question']}")
            elif cmd == "/delete":
                if store._slug(arg) == topic:
                    print("Bot: Switch to another topic first.")
                else:
                    store.delete_topic(arg)
                    print("Bot: Deleted.")
            else:
                print("Bot: Unknown command. Type /help.")
            continue

        if bot is None:
            print("Bot: This topic is empty. Use /add to add FAQs.")
        else:
            print("Bot:", bot.reply(text))


# --------------------------------------------------------------------------
# 5. OPTIONAL GUI (Tkinter)
# --------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk

    store = TopicStore()
    state = {"bot": None}

    root = tk.Tk()
    root.title("FAQ Chatbot")
    root.geometry("560x640")

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    ttk.Label(top, text="Topic:").pack(side="left")
    topic_var = tk.StringVar(value=store.list_topics()[0])
    combo = ttk.Combobox(top, textvariable=topic_var, values=store.list_topics(), state="readonly", width=22)
    combo.pack(side="left", padx=6)

    chat = tk.Text(root, state="disabled", wrap="word", padx=8, pady=8)
    chat.pack(fill="both", expand=True, padx=8)
    chat.tag_config("user", foreground="#0a58ca", font=("Segoe UI", 10, "bold"))
    chat.tag_config("bot", foreground="#222222")

    def say(who, text):
        chat.config(state="normal")
        chat.insert("end", f"{'You' if who == 'user' else 'Bot'}: {text}\n\n", who)
        chat.config(state="disabled")
        chat.see("end")

    def load_topic(*_):
        faqs = store.load(topic_var.get())
        state["bot"] = FAQBot(faqs) if faqs else None
        say("bot", f"Topic '{topic_var.get()}' loaded ({len(faqs)} FAQs).")

    def refresh_topics(select=None):
        combo["values"] = store.list_topics()
        if select:
            topic_var.set(select)
        load_topic()

    def send(_=None):
        text = entry.get().strip()
        if not text:
            return
        entry.delete(0, "end")
        say("user", text)
        say("bot", state["bot"].reply(text) if state["bot"] else "This topic is empty. Click 'Add FAQ'.")

    def new_topic():
        name = simpledialog.askstring("New topic", "Topic name:")
        if name:
            store.save(name, [])
            refresh_topics(store._slug(name))

    def add_faq():
        q = simpledialog.askstring("Add FAQ", "Question:")
        if not q:
            return
        a = simpledialog.askstring("Add FAQ", "Answer:")
        if a:
            store.add_faq(topic_var.get(), q, a)
            load_topic()
            messagebox.showinfo("Saved", "FAQ added.")

    ttk.Button(top, text="New topic", command=new_topic).pack(side="left", padx=2)
    ttk.Button(top, text="Add FAQ", command=add_faq).pack(side="left", padx=2)

    bottom = ttk.Frame(root, padding=8)
    bottom.pack(fill="x")
    entry = ttk.Entry(bottom)
    entry.pack(side="left", fill="x", expand=True)
    entry.bind("<Return>", send)
    ttk.Button(bottom, text="Send", command=send).pack(side="left", padx=6)

    combo.bind("<<ComboboxSelected>>", load_topic)
    load_topic()
    entry.focus()
    root.mainloop()


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAQ Chatbot")
    parser.add_argument("--gui", action="store_true", help="open the Tkinter chat window")
    args = parser.parse_args()
    try:
        run_gui() if args.gui else run_cli()
    except ImportError as e:
        sys.exit(f"Missing library: {e}. Run: pip install scikit-learn nltk")
