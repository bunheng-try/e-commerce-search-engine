"""Web interface. Start with:  streamlit run app.py"""
import json
import re
import time

import pandas as pd
import streamlit as st

from src.bot import ShopBot
from src.config import RAG_RESULTS_JSON, RESULTS_JSON, TOP_K
from src.dense import DenseIndex
from src.llm import GenerationError, load_llm
from src.rag import HybridRetriever, RagAssistant, citations
from src.recommender import alternatives, compare, discount, recommend
from src.search import Filters, SearchEngine

MAX_COMPARE = 4
EXAMPLES = ["samusng galaxy tab cover", "wireles roter", "lenovo laptop 16gb ram", "shoes under $20"]

st.set_page_config(page_title="Product Search", page_icon=":material/search:", layout="wide")


@st.cache_resource(show_spinner="Loading the product index...")
def load_engine() -> SearchEngine:
    return SearchEngine.load()


@st.cache_resource(show_spinner="Loading the semantic index...")
def load_retriever(_engine: SearchEngine) -> HybridRetriever:
    return HybridRetriever(_engine, DenseIndex.load(_engine.products))


def md(text: str) -> str:
    """Product titles contain characters that Markdown would interpret."""
    return re.sub(r"([\\`*_{}\[\]()#+!|$~<>:])", r"\\\1", text)


def usd(amount: float) -> str:
    return f"${amount:,.2f}"


def toggle_compare(product_id: str) -> None:
    chosen = st.session_state.compare
    if product_id in chosen:
        chosen.remove(product_id)
    elif len(chosen) < MAX_COMPARE:
        chosen.append(product_id)
        st.toast("Added. The comparison is at the bottom of the Search tab.")


def set_query(text: str) -> None:
    st.session_state.query = text


def card(product: dict, where: str, heading: str = "", note: str = "") -> None:
    with st.container(border=True):
        if heading:
            st.caption(heading)
        st.markdown(f"**{md(product['title'])}**")
        st.markdown(f"### {md(usd(product['price']))}")
        details = []
        if discount(product) >= 0.005:
            details.append(f"{discount(product):.0%} off")
        details.append(f"rated {product['rating']:g}/5" if product["rating"] is not None else "not rated")
        st.caption(" · ".join(details))
        st.caption(f"{md(product['brand'])} · {md(product['category'])}")
        if product["source"].startswith("KotoPorbe"):
            st.caption(f"[Current shop prices]({product['source_url']})")
        if "score" in product and where == "result":
            st.caption(f"BM25 score {product['score']:.2f}")
        if note:
            st.caption(md(note))
        chosen = product["product_id"] in st.session_state.compare
        st.button(
            "Remove from comparison" if chosen else "Add to comparison",
            key=f"{where}-{heading}-{product['product_id']}",
            on_click=toggle_compare, args=(product["product_id"],),
            disabled=not chosen and len(st.session_state.compare) >= MAX_COMPARE,
            width="stretch",
        )


def sidebar(engine: SearchEngine) -> tuple[Filters, bool]:
    products = engine.products
    st.sidebar.header("Filters")
    department = st.sidebar.selectbox("Department", ["All"] + sorted({p["department"] for p in products}))
    if department != "All":
        products = [p for p in products if p["department"] == department]
    category = st.sidebar.selectbox("Category", ["All"] + sorted({p["category"] for p in products}))
    if category != "All":
        products = [p for p in products if p["category"] == category]
    brands = st.sidebar.multiselect("Brand", sorted({p["brand"] for p in products}, key=str.lower))
    low, high = st.sidebar.columns(2)
    minimum = low.number_input("Min price ($)", min_value=0.0, value=None, step=5.0, placeholder="Any")
    maximum = high.number_input("Max price ($)", min_value=0.0, value=None, step=5.0, placeholder="Any")
    if minimum is not None and maximum is not None and minimum > maximum:
        st.sidebar.error("The minimum price is higher than the maximum.")
    fix = st.sidebar.toggle("Correct spelling", value=True)
    st.sidebar.markdown(f"**Comparing {len(st.session_state.compare)} of {MAX_COMPARE} products**")
    if st.session_state.compare:
        st.sidebar.markdown("[Go to the comparison](#comparison)")
    st.sidebar.caption(f"{engine.index.n_docs:,} products. Laptops, phones and tablets: "
                       "KotoPorbe, December 2026 (CC BY 4.0). Everything else: Flipkart, 2016. "
                       "Prices are converted to dollars at fixed rates.")
    return Filters(
        department=None if department == "All" else department,
        category=None if category == "All" else category,
        brands=brands,
        min_price=None if minimum is None else minimum,
        max_price=None if maximum is None else maximum,
    ), fix


def search_tab(engine: SearchEngine, filters: Filters, fix: bool) -> None:
    search_results(engine, filters, fix)
    comparison_section(engine)


def search_results(engine: SearchEngine, filters: Filters, fix: bool) -> None:
    query = st.text_input("Search products", key="query",
                          placeholder="Product, brand or model. You can add a price, such as: shoes under $20")
    if not query.strip():
        st.caption("Try one of these")
        for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            column.button(md(example), on_click=set_query, args=(example,), width="stretch")
        return

    start = time.perf_counter()
    response = engine.search(query, filters, top_k=None, fix_typos=fix)
    elapsed = (time.perf_counter() - start) * 1000
    ranked = response["results"]

    if response["correction"]["changes"]:
        st.info(f"Showing results for **{md(response['correction']['corrected'])}**. "
                f"You typed *{md(response['correction']['original'])}*.")
    low, high = response["price_limits"]
    if low is not None or high is not None:
        limits = ([] if low is None else [f"from {usd(low)}"]) + ([] if high is None else [f"up to {usd(high)}"])
        st.info(f"Price filter from your search: {md(' '.join(limits))}")
    if response["unmatched"] and ranked:
        words = ", ".join(f"“{md(w)}”" for w in response["unmatched"])
        st.warning(f"Nothing in the catalogue matches {words}. These results match the rest of your search.")
    if not ranked:
        if not response["terms"] and (low is not None or high is not None):
            st.warning("Add what you are looking for, for example: shoes under \\$20.")
            return
        st.warning("No products found. Check the spelling, use fewer words, or clear the filters.")
        return

    top = ranked[:TOP_K]
    st.subheader(f"Top {len(top)} results")
    st.caption(f"{response['total']:,} products match at least one word · {elapsed:.1f} ms")
    for column, product in zip(st.columns(TOP_K), top):
        with column:
            card(product, "result")

    st.subheader("Recommended options")
    picks = recommend(ranked, engine.matching(response))
    labels = {"cheapest": "Cheapest", "best_specs": "Best specifications", "best_value": "Best value for money"}
    for column, (kind, label) in zip(st.columns(3), labels.items()):
        with column:
            card(picks[kind]["product"], "pick", label, picks[kind]["reason"])

    allowed = [p for p in engine.products if response["filters"].accepts(p)]
    others = alternatives(top[0], allowed, {p["product_id"] for p in top}, limit=TOP_K)
    if others:
        st.subheader("Alternatives")
        st.caption(f"Similar to the top result, {md(top[0]['title'])}")
        for column, product in zip(st.columns(TOP_K), others):
            with column:
                card(product, "alternative")


def comparison_table(products: list[dict], differences_only: bool = False) -> None:
    rows = [("Price", [usd(p["price"]) for p in products])] + compare(products)
    table = pd.DataFrame([values for _, values in rows], index=[name for name, _ in rows],
                         columns=[p["title"] for p in products])
    if differences_only:
        table = table[table.nunique(axis=1) > 1]
    st.table(table.map(md).rename(columns=md, index=md))


def answer_md(text: str) -> str:
    """Generated answers may use lists and bold, but not formulas, images or links."""
    return re.sub(r"([$<]|\](?=\())", r"\\\1", text)


def rag_sources(message: dict, number: int) -> None:
    hits, cited = message["hits"], message["cited"]
    shown = cited or ([] if message["answer"] else range(1, min(len(hits), TOP_K) + 1))
    shown = list(shown)
    for start in range(0, len(shown), TOP_K):
        for column, n in zip(st.columns(TOP_K), shown[start:start + TOP_K]):
            with column:
                card(hits[n - 1].product, f"rag{number}", f"Source {n}", hits[n - 1].note)
    if hits:
        with st.expander(f"How these {len(hits)} products were found"):
            if message["standalone"] != message["question"]:
                st.caption(f"Searched for: {md(message['standalone'])}")
            st.dataframe(pd.DataFrame([{
                "Source": n, "Product": h.product["title"], "Price": usd(h.product["price"]),
                "Keyword rank": h.bm25_rank, "Meaning rank": h.dense_rank,
                "Cited": n in cited} for n, h in enumerate(hits, 1)]), hide_index=True, width="stretch")


def rag_chat(engine: SearchEngine) -> None:
    try:
        retriever = load_retriever(engine)
    except (FileNotFoundError, ValueError) as error:
        st.warning("The semantic index has not been built. Run `python -m src.dense`, then reload this page."
                   if isinstance(error, FileNotFoundError) else str(error))
        return
    if "rag" not in st.session_state:
        try:
            llm, st.session_state.rag_problem = load_llm(), ""
        except GenerationError as problem:
            llm, st.session_state.rag_problem = None, str(problem)
        st.session_state.rag = RagAssistant(retriever, llm)
        st.session_state.rag_chat = []
    assistant, chat = st.session_state.rag, st.session_state.rag_chat
    if assistant.llm is None:
        st.info(f"Written answers are off. {md(st.session_state.rag_problem)} "
                "You still get the matching products. Restart the app after you change the file.")
    else:
        st.caption("Answers are written by an AI from the products it cites. Check important details on the product page.")
    question = st.chat_input("Describe what you need, for example: warm clothes for cold weather", key="rag_input")
    for number, message in enumerate(chat):
        with st.chat_message("user"):
            st.markdown(md(message["question"]))
        with st.chat_message("assistant"):
            if message["error"]:
                st.warning(md(message["error"]) + " These are the closest products.")
            elif message["answer"]:
                st.markdown(answer_md(message["answer"]))
            else:
                st.markdown("These are the closest products." if message["hits"] else "I found no matching product.")
            rag_sources(message, number)
    if not question or not question.strip():
        return
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant"):
        with st.spinner("Searching the catalogue..."):
            turn = assistant.retrieve(question)
        error = ""
        if assistant.llm is not None:
            slot, text = st.empty(), ""
            slot.caption(f"Reading {len(turn.hits)} products...")
            try:
                for piece in assistant.generate(turn):
                    text += piece
                    slot.markdown(answer_md(text))
            except GenerationError as failure:
                error, turn.answer = str(failure), ""
    chat.append({"question": question, "standalone": turn.standalone, "hits": turn.hits, "answer": turn.answer,
                 "cited": citations(turn.answer, turn.hits), "error": error})
    st.rerun()


def ask_tab(engine: SearchEngine) -> None:
    mode = st.segmented_control("Answered by", ["AI with sources (RAG)", "Fixed rules"],
                                default="AI with sources (RAG)", required=True)
    if mode == "Fixed rules":
        rules_chat(engine)
    else:
        rag_chat(engine)


def rules_chat(engine: SearchEngine) -> None:
    st.caption("A rule-based assistant. It answers only from the catalogue and does not use an AI model.")
    if "bot" not in st.session_state:
        st.session_state.bot = ShopBot(engine)
        st.session_state.chat = [{"role": "assistant", "answer": st.session_state.bot.reply("help")}]
    question = st.chat_input("Ask about products, for example: cheapest laptop with 16gb ram")
    if question:
        st.session_state.chat.append({"role": "user", "text": question})
        st.session_state.chat.append({"role": "assistant", "answer": st.session_state.bot.reply(question)})
    for number, message in enumerate(st.session_state.chat):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(md(message["text"]))
                continue
            answer = message["answer"]
            st.markdown("  \n".join(md(line) for line in answer.text.split("\n")))
            if answer.compare:
                comparison_table(answer.products)
            elif answer.products:
                for column, (position, product) in zip(st.columns(TOP_K), enumerate(answer.products, 1)):
                    with column:
                        card(product, f"chat{number}", f"Number {position}" if len(answer.products) > 1 else "")


def comparison_section(engine: SearchEngine) -> None:
    """Products chosen with "Add to comparison", shown under the search results."""
    by_id = {p["product_id"]: p for p in engine.products}
    products = [by_id[i] for i in st.session_state.compare if i in by_id]
    if not products:
        return
    st.divider()
    st.subheader("Comparison", anchor="comparison")
    if len(products) < 2:
        st.info(f"Add one more product to compare, up to {MAX_COMPARE}.")
    for column, product in zip(st.columns(MAX_COMPARE), products):
        with column:
            card(product, "compare")
    if len(products) >= 2:
        comparison_table(products, st.toggle("Show differences only"))


def rag_evaluation() -> None:
    results = json.loads(RAG_RESULTS_JSON.read_text(encoding="utf-8"))
    st.subheader("Retrieval for AI answers")
    st.caption("Keyword search (BM25), meaning search (embeddings) and both combined, on held-out test queries.")
    for column, (kind, title) in zip(st.columns(2), (("natural", "Questions in everyday words"),
                                                     ("keyword", "Product keywords"))):
        with column:
            st.markdown(f"**{title}** ({results[kind]['queries']} queries)")
            st.table(pd.DataFrame(results[kind]["systems"]).T.map("{:.3f}".format))


def evaluation_tab() -> None:
    if RAG_RESULTS_JSON.exists():
        rag_evaluation()
    if not RESULTS_JSON.exists():
        st.info("Run `python -m src.evaluate` to create the evaluation results.")
        return
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    metrics = ["P@5", "R@5", "R@10", "R@50", "MRR", "MAP", "NDCG@10"]
    st.caption(f"{results['test queries']} test queries over {results['products']:,} products. "
               "Relevance comes from rules on product metadata, not from human judges.")
    for block, title in (("misspelled", "Misspelled queries"), ("clean", "Correctly spelled queries")):
        st.subheader(title)
        st.table(pd.DataFrame(results[block]).T[metrics].map("{:.3f}".format))
    typo = results["typo recovery"]
    left, middle, right = st.columns(3)
    left.metric("Random typos corrected", f"{typo['corrected to the right word']:.1%}")
    middle.metric("Correct queries wrongly changed",
                  f"{typo['clean queries wrongly changed']} of {typo['clean queries tested']}")
    right.metric("Mean search time, misspelled", f"{results['latency']['misspelled queries']['mean ms']:.1f} ms")
    st.subheader("Each test query, misspelled, final system")
    frame = pd.DataFrame(results["per query (final system)"]["misspelled"])
    st.dataframe(frame[["id", "query", "relevant"] + metrics], hide_index=True, width="stretch")


st.session_state.setdefault("compare", [])
st.title("Product search")
try:
    ENGINE = load_engine()
except FileNotFoundError:
    st.error("The index has not been built. Run `python -m src.preprocess`, then `python -m src.indexer`.")
    st.stop()

FILTERS, FIX = sidebar(ENGINE)
search_page, ask_page, evaluation_page = st.tabs(
    ["Search", "Ask", "Evaluation"])
with search_page:
    search_tab(ENGINE, FILTERS, FIX)
with ask_page:
    ask_tab(ENGINE)
with evaluation_page:
    evaluation_tab()
