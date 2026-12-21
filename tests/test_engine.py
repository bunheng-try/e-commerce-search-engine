"""Run with:  python -m pytest"""
import math

import pytest

from src.evaluate import (average_precision, judge, ndcg_at_k, precision_at_k,
                          recall_at_k, reciprocal_rank)
from src.indexer import InvertedIndex
from src.preprocess import is_real_brand, parse_rating, parse_specs
from src.recommender import MISSING, alternatives, compare, recommend
from src.search import Filters, SearchEngine
from src.text import stem, strip_boilerplate, tokenize


def product(pid, title, price=100.0, brand="Acme", category="Routers", **extra):
    return {"product_id": pid, "title": title, "description": "", "brand": brand,
            "brand_inferred": False, "department": "Electronics", "category": category,
            "price": price, "retail_price": extra.get("retail", price),
            "rating": extra.get("rating"), "specifications": extra.get("specs", {}),
            "original_price": "", "source": "test", "source_url": ""}


@pytest.fixture(scope="module")
def engine():
    return SearchEngine.load()


@pytest.mark.parametrize("a, b", [
    ("T-Shirt", "t shirts"), ("Women's Watches", "womens watch"), ("10000 mAh", "10000mAh"),
    ("pen drive", "pendrives"), ("Wi-Fi adaptor", "wifi adapter"), ("woman shoe", "women shoes"),
])
def test_equivalent_spellings_share_tokens(a, b):
    assert tokenize(a) == tokenize(b)


def test_men_and_women_stay_distinct():
    assert not set(tokenize("men's")) & set(tokenize("women's"))


def test_model_numbers_match_with_and_without_hyphen():
    assert "wr841n" in tokenize("TL WR-841N") and "wr841n" in tokenize("WR841N")
    assert stem("ss900s") == "ss900s"


def test_boilerplate_is_removed():
    text = strip_boilerplate("Blue top at best prices with FREE shipping & cash on delivery. Only Genuine Products.")
    assert "Blue top" in text and "shipping" not in text and "Genuine" not in text


def test_specs_parse_ruby_hash_and_skip_valueless_items():
    raw = '{"product_specification"=>[{"key"=>"Fabric", "value"=>"Cotton"}, {"value"=>"3 shorts"}, {"key"=>"Fit", "value"=>"NA"}]}'
    assert parse_specs(raw) == {"Fabric": "Cotton"}
    assert parse_specs('{"product_specification"=>{"key"=>"Type", "value"=>"Mouse"}}') == {"Type": "Mouse"}
    assert parse_specs("") == {} and parse_specs('{"product_specification"=>nil}') == {}


def test_missing_rating_is_not_invented():
    assert parse_rating("No rating available", "No rating available") is None
    assert parse_rating("No rating available", "4.5") == 4.5


def test_clothing_fit_is_not_a_brand():
    assert not is_real_brand("Slim", "Van Heusen Men's Solid Formal Shirt")
    assert is_real_brand("Van Heusen", "Van Heusen Men's Solid Formal Shirt")


def test_catalogue_is_consistent(engine):
    products = engine.products
    assert len(products) == 6688
    assert len({p["product_id"] for p in products}) == len(products)
    assert {p["department"] for p in products} == {"Electronics", "Footwear", "Apparel"}
    for p in products:
        assert p["title"] and p["brand"] and p["category"]
        assert 0 < p["price"] <= p["retail_price"]
        assert p["rating"] is None or 0 < p["rating"] <= 5


def test_bm25_matches_the_formula_by_hand():
    docs = [product("1", "red router"), product("2", "blue router router"), product("3", "green cable")]
    e = SearchEngine(docs, InvertedIndex.build(docs, {"title": 1}), k1=1.5, b=0.75)
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    avg = (2 + 3 + 2) / 3
    expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / avg))
    scores = e.bm25(["router"])
    assert scores[1] == pytest.approx(expected)
    assert 2 not in scores


def test_saved_index_equals_rebuilt_index(engine):
    fresh = InvertedIndex.build(engine.products)
    assert fresh.doc_len == engine.index.doc_len
    assert fresh.postings == engine.index.postings
    assert list(fresh.surface_df.items()) == list(engine.index.surface_df.items())
    assert list(fresh.surface_df) == sorted(fresh.surface_df)


def test_filters_apply_to_every_result(engine):
    f = Filters(department="Footwear", min_price=5, max_price=20)
    results = engine.search("shoes", f, top_k=50)["results"]
    assert results
    assert all(p["department"] == "Footwear" and 5 <= p["price"] <= 20 for p in results)


@pytest.mark.parametrize("query", ["", "   ", "the of and", "!!!", "qqqqzzzz", "'\"<>&", "ខ្មែរ", "a" * 5000])
def test_odd_queries_return_nothing_without_crashing(engine, query):
    assert engine.search(query)["results"] == []


def test_unmatched_words_are_reported(engine):
    response = engine.search("qqqqzzzz router")
    assert response["unmatched"] == ["qqqqzzzz"] and response["results"]


@pytest.mark.parametrize("typo, right", [
    ("samusng glaxy", "samsung galaxy"), ("lee coper", "lee cooper"), ("hair dryr", "hair dryer"),
    ("laptop battrey", "laptop battery"), ("bt speeker", "bluetooth speaker"), ("nikke shoes", "nike shoes"),
])
def test_typos_are_recovered(engine, typo, right):
    assert engine.corrector.correct(typo)["corrected"] == right


@pytest.mark.parametrize("query", ["tp-link wr841n", "galaxy tab", "nike running shoes", "iphone 5s"])
def test_correct_queries_are_left_alone(engine, query):
    assert engine.corrector.correct(query)["changes"] == []


def test_typo_recovery_can_be_switched_off(engine):
    assert engine.search("samusng", fix_typos=False)["results"] == []


def test_recommendations_follow_their_rules():
    results = [
        {**product("a", "A", 300, specs={"Wireless Speed": "600 Mbps"}), "score": 10.0},
        {**product("b", "B", 100, retail=400, specs={"Wireless Speed": "300 Mbps"}), "score": 9.0},
        {**product("c", "C", 50, specs={"Wireless Speed": "150 Mbps"}), "score": 8.0},
        {**product("sticker", "D", 1, category="Stickers"), "score": 8.0},
        {**product("weak", "E", 2), "score": 1.0},
    ]
    picks = recommend(results)
    assert picks["cheapest"]["product"]["product_id"] == "c"
    assert picks["best_specs"]["product"]["product_id"] == "a"
    assert picks["best_value"]["product"]["product_id"] == "b"
    assert recommend([]) == {}


def test_alternatives_are_same_category_and_not_already_shown(engine):
    top = engine.search("wireless router")["results"]
    shown = {p["product_id"] for p in top}
    found = alternatives(top[0], engine.products, shown)
    assert found and all(p["category"] == top[0]["category"] for p in found)
    assert not shown & {p["product_id"] for p in found}


def test_comparison_states_missing_specifications():
    rows = dict(compare([product("a", "A", specs={"RAM": "2 GB"}), product("b", "B")]))
    assert rows["RAM"] == ["2 GB", MISSING]
    assert rows["Rating"] == ["Not rated", "Not rated"]


def test_metrics_on_a_worked_example():
    ranked, relevant = [1, 9, 2, 8], {1, 2, 3}
    assert precision_at_k(ranked, relevant, 4) == 0.5
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert reciprocal_rank([9, 1], relevant) == 0.5
    assert average_precision(ranked, relevant) == pytest.approx((1 + 2 / 3) / 3)
    assert ndcg_at_k([1, 2], {1: 2, 2: 1}, 2) == pytest.approx(1.0)
    assert ndcg_at_k([2, 1], {1: 2, 2: 1}, 2) < 1


def test_relevance_rules_grade_partial_matches():
    rule = {"category": "^Routers$", "brand": "acme"}
    docs = [product("1", "x"), product("2", "y", brand="Other"), product("3", "z", category="Cables")]
    assert judge(rule, docs) == {0: 2, 1: 1}
