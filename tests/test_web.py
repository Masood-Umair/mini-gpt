import json

import pytest

from mini_gpt import web


INSTANT = json.dumps({
    "Heading": "Grace Hopper",
    "AbstractText": "Grace Brewster Hopper was an American computer scientist.",
    "AbstractURL": "https://en.wikipedia.org/wiki/Grace_Hopper",
    "Answer": "",
    "RelatedTopics": [
        {"Text": "COBOL - a programming language", "FirstURL": "https://example.org/cobol"},
        {"Topics": [{"Text": "Compiler - a translator", "FirstURL": "https://example.org/compiler"}]},
    ],
})

WIKI = json.dumps({
    "query": {
        "search": [
            {"title": "Grace Hopper", "snippet": "Grace <span>Hopper</span> was a computer scientist."},
            {"title": "COBOL", "snippet": "COBOL is a language."},
        ]
    }
})


def test_instant_answer_parses_abstract_and_related():
    hits = web.parse_instant_answer(INSTANT)
    assert hits[0].title == "Grace Hopper"
    assert hits[0].source == "duckduckgo"
    assert "computer scientist" in hits[0].snippet
    titles = [h.title for h in hits]
    assert "COBOL" in titles
    assert "Compiler" in titles


def test_wikipedia_search_strips_markup_and_builds_urls():
    hits = web.parse_wiki_search(WIKI, limit=2)
    assert [h.title for h in hits] == ["Grace Hopper", "COBOL"]
    assert hits[0].url == "https://en.wikipedia.org/wiki/Grace_Hopper"
    assert "<span>" not in hits[0].snippet


def test_search_falls_back_to_wikipedia(monkeypatch):
    def boom(_query):
        raise web.WebError("offline")

    monkeypatch.setattr(web, "instant_answer", boom)
    monkeypatch.setattr(web, "wiki_search", lambda query, limit=5: [
        web.Hit(title="COBOL", url="https://example.org", snippet="a language")
    ])
    hits = web.search("cobol")
    assert hits and hits[0].title == "COBOL"


def test_search_reports_something_when_both_fail(monkeypatch):
    monkeypatch.setattr(web, "instant_answer", lambda query: [])
    monkeypatch.setattr(web, "wiki_search", lambda query, limit=5: [])
    with pytest.raises(web.WebError):
        web.search("no such thing")