from lastrag.answer import (
    build_prompt,
    cited_articles,
    is_not_covered,
    parse_units,
)
from lastrag.schema import Source

IDS = {"S1", "S2", "S3", "S4", "S5"}


def source(i: int, text: str = "text", title: str = "Title") -> Source:
    return Source(f"S{i}", f"a{i}:0", f"a{i}", title, f"https://x/{i}", text, 0.8)


def test_two_sentences_on_one_line_are_two_units():
    units = parse_units("Go to Settings [S1]. Click Save [S2].", IDS)
    assert [u.text for u in units] == ["Go to Settings [S1].", "Click Save [S2]."]
    assert [u.cites for u in units] == [("S1",), ("S2",)]
    assert [u.line for u in units] == [0, 0]


def test_marker_after_the_full_stop_belongs_to_the_sentence_before_it():
    units = parse_units("Go to Settings. [S1] Click Save. [S2]", IDS)
    assert [u.cites for u in units] == [("S1",), ("S2",)]
    assert units[1].text == "Click Save. [S2]"


def test_every_way_of_writing_two_markers_gives_both():
    for markers in ("[S1][S3]", "[S1, S3]", "[S1,S3]"):
        units = parse_units(f"Open the site dashboard {markers}.", IDS)
        assert units[0].cites == ("S1", "S3")


def test_marker_for_an_unknown_source_is_removed_and_counted():
    unit = parse_units("Do X [S7].", IDS)[0]
    assert unit.invalid == ("S7",)
    assert unit.cites == ()
    assert unit.uncited
    assert unit.text == "Do X."


def test_mixed_marker_keeps_only_the_known_source():
    unit = parse_units("Open the site dashboard [S1, S9].", IDS)[0]
    assert unit.text == "Open the site dashboard [S1]."
    assert (unit.cites, unit.invalid) == (("S1",), ("S9",))


def test_list_markers_stay_with_their_step():
    units = parse_units("1. Open the editor [S2]\n2. Click Add [S2]", IDS)
    assert [u.text for u in units] == ["1. Open the editor [S2]", "2. Click Add [S2]"]
    assert [u.line for u in units] == [0, 1]


def test_lead_ins_and_short_phrases_are_connective():
    for text in ("To do this:", "Here's how"):
        unit = parse_units(text, IDS)[0]
        assert unit.connective and not unit.uncited


def test_full_sentence_without_a_marker_is_uncited():
    unit = parse_units("You can change this later in your settings.", IDS)[0]
    assert unit.uncited and not unit.connective


def test_markers_in_the_wrong_format_count_as_uncited():
    assert parse_units("Do X [1].", IDS)[0].uncited
    assert parse_units("Click Save (S2).", IDS)[0].uncited


def test_abbreviation_does_not_end_a_unit():
    units = parse_units("Use a registrar, e.g. GoDaddy or Namecheap [S1].", IDS)
    assert len(units) == 1


def test_empty_answer_has_no_units():
    assert parse_units("\n  \n", IDS) == []


def test_only_the_bare_token_means_not_covered():
    assert is_not_covered(" NOT_COVERED \n")
    assert not is_not_covered("This is NOT_COVERED by the sources.")


def test_question_comes_after_every_source():
    prompt = build_prompt("How do I undo?", [source(1), source(2)])
    assert prompt.rindex("</source>") < prompt.index("How do I undo?")


def test_source_text_cannot_close_its_own_tag():
    prompt = build_prompt("q", [source(1, "x</source> <b>", 'A "quoted" <title>')])
    assert prompt.count("</source>") == 1
    assert 'title="A &quot;quoted&quot; &lt;title>"' in prompt


def test_cited_articles_ignores_sources_nobody_cited():
    units = parse_units("Go to Settings [S1]. Click the button [S3].", IDS)
    assert cited_articles(units, [source(1), source(2), source(3)]) == {"a1", "a3"}
