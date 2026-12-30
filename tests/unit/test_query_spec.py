from aesops_athanor.models.query_spec import WebQueryParser
from aesops_athanor.models.word_entry import ArticulationClass


def test_web_query_parser_tokens() -> None:
    criteria = WebQueryParser.parse('#occult #fire @plosive *10* ~handle can* -candor')

    assert criteria.associations == ["occult", "fire"]
    assert criteria.dominant_texture == ArticulationClass.PLOSIVE
    assert criteria.stress_mask == "*10*"
    assert criteria.rhyme_with == "handle"
    assert criteria.text_pattern == "can*"
    assert criteria.exclude_terms == ["candor"]


def test_stress_mask_to_regex() -> None:
    assert WebQueryParser.stress_mask_to_regex("10") == "^10$"
    assert WebQueryParser.stress_mask_to_regex("*10*") == "10"
    assert WebQueryParser.stress_mask_to_regex("1?0") == "^1.0$"

