"""Unit tests for request and data validators."""
import pytest

from app.utils.errors import ValidationError
from app.utils.validators import (
    validate_bearer_token,
    validate_chunk_text,
    validate_embedding_vector,
    validate_question,
    validate_similarity_score,
    validate_url,
)


def test_question_is_trimmed():
    assert validate_question("  What is the waiting period?  ") == "What is the waiting period?"


@pytest.mark.parametrize("bad", ["", "   ", "Why", "x" * 1001])
def test_question_rejects_empty_short_and_long(bad):
    with pytest.raises(ValidationError):
        validate_question(bad)


@pytest.mark.parametrize(
    "url, ok",
    [
        ("https://example.com/policy.pdf", True),
        ("http://localhost:8000/doc", True),
        ("example.com/policy.pdf", False),
        ("not a url", False),
    ],
)
def test_url_needs_scheme_and_host(url, ok):
    assert validate_url(url) is ok


@pytest.mark.parametrize("score", [0.0, 0.42, 1.0])
def test_similarity_score_in_range(score):
    assert validate_similarity_score(score) == score


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_similarity_score_out_of_range(score):
    with pytest.raises(ValidationError):
        validate_similarity_score(score)


def test_embedding_checks_dimension_and_values():
    assert validate_embedding_vector([0.1, -0.2, 0.3], expected_dimension=3) == [0.1, -0.2, 0.3]
    with pytest.raises(ValidationError):
        validate_embedding_vector([0.1, 0.2], expected_dimension=3)
    with pytest.raises(ValidationError):
        validate_embedding_vector([], expected_dimension=3)
    with pytest.raises(ValidationError):
        validate_embedding_vector([0.1, "x", 0.3], expected_dimension=3)
    with pytest.raises(ValidationError):
        validate_embedding_vector([0.1, 50.0, 0.3], expected_dimension=3)


def test_bearer_token_must_be_64_hex_chars():
    token = "a" * 64
    assert validate_bearer_token(f"Bearer {token}") == token
    for bad in ["", f"Token {token}", "Bearer ", "Bearer xyz", f"Bearer {'g' * 64}"]:
        with pytest.raises(ValidationError):
            validate_bearer_token(bad)


def test_chunk_text_is_trimmed_and_bounded():
    assert validate_chunk_text("  clause 4.2  ") == "clause 4.2"
    with pytest.raises(ValidationError):
        validate_chunk_text("   ")
    with pytest.raises(ValidationError):
        validate_chunk_text("x" * 10001)
