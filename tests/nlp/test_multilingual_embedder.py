import pytest
from unittest.mock import patch, MagicMock
from nlp.multilingual_embedder import embed_texts, get_model

@pytest.fixture(autouse=True)
def reset_model_state():
    """Reset the singleton between tests."""
    import nlp.multilingual_embedder as me
    me._model_instance = None
    yield
    me._model_instance = None

@pytest.mark.asyncio
async def test_embed_texts_empty_list():
    res = await embed_texts([])
    assert res == []

@pytest.mark.asyncio
@patch("sentence_transformers.SentenceTransformer")
async def test_embed_texts_success(mock_st):
    # Mock the sentence transformer instance
    mock_instance = MagicMock()

    # Needs to look like a numpy array with tolist()
    import numpy as np
    mock_instance.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    mock_st.return_value = mock_instance

    res = await embed_texts(["hello", "world"])
    assert res is not None
    assert len(res) == 2
    assert res[0] == [0.1, 0.2, 0.3]
    assert res[1] == [0.4, 0.5, 0.6]

@pytest.mark.asyncio
@patch("sentence_transformers.SentenceTransformer", side_effect=Exception("Model load failed"))
async def test_get_model_handles_exception(mock_st):
    # When loading fails, it returns None
    model = await get_model()
    assert model is None

    res = await embed_texts(["test"])
    assert res is None

@pytest.mark.asyncio
@patch("sentence_transformers.SentenceTransformer")
async def test_embed_texts_handles_encode_exception(mock_st):
    mock_instance = MagicMock()
    mock_instance.encode.side_effect = Exception("Encode failed")
    mock_st.return_value = mock_instance

    res = await embed_texts(["test"])
    assert res is None
