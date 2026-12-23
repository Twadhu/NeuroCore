import pytest

from neurocore.learning import SpikingPatternAssociator


def test_shared_pattern_associator_learns_trusted_labels_and_isolates_entities():
    associator = SpikingPatternAssociator(("left", "right"))
    with pytest.raises(ValueError, match="trusted"):
        associator.observe("subject-a", (1, 0), label="left", learn=True, trusted=False)
    for _ in range(30):
        associator.observe("cohort", (0.9, 0.1), label="left", learn=True, trusted=True)
        associator.observe("cohort", (0.1, 0.9), label="right", learn=True, trusted=True)
    left = associator.observe("cohort", (0.9, 0.1))
    right = associator.observe("cohort", (0.1, 0.9))
    unseen = associator.observe("other-entity", (0.9, 0.1))
    assert left.label == "left" and right.label == "right"
    assert unseen.label is None
    assert associator.checkpoint("other-entity")["neural_state"]["weights"]["association"][0] == 0.05
