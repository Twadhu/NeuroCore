"""Run with: python examples/generic_diagnosis.py"""

from neurocore import StreamingBrain

labels = ("normal", "overheating", "unknown")
brain = StreamingBrain(("thermal",), labels, seed=7)
for step in range(10):
    prediction = brain.push({"thermal": {"normal": 0.025, "overheating": 0.95, "unknown": 0.025}}, step * 0.1)
    if prediction:
        print({"label": prediction.label, "confidence": prediction.confidence, "spikes": prediction.spikes})
        break
else:
    print("No decision: evidence was insufficient or ambiguous")
