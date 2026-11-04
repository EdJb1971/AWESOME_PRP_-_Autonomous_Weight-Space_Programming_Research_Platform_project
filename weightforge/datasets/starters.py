"""Small original, illustrative fixtures; not established research benchmarks."""

import json

from pydantic import BaseModel


class StarterInfo(BaseModel):
    key: str
    name: str
    description: str


def starter_catalog() -> list[StarterInfo]:
    return [
        StarterInfo(key="factual", name="Starter factual recall", description="Nine basic facts; illustrative only."),
        StarterInfo(key="ioi", name="Starter indirect objects", description="Nine authored indirect-object examples."),
        StarterInfo(key="sentiment", name="Starter sentiment", description="Nine authored choice examples."),
        StarterInfo(key="lm", name="Starter general text", description="Nine original short passages for LM scoring."),
    ]


def starter_bytes(key: str) -> bytes:
    factual = [
        ("The capital of France is", " Paris"),
        ("Water freezes at zero degrees", " Celsius"),
        ("A triangle has", " three sides"),
        ("The capital of Italy is", " Rome"),
        ("The largest planet in the Solar System is", " Jupiter"),
        ("A week has", " seven days"),
        ("The capital of Japan is", " Tokyo"),
        ("The chemical symbol for gold is", " Au"),
        ("A century lasts", " one hundred years"),
    ]
    names = [
        ("Alice", "Bob"),
        ("Clara", "David"),
        ("Emma", "Frank"),
        ("Grace", "Henry"),
        ("Iris", "Jack"),
        ("Kate", "Leo"),
        ("Maya", "Noah"),
        ("Olive", "Paul"),
        ("Rosa", "Sam"),
    ]
    sentiment = [
        ("I loved every minute of this film.", 0),
        ("The meal was cold and unpleasant.", 1),
        ("The package arrived on Tuesday.", 2),
        ("The staff were wonderfully helpful.", 0),
        ("This device broke on its first day.", 1),
        ("The book has twelve chapters.", 2),
        ("What a delightful performance.", 0),
        ("The service was disappointing.", 1),
        ("The meeting starts at noon.", 2),
    ]
    passages = [
        "Rain tapped against the window as Mina opened her notebook.",
        "The old bridge connected two quiet streets beside the river.",
        "After lunch, the gardener watered the seedlings and checked the soil.",
        "A small train crossed the valley before disappearing into a tunnel.",
        "Nora folded the map and walked towards the station.",
        "In the kitchen, a kettle began to whistle over the evening news.",
        "The library opened early so students could find a quiet desk.",
        "Clouds drifted above the harbour while fishing boats returned home.",
        "At sunrise, the baker arranged warm loaves on a wooden shelf.",
    ]
    result = []
    for index in range(9):
        record = {"split": ("dev", "val", "test")[index // 3], "group_id": f"{key}-{index}"}
        if key == "factual":
            record.update(prompt=factual[index][0], target=factual[index][1], relation="direct")
        elif key == "ioi":
            giver, recipient = names[index]
            record.update(
                prompt=f"{giver} and {recipient} went to the market. {giver} gave a basket to",
                target=" " + recipient,
                relation="direct",
            )
        elif key == "sentiment":
            record.update(
                task="choice",
                prompt=sentiment[index][0],
                choices=["positive", "negative", "neutral"],
                label=sentiment[index][1],
            )
        elif key == "lm":
            record.update(task="lm", prompt=passages[index])
        else:
            raise KeyError(key)
        result.append(json.dumps(record, ensure_ascii=False))
    return ("\n".join(result) + "\n").encode("utf-8")
