from datasets import load_dataset
from pprint import pprint

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

sample = ds["train"][0]

support_set = set(zip(sample["supporting_facts"]["title"],
                      sample["supporting_facts"]["sent_id"]))

print("\n[QUESTION]")
print(sample["question"])

print("\n[ANSWER]")
print(sample["answer"])

print("\n[TYPE / LEVEL]")
print(sample["type"], "/", sample["level"])

print("\n[CONTEXT]")
titles = sample["context"]["title"]
docs = sample["context"]["sentences"]

for doc_idx, (title, sents) in enumerate(zip(titles, docs)):
    print(f"\n--- DOC {doc_idx}: {title} ---")
    for i, sent in enumerate(sents):
        mark = "  <== SUPPORT" if (title, i) in support_set else ""
        print(f"[{i}] {sent}{mark}")