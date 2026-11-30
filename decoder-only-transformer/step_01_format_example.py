"""Step 1: see what information goes into the model and what it should produce."""

# This invented example uses the same field names as the SciQ dataset.
example = {
    "question": "What force pulls objects toward Earth?",
    "support": "Gravity is the force that pulls objects toward Earth.",
    "correct_answer": "gravity",
}

# Follow the assignment's input format: question first, then supporting context.
prompt = f"question: {example['question']} context: {example['support']}"

# The answer is the output we want the model to learn to generate.
target = example["correct_answer"]

print("INPUT (what the model receives):")
print(prompt)
print()
print("TARGET (what the model should learn to generate):")
print(target)
