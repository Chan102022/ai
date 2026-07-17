import torch
from model import MiniGPT

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------
# Load checkpoint
# ------------------------
checkpoint = torch.load(
    "checkpoints/mini_llm.pt",
    map_location=device,
)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
config = checkpoint["config"]


def encode(text):
    return [stoi[c] for c in text if c in stoi]


def decode(tokens):
    return "".join(itos[i] for i in tokens)


# ------------------------
# Build model
# ------------------------
model = MiniGPT(
    vocab_size=checkpoint["vocab_size"],
    n_embd=config["n_embd"],
    block_size=config["block_size"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"],
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("=" * 50)
print(" MiniGPT Chatbot")
print(" Type 'exit' to quit.")
print("=" * 50)

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    prompt = f"User: {question}\nAssistant:"

    x = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():

        for _ in range(300):

            x_cond = x[:, -config["block_size"]:]

            logits, _ = model(x_cond)

            logits = logits[:, -1, :] / 0.2

            probs = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, 1)

            x = torch.cat((x, next_token), dim=1)

            text = decode(x[0].tolist())

            if "<END>" in text:
                break

    answer = text.split("Assistant:", 1)[1]

    answer = answer.split("<END>")[0]

    print("\nAI:", answer.strip())