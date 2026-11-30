.PHONY: install test train sample play math-data chat-data real-chat-data eval-math eval-chat clean

install:
	python3 -m venv .venv
	./.venv/bin/pip install -U pip
	./.venv/bin/pip install -r requirements.txt

test:
	./.venv/bin/python -m pytest

train:
	./.venv/bin/python -m mini_gpt.train --data data/stories.txt --out-dir artifacts

sample:
	./.venv/bin/python -m mini_gpt.sample --checkpoint artifacts/checkpoints/model.pt \
		--prompt "Once upon a time" --tokens 400

math-data:
	./.venv/bin/python scripts/build_math_data.py

chat-data:
	PYTHONPATH=. ./.venv/bin/python scripts/build_chat_data.py

real-chat-data:
	curl -sL -o data/dolly.jsonl \
		https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
	PYTHONPATH=. ./.venv/bin/python scripts/build_real_chat.py

eval-math:
	PYTHONPATH=. ./.venv/bin/python scripts/eval_math.py --checkpoint artifacts/checkpoints/model.pt

eval-chat:
	PYTHONPATH=. ./.venv/bin/python scripts/eval_chat.py --checkpoint artifacts/checkpoints/model.pt

play:
	./.venv/bin/python -m mini_gpt.play

clean:
	rm -rf artifacts/checkpoints .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
