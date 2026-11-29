.PHONY: install test train sample play math-data eval-math clean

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

eval-math:
	./.venv/bin/python scripts/eval_math.py --checkpoint artifacts/checkpoints/model.pt

play:
	./.venv/bin/python -m mini_gpt.play

clean:
	rm -rf artifacts/checkpoints .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
