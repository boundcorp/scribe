export PIPENV_VERBOSITY=-1

# Dev utilities
dev:
	make deps
	bin/dc up -d

start_listening:
	cd listen && python3 listener/listen.py

start:
	bin/dc up -d
	make start_listening

save_speaker:
	cd listen && python3 listener/save_speaker.py

deps:
	make venv
	make docker_build
	make generate
	make frontend_deps

frontend_deps:
	cd scribe/views && yarn

docker_build:
	bin/dc build

docker_build_clean:
	bin/dc build --no-cache

generate:
	python3 scribe/cli.py generate-enums

format:
	make ruff_format
	make black
	make isort
	make autoflake
	make mypy

venv:
	uv venv .venv
	uv pip install -e .

precommit:
	make format
	make generate
	make test

# CI Pipeline & Tests

test:
	pytest

test_backend_coverage:
	pytest --cov=scribe/apps --cov-config=.coveragerc --cov-report html --cov-report term
	echo "View coverage report: file://${PWD}/htmlcov/index.html"

# Data management & Backups
dump_fixtures:
	bin/djmanage dumpdata --natural-primary --natural-foreign --format json --indent 2 users

# Codebase Linting & Cleanup

clean:
	find . -name '*.pyc' -delete

mypy:
	mypy

isort:
	isort scribe

flake8:
	flake8

autoflake:
	autoflake -r -i --expand-star-imports --remove-all-unused-imports --remove-duplicate-keys --remove-unused-variables --ignore-init-module-imports scribe/apps/

black:
	black scribe wsgi.py manage.py

ruff_check:
	ruff check .

ruff_format:
	ruff format .
