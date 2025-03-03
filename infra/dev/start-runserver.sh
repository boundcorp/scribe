#!/usr/bin/env bash

make frontend_deps
make generate
python3 manage.py runserver 0.0.0.0:8000