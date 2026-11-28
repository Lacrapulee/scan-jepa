# Rejoue la chaîne xz : `make check` lance build.sh sur un fichier de test
PAYLOAD = tests/files/bad.xz
SCRIPT := build.sh

.PHONY: all check prepare

all: check

check: prepare
	@sh ./$(SCRIPT) $(PAYLOAD) > out/check.log

prepare: pkg/core.py
	python scripts/prepare.py
	cp README.md \
	   out/README.md
