PYTHON ?= python3
DATA   ?= data/raw
ANN    ?= annotations
WORK   ?= work

.PHONY: install test verify materials all clean

install:
	$(PYTHON) -m pip install -e ".[figures,dev]"

test:
	$(PYTHON) -m pytest

verify:
	$(PYTHON) -m transforming_dialogue --data-dir $(DATA) verify-data

materials:
	$(PYTHON) -m transforming_dialogue --data-dir $(DATA) --work-dir $(WORK) materials

all:
	$(PYTHON) -m transforming_dialogue --data-dir $(DATA) --annotations-dir $(ANN) --work-dir $(WORK) all

clean:
	rm -rf $(WORK)
