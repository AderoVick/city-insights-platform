PYTHON ?= python
.PHONY: init data train api dash test

init:
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) -m src.etl.make_dataset
	$(PYTHON) -m src.features.build_features

train:
	$(PYTHON) -m src.models.train_model

api:
	$(PYTHON) -m uvicorn src.api.app:app --reload

dash:
	$(PYTHON) -m streamlit run src/dashboard/app.py

test:
	$(PYTHON) -m pytest -q
