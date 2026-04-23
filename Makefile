.PHONY: install simulate dashboard

install:
	pip3 install -r requirements.txt

simulate:
	python3 -m src.simulation.runner

dashboard:
	streamlit run src/dashboard/app.py