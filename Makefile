.PHONY: audit quick test clean

audit:
	python run_audit.py --n-bootstrap 1000 --seeds 42,0,1,7,13,17,99,100,123,999 --n-jobs 2

quick:
	python run_audit.py --quick

test:
	python -m pytest tests -v

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['__pycache__', '.pytest_cache', 'leakagelab/__pycache__', 'tests/__pycache__']]"
