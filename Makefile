# All commands requires the conda environment to be activated
#
# > conda activate <env_name>
.ONESHELL:
.PHONY: help setup format check test update lockfile doc

help: ## Show this help message
	@egrep -h '\s##\s' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m  %-30s\033[0m %s\n", $$1, $$2}'

datagen: # Run the benchmark with default parameters
	datagen dataset=creditcard gen_method=random_oversampling gen_method.seed=52 experiment=example sampling.method=replace

# datagen: # Run the benchmark with default parameters
#  	datagen --multirun dataset=creditcard gen_method=random_oversampling,SMOTE,random_undersampling

# debug:
# 	bench -cd config bench=debug data=triviaQA

#########################################
# Dev tools
#########################################

setup: ## Install packages
	pip install --upgrade -e .
#	nbstripout --install --attributes .gitattributes
#	python -m ipykernel install --user --name=<env_name>

format: ## Format the code using ruff (black and isort conventions)
	ruff check --fix --select I
	ruff format src/

check: ## Check the code using ruff (black and isort conventions)
	ruff check src/
	
test: ## Run the tests using pytest
	pytest

update: ## Update the conda environment
	mamba env update -f environment.yml --prune
	make lockfile

# lockfile: ## Generate a conda environment lock file (for reproducibility) <-- ERREUR AVEC MAMBA 2.x, ticket ouvert sur github
# 	mamba env export --no-builds | head -n -1 > environment.lock.yml

lockfile: ## Génère un lockfile reproductible (solution contournement avec conda)
	conda env export --no-builds | grep -v "^prefix:" > environment.lock.yml

create_env: ## Create a new Conda environment 
	mamba env create -f environment.yml

#########################################
# Documentation commands
#########################################


# doc: ## Build the documentation
# 	mkdocs build

# doc-serve: ## Serve the documentation
# 	mkdocs serve
