# Makefile for UCLCHEM Release Paper Repository
# Tracks installed UCLCHEM version and rebuilds when it changes

.PHONY: all run plot clean clean-data clean-figures help
.PHONY: install force-install _do-install check-env
.PHONY: check-uclchem show-uclchem-version force-rebuild
.DELETE_ON_ERROR:

# ============================================================================
# Configuration
# ============================================================================

PYTHON := python3
UCLCHEM_HASH_FILE := .uclchem_installed.hash

# Python environment check: reject base/system Python
check-env:
	@$(PYTHON) -c "\
	import sys, os; \
	in_venv = (hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)); \
	in_conda = os.environ.get('CONDA_PREFIX', '') != ''; \
	ok = in_venv or in_conda; \
	print(f'Python: {sys.executable}'); \
	exit(0) if ok else exit(1)" 2>/dev/null || \
	{ echo "ERROR: Not in a virtual environment or conda environment."; \
	  echo "  Detected: $$($(PYTHON) -c 'import sys; print(sys.executable)')"; \
	  echo "  Please activate a conda/venv environment first."; \
	  exit 1; }

# UCLCHEM installation configuration
UCLCHEM_DIR := uclchem
UCLCHEM_REPO := git@github.com:uclchem/uclchem.git
UCLCHEM_BRANCH := develop
MAKERATES_SETTINGS := user_settings_with_heating.yaml
MAKERATES_SETTINGS_KIDA24 := user_settings_kida24.yaml
VENV_KIDA24 := .venv-kida24

# Get site-packages directory dynamically
SITE_PACKAGES := $(shell $(PYTHON) -c "import site; print(site.getsitepackages()[0])" 2>/dev/null)

# ============================================================================
# Figure Configuration
# ============================================================================
# To add a new figure:
# 1. Add the letter to FIGURES_WITH_RUN (if it has run.py)
# 2. Add the letter to FIGURES_WITH_PLOT (if it has plot.py)
# 3. Add a FIGURE_DIR_X mapping below
# ============================================================================

# Define which figures have run.py and plot.py
FIGURES_WITH_RUN := a b c d e f g h i
FIGURES_WITH_PLOT := a b c d e f g h i

# Map figure letters to directory names
FIGURE_DIR_a := figure_a
FIGURE_DIR_b := figure_b
FIGURE_DIR_c := figure_c
FIGURE_DIR_d := figure_d
FIGURE_DIR_e := figure_e
FIGURE_DIR_f := figure_f
FIGURE_DIR_g := figure_g
FIGURE_DIR_h := figure_h
FIGURE_DIR_i := figure_i

# All figure directories
FIGURE_DIRS := $(foreach fig,$(FIGURES_WITH_PLOT),$(FIGURE_DIR_$(fig)))

# ============================================================================
# UCLCHEM Version Tracking
# ============================================================================

# Generate hash of installed UCLCHEM (Fortran .so + Python .py files)
.PHONY: FORCE
$(UCLCHEM_HASH_FILE): FORCE
	@FORTRAN_SO=$$(find $(SITE_PACKAGES) -name "uclchemwrap*.so" 2>/dev/null | head -1); \
	NEW_HASH=$$({\
		[ -f "$$FORTRAN_SO" ] && md5 -q "$$FORTRAN_SO"; \
		find $(SITE_PACKAGES)/uclchem -name "*.py" -type f ! -path "*__pycache__*" 2>/dev/null | sort | xargs cat | md5; \
	} | md5); \
	if [ ! -f $(UCLCHEM_HASH_FILE) ]; then \
		echo "$$NEW_HASH" > $(UCLCHEM_HASH_FILE); \
	elif [ "$$(cat $(UCLCHEM_HASH_FILE))" != "$$NEW_HASH" ]; then \
		echo "WARNING: UCLCHEM version changed - cleaning data"; \
		$(MAKE) -s clean-data; \
		echo "$$NEW_HASH" > $(UCLCHEM_HASH_FILE); \
	fi

# Display detailed UCLCHEM version information
show-uclchem-version:
	@echo "-------------------------------------------------------"
	@echo "UCLCHEM Installation Information"
	@echo "-------------------------------------------------------"
	@echo
	@echo "Site-packages location:"
	@echo "  $(SITE_PACKAGES)"
	@echo
	@FORTRAN_SO=$$(find $(SITE_PACKAGES) -name "uclchemwrap*.so" 2>/dev/null | head -1); \
	if [ -f "$$FORTRAN_SO" ]; then \
		echo "Compiled Fortran wrapper:"; \
		echo "  $$FORTRAN_SO"; \
		echo "  Size: $$(ls -lh "$$FORTRAN_SO" | awk '{print $$5}')"; \
		echo "  Modified: $$(stat -f "%Sm" "$$FORTRAN_SO")"; \
		echo "  Hash: $$(md5 -q "$$FORTRAN_SO")"; \
	else \
		echo "WARNING: Compiled Fortran wrapper not found!"; \
	fi
	@echo
	@if [ -d "$(SITE_PACKAGES)/uclchem" ]; then \
		echo "Python package:"; \
		echo "  $(SITE_PACKAGES)/uclchem"; \
		echo "  Files: $$(find $(SITE_PACKAGES)/uclchem -name "*.py" ! -path "*__pycache__*" | wc -l | xargs)"; \
		PY_HASH=$$(find $(SITE_PACKAGES)/uclchem -name "*.py" -type f ! -path "*__pycache__*" | sort | xargs cat | md5); \
		echo "  Hash: $$PY_HASH"; \
	else \
		echo "WARNING: Python package not found!"; \
	fi
	@echo
	@if [ -f $(UCLCHEM_HASH_FILE) ]; then \
		echo "Current tracked hash:"; \
		echo "  $$(cat $(UCLCHEM_HASH_FILE))"; \
	else \
		echo "NOTE: No version tracking file found (run 'make all' to initialize)"; \
	fi
	@echo
	@$(PYTHON) -c "import uclchem; print('Python import test: OK'); print('Version:', getattr(uclchem, '__version__', 'unknown'))" 2>/dev/null || echo "ERROR: Failed to import uclchem!"
	@echo "-------------------------------------------------------"

# ============================================================================
# UCLCHEM Installation
# ============================================================================
# Installs UCLCHEM from source with heating/cooling mechanisms enabled.
# Steps: clone → checkout branch → install base → run Makerates → reinstall
# Skips entirely if uclchem is already importable.
# ============================================================================

install: check-env
	@if $(PYTHON) -c "import uclchem" 2>/dev/null; then \
		echo "UCLCHEM is already installed, skipping."; \
		echo "  (run 'make force-install' to reinstall from source)"; \
	else \
		echo "UCLCHEM not found. Installing from source..."; \
		$(MAKE) _do-install; \
	fi

force-install: check-env _do-install

# Generate KIDA24 settings by switching the database lines in the default settings file
$(UCLCHEM_DIR)/Makerates/$(MAKERATES_SETTINGS_KIDA24): $(UCLCHEM_DIR)/Makerates/user_settings.yaml
	sed \
		-e 's/^database_reaction_file: data\/databases\/umist22.csv/# database_reaction_file: data\/databases\/umist22.csv/' \
		-e 's/^database_reaction_type: UMIST/# database_reaction_type: UMIST/' \
		-e 's/^# database_reaction_file : data\/databases\/gas_reactions_kida/database_reaction_file : data\/databases\/gas_reactions_kida/' \
		-e 's/^# database_reaction_type : KIDA/database_reaction_type : KIDA/' \
		$< > $@

# Build a separate venv with UCLCHEM compiled against KIDA24.
# Required before running figure_h.  Restores the UMIST22 network in the main venv
# when done so other figures are unaffected.
install-kida24: check-env $(UCLCHEM_DIR)/Makerates/$(MAKERATES_SETTINGS_KIDA24)
	@echo "-------------------------------------------------------"
	@echo "Building KIDA24 venv at $(VENV_KIDA24)/"
	@echo "-------------------------------------------------------"
	@echo ""
	@echo "--- Step 1/5: Creating $(VENV_KIDA24) ---"
	python3 -m venv $(VENV_KIDA24)
	@echo ""
	@echo "--- Step 2/5: Installing base UCLCHEM into KIDA24 venv ---"
	source $(VENV_KIDA24)/bin/activate && cd $(UCLCHEM_DIR) && ../$(VENV_KIDA24)/bin/python -m pip install .
	@echo ""
	@echo "--- Step 3/5: Running Makerates with KIDA24 settings ---"
	source $(VENV_KIDA24)/bin/activate && cd $(UCLCHEM_DIR)/Makerates && ../../$(VENV_KIDA24)/bin/python MakeRates.py $(MAKERATES_SETTINGS_KIDA24)
	@echo ""
	@echo "--- Step 4/5: Reinstalling UCLCHEM into KIDA24 venv (with KIDA24 network) ---"
	source $(VENV_KIDA24)/bin/activate && cd $(UCLCHEM_DIR) && ../$(VENV_KIDA24)/bin/python -m pip install .
	@echo ""
	@echo "--- Step 5/5: Restoring UMIST22 network and reinstalling main venv ---"
	source $(VENV_KIDA24)/bin/activate && cd $(UCLCHEM_DIR)/Makerates && ../../$(VENV_KIDA24)/bin/python MakeRates.py $(MAKERATES_SETTINGS)
	cd $(UCLCHEM_DIR) && $(PYTHON) -m pip install .
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "install-kida24 complete."
	@echo "  KIDA24 venv: $(VENV_KIDA24)/"
	@echo "  Run figure_h with: make figure-h"
	@echo "-------------------------------------------------------"

_do-install:
	@echo "-------------------------------------------------------"
	@echo "Step 1/5: Cloning UCLCHEM repository"
	@echo "-------------------------------------------------------"
	@if [ -d "$(UCLCHEM_DIR)/.git" ]; then \
		echo "  Repository already exists at $(UCLCHEM_DIR)/"; \
	else \
		git clone $(UCLCHEM_REPO) $(UCLCHEM_DIR); \
	fi
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "Step 2/5: Checking out $(UCLCHEM_BRANCH)"
	@echo "-------------------------------------------------------"
	cd $(UCLCHEM_DIR) && git fetch origin && git checkout $(UCLCHEM_BRANCH) && git pull origin $(UCLCHEM_BRANCH)
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "Step 3/5: Installing UCLCHEM (base, needed for Makerates)"
	@echo "-------------------------------------------------------"
	cd $(UCLCHEM_DIR) && $(PYTHON) -m pip install .
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "Step 4/5: Running Makerates with heating mechanisms"
	@echo "-------------------------------------------------------"
	cd $(UCLCHEM_DIR)/Makerates && $(PYTHON) MakeRates.py $(MAKERATES_SETTINGS)
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "Step 5/5: Reinstalling UCLCHEM with generated network"
	@echo "-------------------------------------------------------"
	cd $(UCLCHEM_DIR) && $(PYTHON) -m pip install .
	@echo ""
	@echo "-------------------------------------------------------"
	@echo "UCLCHEM installation complete!"
	@$(PYTHON) -c "import uclchem; print('  Version:', getattr(uclchem, '__version__', 'unknown'))"
	@echo "-------------------------------------------------------"

# ============================================================================
# Main Targets
# ============================================================================

all: check-env $(UCLCHEM_HASH_FILE)
	$(MAKE) run
	$(MAKE) plot

run: check-env $(UCLCHEM_HASH_FILE)
	@failed=""; \
	for fig in a b c d e f h i g; do \
		echo "--- Running figure_$$fig ---"; \
		case $$fig in a) extra="--no-rerun" ;; *) extra="" ;; esac; \
		(cd figure_$$fig && $(PYTHON) run.py $$extra) || { echo "FAILED: figure_$$fig/run.py"; failed="$$failed figure_$$fig"; }; \
	done; \
	if [ -n "$$failed" ]; then echo ""; echo "ERROR: Failed figures:$$failed"; exit 1; fi

plot: check-env $(UCLCHEM_HASH_FILE)
	@failed=""; \
	for fig in a b c d e f h i g; do \
		echo "--- Plotting figure_$$fig ---"; \
		(cd figure_$$fig && $(PYTHON) plot.py) || { echo "FAILED: figure_$$fig/plot.py"; failed="$$failed figure_$$fig"; }; \
	done; \
	if [ -n "$$failed" ]; then echo ""; echo "ERROR: Failed figures:$$failed"; exit 1; fi

# ============================================================================
# Individual Figure Targets (Automated Pattern Rules)
# ============================================================================
# This section uses Make's pattern rules and eval to automatically generate
# targets for all figures. This reduces code duplication and makes it easy
# to add new figures by just updating the configuration section above.
# ============================================================================

# Template: Composite target for figures with both run and plot
define FIGURE_WITH_BOTH
figure-$(1): figure-$(1)-run figure-$(1)-plot
endef

# Template: Composite target for figures with only plot
define FIGURE_PLOT_ONLY
figure-$(1): figure-$(1)-plot
endef

# Auto-generate composite targets for all figures
$(foreach fig,$(filter $(FIGURES_WITH_RUN),$(FIGURES_WITH_PLOT)),$(eval $(call FIGURE_WITH_BOTH,$(fig))))
$(foreach fig,$(filter-out $(FIGURES_WITH_RUN),$(FIGURES_WITH_PLOT)),$(eval $(call FIGURE_PLOT_ONLY,$(fig))))

# Pattern rule for running simulations
# Matches: figure-a-run, figure-b-run, etc.
# The $* variable captures the matched part (e.g., "a", "b")
figure-%-run: $(UCLCHEM_HASH_FILE)
	cd $(FIGURE_DIR_$*) && $(PYTHON) run.py

# Pattern rule for plotting
# Matches: figure-a-plot, figure-b-plot, etc.
figure-%-plot: $(UCLCHEM_HASH_FILE)
	cd $(FIGURE_DIR_$*) && $(PYTHON) plot.py

# ============================================================================
# Cleaning Targets
# ============================================================================

clean: clean-data clean-figures

clean-data:
	@find figure_a/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_b/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_c/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_d/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_e/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_f/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_g/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_h/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true
	@find figure_i/data -type f ! -name ".gitkeep" -delete 2>/dev/null || true

clean-figures:
	@for fig in a b c d e f g h i; do \
		rm -rf figure_$$fig/figures 2>/dev/null || true; \
	done

clean-all: clean
	@rm -f $(UCLCHEM_HASH_FILE)

force-rebuild:
	@rm -f $(UCLCHEM_HASH_FILE)
	$(MAKE) clean-data
	$(MAKE) all

# ============================================================================
# Help
# ============================================================================

help:
	@echo "-------------------------------------------------------"
	@echo "UCLCHEM Release Paper - Makefile Help"
	@echo "-------------------------------------------------------"
	@echo ""
	@echo "Installation:"
	@echo "  make install              Install UCLCHEM from source (skips if present)"
	@echo "  make force-install        Reinstall UCLCHEM from source"
	@echo "  make install-kida24       Build .venv-kida24/ with KIDA24 network (needed for figure_h)"
	@echo ""
	@echo "Main targets:"
	@echo "  make all                  Run all simulations and generate all plots"
	@echo "  make run                  Run all simulations"
	@echo "  make plot                 Generate all plots"
	@echo "  make clean                Remove generated data and figures"
	@echo ""
	@echo "Individual figures (a-i):"
	@echo "  make figure-X             Run simulation and plot for Figure X"
	@echo "  make figure-X-run         Run only Figure X simulation"
	@echo "  make figure-X-plot        Generate only Figure X plots"
	@echo "  (where X is a, b, c, d, e, f, g, h, or i; g always runs last)"
	@echo ""
	@echo "UCLCHEM version tracking:"
	@echo "  make show-uclchem-version Show detailed UCLCHEM installation info"
	@echo "  make force-rebuild        Force complete rebuild (ignore version cache)"
	@echo ""
	@echo "Cleaning:"
	@echo "  make clean-data           Remove only generated data files"
	@echo "  make clean-figures        Remove only generated figure files"
	@echo "  make clean-all            Remove everything including version tracking"
	@echo ""
	@echo "Options:"
	@echo "  make -s <target>          Silent mode (suppress command echoing)"
	@echo "  make -n <target>          Dry run (show what would be executed)"
	@echo ""
	@echo "The Makefile automatically tracks your installed UCLCHEM version"
	@echo "and rebuilds all data if the version changes."
	@echo "-------------------------------------------------------"

# Default target
.DEFAULT_GOAL := help

FORCE:
