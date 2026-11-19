# Crucible build automation. Run from the repository root; `make help` lists targets.

.PHONY: help install install-server install-web install-engine submodules \
	dev-server dev-web \
	test test-engine test-server test-web \
	lint lint-python lint-web format \
	db-upgrade db-migrate \
	docker-up docker-down docker-build docker-logs \
	train-model build-all \
	wasm wasm-fixtures wasm-test cli cli-test \
	clean

# Engine build directory (Release, tests + Python bindings + shared lib).
ENGINE_BUILD ?= build/release
PYTHON ?= python
ENGINE_PY_DIR = $(ENGINE_BUILD)/python

help:
	@echo "Crucible - build automation"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install server (runtime + test) and web dependencies"
	@echo "  make install-server   pip install server/requirements*.txt"
	@echo "  make install-web      npm ci in web/"
	@echo "  make install-engine   Build the C++ engine, Python module and shared lib into $(ENGINE_BUILD)"
	@echo ""
	@echo "Development:"
	@echo "  make dev-server       FastAPI on :8000 with the native engine from $(ENGINE_BUILD)"
	@echo "  make dev-web          Vite dev server for the web app"
	@echo ""
	@echo "Testing:"
	@echo "  make test             Engine, server and web checks"
	@echo "  make test-engine      ctest + Python parity tests vs onnxruntime"
	@echo "  make test-server      Server tests against the native engine"
	@echo "  make test-web         Type-check + lint the web app"
	@echo "  make wasm-test        cargo test + clippy (native and wasm32) for wasm/"
	@echo "  make cli-test         Build and test the Rust CLI against the engine"
	@echo ""
	@echo "Code quality:"
	@echo "  make lint             ruff (all Python) + eslint (web)"
	@echo "  make format           Prettier for the web app"
	@echo ""
	@echo "Database:"
	@echo "  make db-upgrade       Apply pending Alembic migrations"
	@echo "  make db-migrate m=msg Autogenerate a migration"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-up        Start the full stack (needs CRUCIBLE_SECRET_KEY, GF_ADMIN_PASSWORD)"
	@echo "  make docker-down      Stop it"
	@echo "  make docker-build     Build all images"
	@echo "  make docker-logs      Follow logs"
	@echo ""
	@echo "Artifacts:"
	@echo "  make wasm             Build the WASM runtime into web/public/wasm"
	@echo "  make wasm-fixtures    Regenerate WASM ORT parity fixtures (needs onnx + onnxruntime)"
	@echo "  make cli              Build the Rust CLI against the engine shared library"
	@echo "  make train-model      Retrain the fraud model into /tmp/fraud (compare with models/fraud/)"
	@echo "  make build-all        Engine + WASM + web production build"
	@echo ""
	@echo "  make clean            Remove build artifacts"

# ─── Installation ────────────────────────────────────────────────────────────

install: install-server install-web

install-server:
	$(PYTHON) -m pip install -r server/requirements.txt -r server/requirements-dev.txt

install-web:
	cd web && npm ci

submodules:
	git submodule update --init --depth 1 engine/third_party/eigen engine/third_party/googletest engine/third_party/pybind11

install-engine: submodules
	cmake -S engine -B $(ENGINE_BUILD) -DCMAKE_BUILD_TYPE=Release \
		-DCRUCIBLE_ENABLE_TESTS=ON -DCRUCIBLE_ENABLE_PYTHON_BINDINGS=ON -DCRUCIBLE_BUILD_SHARED=ON \
		-DPython_EXECUTABLE="$$(command -v $(PYTHON))"
	cmake --build $(ENGINE_BUILD) --config Release --parallel

# ─── Development servers ─────────────────────────────────────────────────────

# server/ is imported as a package (`server.main`), so run from the repo root.
dev-server:
	PYTHONPATH="$(ENGINE_PY_DIR):." $(PYTHON) -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8000

dev-web:
	cd web && npm run dev

# ─── Testing ─────────────────────────────────────────────────────────────────

test: test-engine test-server test-web

test-engine: install-engine
	ctest --test-dir $(ENGINE_BUILD) -C Release --output-on-failure
	CRUCIBLE_PY_DIR="$(ENGINE_PY_DIR)" $(PYTHON) -m pytest engine/tests/python/test_parity.py -q

test-server: install-engine
	CRUCIBLE_REQUIRE_NATIVE=1 PYTHONPATH="$(ENGINE_PY_DIR):." $(PYTHON) -m pytest server -q

test-web:
	cd web && npm run type-check && npm run lint

# ─── Linting / formatting ────────────────────────────────────────────────────

lint: lint-python lint-web

lint-python:
	$(PYTHON) -m ruff check .

lint-web:
	cd web && npm run lint

format:
	cd web && npm run format

# ─── Database ────────────────────────────────────────────────────────────────

db-upgrade:
	cd server && alembic upgrade head

db-migrate:
	cd server && alembic revision --autogenerate -m "$(m)"
	@echo "Migration created: review it in server/alembic/versions/ before applying"

# ─── Docker ──────────────────────────────────────────────────────────────────

docker-up:
	docker compose up -d --build
	@echo "web: http://localhost:3000  api: http://localhost:8000  grafana: http://localhost:3001"

docker-down:
	docker compose down

docker-build:
	docker compose build

docker-logs:
	docker compose logs -f

# ─── Artifacts ───────────────────────────────────────────────────────────────

train-model:
	$(PYTHON) models/fraud/train_fraud_model.py --out-dir /tmp/fraud

build-all: install-engine wasm
	cd web && npm run build

wasm:
	bash scripts/build-wasm.sh

wasm-fixtures:
	$(PYTHON) wasm/tests/gen_fixtures.py

wasm-test:
	cd wasm && cargo test --release
	cd wasm && cargo clippy --all-targets -- -D warnings
	cd wasm && cargo clippy --lib --target wasm32-unknown-unknown -- -D warnings

# The CLI links libcrucible from $(ENGINE_BUILD) (see cli/build.rs); run it with
#   LD_LIBRARY_PATH=$(ENGINE_BUILD) cli/target/release/crucible info --model models/resnet18.onnx
cli: install-engine
	CRUCIBLE_LIB_DIR=$(abspath $(ENGINE_BUILD)) cargo build --release --manifest-path cli/Cargo.toml

cli-test: install-engine
	CRUCIBLE_LIB_DIR=$(abspath $(ENGINE_BUILD)) LD_LIBRARY_PATH=$(abspath $(ENGINE_BUILD)) \
		cargo test --release --manifest-path cli/Cargo.toml

# ─── Cleanup ─────────────────────────────────────────────────────────────────

clean:
	rm -rf $(ENGINE_BUILD) engine/build cli/target wasm/target
	rm -rf web/.output web/.vercel web/.nitro web/.tanstack web/node_modules/.cache
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) \
		-not -path "./engine/third_party/*" -prune -exec rm -rf {} + 2>/dev/null || true
