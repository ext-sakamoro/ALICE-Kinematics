#!/usr/bin/env bash
# scripts/preflight.sh — local reproduction of the CI gates before `git push`.
# Every command is the one CI runs. A step this file does not cover is a step
# that can only fail remotely — when a workflow step is added, add it here in
# the same commit. Run `--quick` before every push.
#
# usage: scripts/preflight.sh [--quick]   (--quick skips the test / bench suites)
set -euo pipefail
cd "$(dirname "$0")/.."

quick=0
[[ "${1:-}" == "--quick" ]] && quick=1

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
# `cargo clippy` reuses fresh `cargo check` artifacts and then lints nothing;
# touching the crate roots invalidates only this repo's fingerprints.
relint() { git ls-files | grep -E '(^|/)src/(lib|main)\.rs$' | xargs -r touch; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing tool: $1 ($2)" >&2; exit 1; }; }
has_toolchain() { rustup toolchain list | grep -q "^$1"; }

need actionlint "brew install actionlint"

step "ci.yml / clippy: Identifier moves (tests, then against the published release)"
# text files are LF in the index and the working tree (.github/workflows/eol.yml, shared by the ALICE crates)
python3 scripts/test_check_eol.py
python3 scripts/check_eol.py
python3 scripts/test_upstream_previous_ids_check.py
python3 scripts/upstream_previous_ids_check.py
CARGO_TERM_COLOR=always python3 scripts/test_id_move_check.py
python3 scripts/id_move_check.py
python3 scripts/test_shared_files.py
scripts/shared_files.sh

step "ci.yml / clippy: clippy (encoder)"
relint
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; cargo clippy --lib --tests --features encoder -- -W clippy::all -W clippy::pedantic )

step "ci.yml / clippy: clippy (std, all targets)"
relint
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; cargo clippy --all-targets --features std -- -W clippy::all -W clippy::pedantic )

step "ci.yml / clippy: clippy (all features, all targets)"
relint
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; cargo clippy --all-targets --all-features )

step "ci.yml / clippy: clippy lint probe (checker tests)"
python3 scripts/test_clippy_lint_probe.py

step "ci.yml / clippy: clippy lint probe (std and all-features steps reach the std build)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; python3 scripts/clippy_lint_probe.py -- cargo clippy --all-targets --features std -- -W clippy::all -W clippy::pedantic )
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; python3 scripts/clippy_lint_probe.py -- cargo clippy --all-targets --all-features )

step "ci.yml / clippy: Clippy canary data (generator tests)"
python3 scripts/test_gen_clippy_canary_calls.py

step "ci.yml / clippy: Clippy canary data (generated from clippy.toml, no drift)"
python3 scripts/gen_clippy_canary_calls.py --check

step "ci.yml / clippy: Clippy canary (tests)"
python3 scripts/test_clippy_canary.py

step "ci.yml / clippy: Clippy canary (every planted banned call is flagged)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; python3 scripts/clippy_canary.py )

step "ci.yml / clippy: NaN boundaries (scanner tests, then the scan)"
python3 scripts/test_nan_boundary_scan.py
python3 scripts/nan_boundary_scan.py

step "ci.yml / clippy: Order and entropy guards (tests, then the scans)"
python3 scripts/test_entropy_guard.py
python3 scripts/test_order_guard.py
python3 scripts/entropy_guard.py
python3 scripts/order_guard.py
step "ci.yml / float-environment: run_tests.sh and build configuration guard (tests, then check)"
python3 scripts/test_run_tests.py
python3 scripts/test_build_config_guard.py
python3 scripts/build_config_guard.py
python3 scripts/test_build_flags_check.py

step "ci.yml / fmt: run"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; cargo fmt -- --check )

step "ci.yml / doc: cargo doc"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings" RUSTDOCFLAGS="-Dwarnings"; cargo doc --no-deps --workspace )

step "ci.yml / actionlint: actionlint"
actionlint .github/workflows/*.yml

step "public-text.yml / public-text: Public text (ALICE-Law checker at the pin; tree, then the commits)"
python3 scripts/test_public_text.py
scripts/public_text.sh

step "security-audit.yml / audit: lock audit (tests, then every tracked Cargo.lock)"
need cargo-audit "cargo install cargo-audit --locked"
LOCK_AUDIT_REQUIRE_TOOL=1 python3 scripts/test_lock_audit.py
python3 scripts/lock_audit.py

step "security-audit.yml / deny: advisory holds (tests, then the holds against the committed lockfiles)"
python3 scripts/test_advisory_hold_guard.py
python3 scripts/advisory_hold_guard.py --require-index

step "ci.yml / float-environment: No negated fma result (syntax tree, tests then check)"
cargo fmt --manifest-path tools/no-outer-fneg-of-fma/Cargo.toml -- --check
cargo test --quiet --locked --manifest-path tools/no-outer-fneg-of-fma/Cargo.toml
cargo run --quiet --locked --release --manifest-path tools/no-outer-fneg-of-fma/Cargo.toml -- --root .
python3 scripts/test_changed_paths.py

step "ci.yml / test: ALICE-Law G11 self-check (the four G11 checks at the pinned revision)"
(
  set -euo pipefail
  rev=$(awk '$1 == "rev" { print $2 }' .github/shared-files-pin)
  law=$(mktemp -d)
  trap 'rm -rf "$law"' EXIT
  git -c core.autocrlf=false clone --quiet --filter=blob:none https://github.com/ext-sakamoro/ALICE-Law.git "$law/alice-law"
  git -C "$law/alice-law" checkout --quiet --detach "$rev"
  python3 "$law/alice-law/scripts/g11_self_check.py" --repo . --name ALICE-Kinematics
)

if [[ $quick -eq 1 ]]; then
  echo; echo "preflight --quick OK (test / bench suites skipped)"; exit 0
fi

step "ci.yml / test: cargo test (default, with the Law tests counted)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh semantics_golden=8,kin_semantics_id=11,float_edge_golden=4,law_max_min_ties=4,stream_hello=14,float_environment=2,nan_boundaries=53,skeleton_pose=4,named_bones=8,skeleton_fk_rotation=6 -- cargo test --lib --tests )

step "ci.yml / test: cargo test (encoder)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh law_max_min_ties=5,nan_boundaries=62 -- cargo test --lib --tests --features encoder )

step "ci.yml / test: cargo test (lol bridge)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh nan_boundaries=54 -- cargo test --lib --tests --features lol )
step "ci.yml / release: cargo test --release (default, with the Law tests counted)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh semantics_golden=8,kin_semantics_id=11,float_edge_golden=4,law_max_min_ties=4,stream_hello=14,float_environment=2,nan_boundaries=53,skeleton_pose=4,named_bones=8,skeleton_fk_rotation=6 -- cargo test --release --lib --tests )
step "ci.yml / release: cargo test --release (encoder)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh law_max_min_ties=5,nan_boundaries=62 -- cargo test --release --lib --tests --features encoder )
step "ci.yml / release: cargo test --release (lol bridge)"
( export CARGO_TERM_COLOR="always" RUSTFLAGS="-Dwarnings"; scripts/run_tests.sh nan_boundaries=54 -- cargo test --release --lib --tests --features lol )
step "ci.yml / float-environment: Float environment (debug and release)"
scripts/run_tests.sh float_environment=2 -- cargo test --test float_environment
scripts/run_tests.sh float_environment=2 -- cargo test --release --test float_environment

step "ci.yml / float-environment: Effective rustc flags (default, encoder, all features)"
python3 scripts/build_flags_check.py -- cargo check --release --lib
python3 scripts/build_flags_check.py -- cargo check --release --lib --features encoder
python3 scripts/build_flags_check.py -- cargo check --release --lib --all-features

step "semver-checks.yml / semver-checks: semver gate (tests)"
python3 scripts/test_semver_gate.py
python3 scripts/test_release_baseline.py

step "semver-checks.yml / semver-checks: semver gate (latest crates.io release, every consumer feature set)"
need cargo-semver-checks "cargo install cargo-semver-checks --version 0.50.0 --locked"
python3 scripts/semver_gate.py --config .github/semver-gate.toml --target-dir "${CARGO_TARGET_DIR:-target}/semver"

step "g3-ir.yml / ir: probe tests + no negated fma result in alice-kinematics's release IR (host build; the per-target floors are checked in CI)"
python3 scripts/test_fneg_fma_ir_check.py
python3 scripts/fneg_fma_ir_check.py --package alice-kinematics --all-features --findings-only

echo; echo "preflight OK"
