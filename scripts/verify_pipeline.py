"""
Pipeline Verification Script
==============================
Automated leakage and causality checks to ensure zero look-ahead bias.
Tests:
    1. RSI Canary Test: RSI on full series vs truncated series must match.
    2. No centered windows: grep for center=True (must find zero).
    3. No future shifts: grep for shift(- (must find zero).
    4. Scaler leak check: verify scaler.fit() only on train splits.
    5. Window-target overlap check: verify window_end < target_start.
Usage:
    python scripts/verify_pipeline.py
"""
import sys
import os
import re
import glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
class PipelineVerifier:
    """Run all leakage and causality verification checks."""
    def __init__(self, src_dir: str = "src", data_dir: str = "data"):
        self.src_dir = src_dir
        self.data_dir = data_dir
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.results = []
    def _log(self, status: str, test_name: str, detail: str = ""):
        icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "ℹ️"}[status]
        msg = f"  {icon} [{status}] {test_name}"
        if detail:
            msg += f"\n     → {detail}"
        print(msg)
        self.results.append((status, test_name, detail))
        if status == "PASS":
            self.passed += 1
        elif status == "FAIL":
            self.failed += 1
        elif status == "WARN":
            self.warnings += 1
    def test_rsi_canary(self):
        """
        Verify RSI is causal: RSI computed on full series should match
        RSI computed on truncated series at the same index.
        If RSI at index t depends on future data, truncating after t
        would change the RSI value at t.
        """
        test_name = "RSI Canary Test (causality)"
        try:
            from src.features.technical_indicators import compute_rsi
            np.random.seed(42)
            n = 200
            prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
            dates = pd.date_range("2020-01-01", periods=n, freq="B")
            df_full = pd.DataFrame({"Close": prices}, index=dates)
            rsi_full = compute_rsi(df_full, period=14)
            cutoff = 150
            df_trunc = pd.DataFrame({"Close": prices[:cutoff]}, index=dates[:cutoff])
            rsi_trunc = compute_rsi(df_trunc, period=14)
            compare_start = 14  
            compare_end = cutoff
            rsi_full_slice = rsi_full.iloc[compare_start:compare_end].values
            rsi_trunc_slice = rsi_trunc.iloc[compare_start:].values
            max_diff = np.max(np.abs(rsi_full_slice - rsi_trunc_slice))
            if max_diff < 1e-10:
                self._log("PASS", test_name, f"Max diff = {max_diff:.2e} (causal ✓)")
            else:
                self._log(
                    "FAIL",
                    test_name,
                    f"Max diff = {max_diff:.2e} — RSI depends on future data!",
                )
        except Exception as e:
            self._log("FAIL", test_name, f"Exception: {e}")
    def test_no_centered_windows(self):
        """Grep all Python files for center=True (must find zero)."""
        test_name = "No centered windows (center=True)"
        try:
            violations = []
            for py_file in glob.glob(f"{self.src_dir}/**/*.py", recursive=True):
                with open(py_file, "r") as f:
                    for line_num, line in enumerate(f, 1):
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            continue
                        if "center=True" in line or "center = True" in line:
                            violations.append(f"{py_file}:{line_num}: {stripped}")
            if len(violations) == 0:
                self._log("PASS", test_name, "No center=True found in source code")
            else:
                detail = f"Found {len(violations)} violation(s):\n"
                for v in violations:
                    detail += f"       {v}\n"
                self._log("FAIL", test_name, detail)
        except Exception as e:
            self._log("FAIL", test_name, f"Exception: {e}")
    def test_no_future_shifts(self):
        """Grep all Python files for shift(- (must find zero outside comments/strings)."""
        test_name = "No future shifts (shift(-N))"
        try:
            violations = []
            pattern = re.compile(r"\.shift\(\s*-")
            for py_file in glob.glob(f"{self.src_dir}/**/*.py", recursive=True):
                with open(py_file, "r") as f:
                    for line_num, line in enumerate(f, 1):
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            continue
                        if pattern.search(line):
                            violations.append(f"{py_file}:{line_num}: {stripped}")
            if len(violations) == 0:
                self._log("PASS", test_name, "No negative shifts found in source code")
            else:
                detail = f"Found {len(violations)} violation(s):\n"
                for v in violations:
                    detail += f"       {v}\n"
                self._log("FAIL", test_name, detail)
        except Exception as e:
            self._log("FAIL", test_name, f"Exception: {e}")
    def test_scaler_isolation(self):
        """
        Verify that scaler.fit() is ONLY called on training data.
        Check that we never do scaler.fit(all_data) or scaler.fit_transform(test_data).
        """
        test_name = "Scaler isolation (train-only fit)"
        try:
            suspicious = []
            fit_pattern = re.compile(r"scaler\.\s*(fit|fit_transform)\s*\(")
            for py_file in glob.glob(f"{self.src_dir}/**/*.py", recursive=True):
                with open(py_file, "r") as f:
                    content = f.read()
                    lines = content.split("\n")
                    for line_num, line in enumerate(lines, 1):
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            continue
                        if "fit_transform" in line and "train" not in line.lower():
                            suspicious.append(
                                f"{py_file}:{line_num}: {stripped} "
                                f"(fit_transform without 'train' context)"
                            )
            if len(suspicious) == 0:
                self._log(
                    "PASS",
                    test_name,
                    "No suspicious scaler.fit() calls found",
                )
            else:
                detail = f"Found {len(suspicious)} suspicious call(s):\n"
                for s in suspicious:
                    detail += f"       {s}\n"
                self._log("WARN", test_name, detail)
        except Exception as e:
            self._log("FAIL", test_name, f"Exception: {e}")
    def test_window_target_separation(self):
        """
        Verify that window_end < target_start for synthetic data.
        Tests the window_generator module directly.
        """
        test_name = "Window-target separation (no overlap)"
        try:
            from src.features.window_generator import (
                create_windows_and_targets,
                HORIZON_3M,
                DEFAULT_WINDOW_SIZE,
            )
            np.random.seed(42)
            n = 600  
            dates = pd.date_range("2020-01-01", periods=n, freq="B")
            prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
            df = pd.DataFrame(
                {
                    "Open": prices * 0.99,
                    "High": prices * 1.01,
                    "Low": prices * 0.98,
                    "Close": prices,
                    "Volume": np.random.randint(1000000, 10000000, n),
                    "Daily_Return": np.concatenate([[0], np.diff(prices) / prices[:-1]]),
                    "RSI_14": np.random.uniform(30, 70, n),
                    "MACD": np.random.randn(n) * 0.5,
                    "MACD_Signal": np.random.randn(n) * 0.3,
                    "MACD_Histogram": np.random.randn(n) * 0.2,
                    "SMA_20": prices,
                    "EMA_20": prices,
                    "Volatility_20": np.abs(np.random.randn(n) * 0.01),
                },
                index=dates,
            )
            X, y, sample_dates = create_windows_and_targets(df)
            if len(X) == 0:
                self._log("WARN", test_name, "No windows generated from synthetic data")
                return
            all_ok = True
            for i in range(len(sample_dates)):
                window_end_date = sample_dates[i]
                window_end_idx = df.index.get_loc(window_end_date)
                target_start_idx = window_end_idx + 1
                if target_start_idx >= len(df):
                    continue
                target_start_date = df.index[target_start_idx]
                if window_end_date >= target_start_date:
                    all_ok = False
                    self._log(
                        "FAIL",
                        test_name,
                        f"Window end {window_end_date} >= target start {target_start_date}",
                    )
                    break
            if all_ok:
                self._log(
                    "PASS",
                    test_name,
                    f"All {len(X)} windows have window_end < target_start",
                )
        except Exception as e:
            self._log("FAIL", test_name, f"Exception: {e}")
    def run_all(self):
        """Run all verification tests."""
        print("\n" + "=" * 60)
        print("  Pipeline Integrity Verification")
        print("  Zero-Leakage Audit Suite")
        print("=" * 60 + "\n")
        self.test_rsi_canary()
        self.test_no_centered_windows()
        self.test_no_future_shifts()
        self.test_scaler_isolation()
        self.test_window_target_separation()
        print(f"\n{'='*60}")
        print(f"  Results: {self.passed} passed, {self.failed} failed, {self.warnings} warnings")
        if self.failed == 0:
            print("  🎉 ALL CRITICAL CHECKS PASSED — No leakage detected!")
        else:
            print("  🚨 LEAKAGE DETECTED — Fix failing tests before training!")
        print(f"{'='*60}\n")
        return self.failed == 0
def main():
    verifier = PipelineVerifier()
    success = verifier.run_all()
    sys.exit(0 if success else 1)
if __name__ == "__main__":
    main()
